"""Aggregate frozen WCS comparisons and perform camera-paired validation/test analysis."""
from collections import defaultdict
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from hybrid_io import *
from experiment_h import POLICIES, read_json
from summary import overall as baseline_overall, match_boot

LABEL={'global':'Uniform global progression','spatial':'Spatial progression','roi':'ROI progression',
       'hybrid':'Global + local','hybrid_z':'Global + local with z','oracle_gt':'GT greedy diagnostic',
       'strong_prog':'Tuned ProgDTD','hevc':'H.265 All-Intra','webp':'WebP','jpeg':'JPEG'}
RATES={'recall':('tp','n_gt'),'precision':('tp','positive'),'small_recall':('tp_small','n_small'),
       'natural_recovery':('natural_recovered','n_natural'),'service_rate':('served','images'),
       'psnr':('psnr','valid_psnr'),'ssim':('ssim','valid_ssim'),'mean_bytes':('bytes','images')}


def cached_legacy(row,split):
    image_id=row['image_id']
    tuned=old_prog(split,image_id,HC['side'])
    assert len(tuned)==len(CAPS)
    conventional=old_states('conventional',split,image_id)
    def annotated(r,method,match,head):
        return {**r,'method':method,'match':match,'header_B':head*r['served'],'records':r['served']}
    estimates=[]
    for cap,r in tuned.items():
        estimates.append(annotated(r,'strong_prog','packets',FRAME.size+REC.size))
        estimates.append({**annotated(r,'strong_prog','matched',FRAME.size+REC.size),'budget_B':r['bytes']})
    modes={(m,c):OLD['classical'][f'{m}:{c}']['variant'] for m in ('hevc','webp','jpeg') for c in CAPS}
    for r in conventional:
        cap,method=r['cap'],r['method']
        if (method,cap) in modes and (r['side'],r['variant'])==(HC['side'],modes[method,cap]):
            estimates.append(annotated(r,method,r['match'],9))
    assert len(estimates)==4*2*len(CAPS), (split,row['file_name'],len(estimates))
    return estimates


def data(split):
    groups=defaultdict(list)
    detail=[]
    ablation=[]
    original=[]
    rows=cohort(split)
    for row in sorted(rows,key=lambda r:str(r['image_id'])):
        item=read_json(f'cache/{split}/{row["image_id"]}.json')
        assert item['file']==row['file_name'] and item['camera']==row['location']
        assert item['n_gt']==len(row['boxes'])
        meta=dict(image_id=str(row['image_id']),image=item['file'],camera=item['camera'],
                  gt_group='single' if item['n_gt']==1 else 'multi' if item['n_gt']>=2 else 'empty',
                  natural_miss_image=int(item['n_natural']>0),split=split)
        states=item['states']+cached_legacy(row,split)
        keys=set()
        for raw in states:
            r={**raw,**meta}
            label=(r['method'],r['cap'],r['match'])
            assert label not in keys
            keys.add(label)
            assert r['n_gt']==len(row['boxes']) and r['n_gt']==r['tp']+r['fn']
            assert r['tp']==r['natural_recovered']+r['original_retained']
            assert r['packets']==math.ceil(r['bytes']/BYTES)
            assert r['wire_bytes']==HC['packet_B']*r['packets']
            assert r['bytes']<=r['budget_B']
            if 'y_B' in r:
                assert r['bytes']==r['y_B']+r['z_B']+r['header_B']
            groups[label].append(r)
            detail.append(r)
        assert len(keys)==len(CAPS)*2*(len(POLICIES)+4)
        ablation.extend({**a,**meta} for a in item['ablation'])
        for r in old_prog(split,row['image_id'],384).values():
            meta2={**meta,'method':'strong_budget_selected','match':'packets'}
            if OLD['prog_sides'][str(r['cap'])]==384:
                original.append({**r,**meta2})
        for r in states:
            if r['method']=='strong_prog' and r['match']=='packets' and OLD['prog_sides'][str(r['cap'])]==256:
                original.append({**r,**meta,'method':'strong_budget_selected'})
    expected=len(rows)
    assert len(detail)==expected*len(CAPS)*2*(len(POLICIES)+4)
    for key,g in groups.items():
        method,cap,match=key
        assert len(g)==len({r['image_id'] for r in g})==expected,key
        assert sum(r['n_gt'] for r in g)==(933 if split=='test' else 311),key
        ref=groups['strong_prog',cap,match]
        assert [r['image_id'] for r in g]==[r['image_id'] for r in ref]
        assert [r['pixels'] for r in g]==[r['pixels'] for r in ref],key
        if match=='matched':
            assert [r['budget_B'] for r in g]==[r['bytes'] for r in ref],key
    return groups,detail,ablation,original


def overall(rows):
    s=baseline_overall(rows)
    for key in ('roi_mse','roi_psnr','outside_mse','outside_psnr','roi_pixel_fraction','mean_y_depth'):
        a=[r[key] for r in rows if r.get(key) is not None]
        s[key]=float(np.mean(a)) if a else None
    counts={k:sum(r.get(k,0) for r in rows) for k in
            ('header_B','y_B','z_B','records','global_actions','local_actions','local_z_records')}
    s.update(header_mean_B=counts['header_B']/len(rows),
             header_fraction=counts['header_B']/s['total_bytes'] if s['total_bytes'] else None,
             mean_records=counts['records']/len(rows),global_actions=counts['global_actions'],
             local_actions=counts['local_actions'],local_z_records=counts['local_z_records'],
             pure_global_images=sum(r.get('global_actions',0)>0 and r.get('local_actions',0)==0 for r in rows),
             truly_mixed_images=sum(r.get('global_actions',0)>0 and r.get('local_actions',0)>0 for r in rows),
             roi_quality_images=sum(r.get('roi_mse') is not None for r in rows))
    return s


def paired_quality(rows,refs,key):
    pairs=[(a,b) for a,b in zip(rows,refs) if a.get(key) is not None and b.get(key) is not None]
    if not pairs:
        return None
    cameras=sorted({a['camera'] for a,b in pairs})
    idx={c:i for i,c in enumerate(cameras)}
    values=np.zeros((len(cameras),2))
    for a,b in pairs:
        j=idx[a['camera']]
        values[j]+=(a[key]-b[key],1)
    rng=np.random.default_rng(HC['seed'])
    trials=rng.multinomial(len(cameras),np.full(len(cameras),1/len(cameras)),size=HC['bootstrap_replicates'])@values
    diff=trials[:,0]/trials[:,1]
    lo,hi=np.quantile(diff,[.025,.975])
    return dict(metric=key,delta=float(values[:,0].sum()/values[:,1].sum()),
                paired_low=float(lo),paired_high=float(hi),paired_images=len(pairs),cameras=len(cameras))


def gate():
    records,*_=data('val')
    check=[]
    for m in ('hybrid','hybrid_z'):
        r=[row for c in FOCUS for row in records[m,c,'matched']]
        reference=[row for c in FOCUS for row in records['strong_prog',c,'matched']]
        v=match_boot(r,reference,dict(method=m,scope='pooled val 2/4/6/8'),
                     {k:RATES[k] for k in ('recall','psnr','mean_bytes')})
        metric={x['metric']:x for x in v}
        ratios={c:(overall(records[m,c,'matched'])['recall']-overall(records['strong_prog',c,'matched'])['recall'])
                for c in FOCUS}
        clear=(metric['recall']['delta']>=HC['gate_min_pooled_recall_gain'] and metric['recall']['paired_low']>0
               and min(ratios.values())>=-HC['gate_max_per_budget_recall_loss']
               and overall(r)['mean_bytes']<=(1+HC['gate_max_mean_actual_byte_increase'])*overall(reference)['mean_bytes'])
        check.append(dict(method=m,passes=bool(clear),per_budget_recall_difference=ratios,intervals=v))
    result=dict(train=any(r['passes'] for r in check),methods=check)
    atomic(HERE/'training_gate.json',result)
    return result


def comparisons(groups,split):
    points=[]
    intervals=[]
    near=[]
    subgroup=[]
    for (method,cap,track),rows in groups.items():
        tags=dict(split=split,method=method,cap=cap,match=track,side=HC['side'])
        points.append({**tags,**overall(rows)})
        refs=groups['strong_prog',cap,track]
        assert [a['image_id'] for a in rows]==[b['image_id'] for b in refs]
        if split=='test':
            limits=[('strong_prog',refs)]
            if method in ('hybrid','hybrid_z','spatial','roi'):
                limits.append(('global',groups['global',cap,track]))
            for ref,target in limits:
                tag={**tags,'reference':ref,'scope':'full_cohort'}
                intervals.extend(match_boot(rows,target,tag,RATES))
                if ref=='global':
                    for metric in ('roi_psnr','outside_psnr'):
                        q=paired_quality(rows,target,metric)
                        if q:
                            intervals.append({**tag,**q})
                if track=='matched' and method!='strong_prog' and ref=='strong_prog':
                    same=[(a,b) for a,b in zip(rows,target) if b['bytes'] and a['bytes']>=b['bytes']*.95]
                    meta={**tags,'reference':ref,'scope':'actual_bytes_in_95_to_100_percent','images':len(same)}
                    if same:
                        a,b=zip(*same)
                        at,bt=overall(a),overall(b)
                        near.append({**meta,**at,'reference_recall':bt['recall'],'reference_psnr':bt['psnr'],
                                     'reference_mean_B':bt['mean_bytes']})
                        if len(same)>=10:
                            intervals.extend(match_boot(a,b,{**meta,'paired_images':len(same)},RATES))
                    else:
                        near.append(meta)
        for sub in ('single','multi','natural_miss'):
            def includes(r):
                return bool(r['natural_miss_image']) if sub=='natural_miss' else r['gt_group']==sub
            part=[r for r in rows if includes(r)]
            assert part
            subgroup.append({**tags,'subgroup':sub,**overall(part)})
            if split=='test' and method in ('hybrid','hybrid_z') and cap in FOCUS and track=='matched':
                ref=[r for r in refs if includes(r)]
                intervals.extend(match_boot(part,ref,{**tags,'reference':'strong_prog','scope':sub},
                                            {k:RATES[k] for k in ('recall','natural_recovery','psnr')}))
    return points,intervals,near,subgroup


def summarize_z(raw):
    by=defaultdict(list)
    for r in raw:
        by[r['split'],r.get('grid'),r.get('group'),r['mode']].append(r)
    out=[]
    for (split,grid,group,mode),rows in by.items():
        mean=lambda k: float(np.mean([r[k] for r in rows]))
        out.append(dict(split=split,grid=grid,group=group,mode=mode,images=len(rows),
                        mean_new_y_B=mean('new_y_B'),mean_new_z_B=mean('new_z_B'),
                        mean_header_B=mean('new_header_B'),mean_record_B=mean('record_B'),
                        mean_stream_B=mean('stream_B'),mean_y_difference_B=mean('delta_y_B'),
                        mean_total_difference_B=mean('delta_record_B'),
                        images_y_saving=sum(r['delta_y_B']<0 for r in rows),
                        images_net_saving=sum(r['delta_record_B']<0 for r in rows)))
    return out


def smoke_rows():
    diag,ab=[],[]
    for row in cohort('smoke'):
        item=read_json(f'cache/smoke/{row["image_id"]}.json')
        diag.extend(dict(image=row['file_name'],camera=row['location'],**r) for r in item['smoke'])
        ab.extend(dict(image=row['file_name'],camera=row['location'],split='smoke',**r) for r in item['ablation'])
    return diag,ab


def figures(points,z):
    packets={(r['method'],r['cap']):r for r in points if r['split']=='test' and r['match']=='packets'}
    for x,y,file,xlabel,ylabel in (
        ('cap','recall','packet_recall','400-byte packet budget','Animal recall'),
        ('actual_bpp','recall','rate_recall','Payload bits / coding pixel','Animal recall'),
        ('actual_bpp','psnr','rate_psnr','Payload bits / coding pixel','PSNR (dB)'),
    ):
        fig,ax=plt.subplots(figsize=(8.4,4.5))
        for m,label in LABEL.items():
            rs=[packets[m,c] for c in CAPS if packets[m,c][y] is not None]
            ax.plot([r[x] for r in rs],[r[y] for r in rs],marker='.',label=label,
                    linestyle='--' if m=='oracle_gt' else '-')
        ax.set(xlabel=xlabel,ylabel=ylabel)
        if x=='cap':
            ax.set_xticks(CAPS)
        ax.legend(ncol=2,fontsize=7)
        fig.tight_layout()
        fig.savefig(HERE/'figures'/f'{file}.png',dpi=155)
        plt.close(fig)
    groups=[r for r in z if r['split']=='test']
    labels={'fixed_base_z':'Base z','local_z8':'Local +8 z','global_z8':'Global +8 z','global_full_z':'Global full z'}
    fig,ax=plt.subplots(figsize=(7,4))
    x=np.arange(len(groups))
    y=np.array([r['mean_new_y_B'] for r in groups])
    j=np.array([r['mean_new_z_B'] for r in groups])
    ax.bar(x,y,label='New y entropy bytes')
    ax.bar(x,j,bottom=y,label='New z entropy bytes')
    ax.bar(x,[r['mean_header_B'] for r in groups],bottom=y+j,label='Record header')
    ax.set(xticks=x,xticklabels=[labels[r['mode']] for r in groups],ylabel='Mean actual bytes')
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE/'figures'/'z_entropy_ablation.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,5.4))
    labels=[('smoke_source','Source'),('smoke_base','Global base'),('smoke_local','Local y added first'),
            ('smoke_local_then_global','Global action fills missing y'),
            ('smoke_local_global_local','Second local action'),('smoke_final_depth','Final y depth')]
    for ax,(file,title) in zip(axes.flat,labels):
        if file=='smoke_final_depth':
            d=np.load(HERE/'examples'/f'{file}.npy')
            ax.imshow(d,aspect='auto',interpolation='nearest',cmap='viridis')
            for n in np.unique(d):
                a,b=np.argwhere(d==n).mean(0)
                ax.text(b,a,str(n),ha='center',va='center',color='white',fontsize=8)
        else:
            ax.imshow(plt.imread(HERE/'examples'/f'{file}.png'))
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(HERE/'figures'/'hybrid_record_sequence.png',dpi=155)
    plt.close(fig)


def fmt(x):
    return '—' if x is None else f'{x:.2f}'


def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'


def pp(x):
    return '—' if x is None else f'{100*x:+.2f} pp'


def report():
    cfg=read_json('frozen_hybrid.json')
    verdict=read_json('training_gate.json')
    race=defaultdict(list)
    for phase in ('race','race_extra'):
        for path in sorted((HERE/'cache'/phase).glob('*.json')):
            item=json.loads(path.read_text())
            for r in item['states']:
                race[r['spec'],r['cap'],r['method']].append({**r,'camera':item['camera']})
    assert all(len(x)==200 for x in race.values())
    from experiment_h import spec_id
    write_csv('validation_candidate_by_budget.csv',
              [dict(spec=k,cap=c,method=m,chosen=int(spec_id(cfg['by_cap'][str(c)])==k),**overall(v))
               for (k,c,m),v in race.items()])
    all_points=[];ci=[]; all_near=[]; subgroup=[]; details=[]; originals=[]
    smoke,all_ab=smoke_rows()
    for split in ('val','test'):
        g,d,a,o=data(split)
        p,b,n,s=comparisons(g,split)
        all_points.extend(p); ci.extend(b); all_near.extend(n); subgroup.extend(s)
        details.extend(d); all_ab.extend(a); originals.extend(o)
    results=summarize_z(all_ab)
    write_csv('rate_detection_quality.csv',all_points)
    write_csv('camera_paired_ci.csv',ci)
    write_csv('near_equal_actual_bytes.csv',all_near)
    write_csv('subgroup_results.csv',subgroup)
    write_csv('per_image_tp_fp_fn.csv',details)
    write_csv('smoke_progression.csv',smoke)
    write_csv('z_ablation_per_image.csv',all_ab)
    write_csv('z_ablation_summary.csv',results)
    figures(all_points,results)
    write_report(all_points,ci,subgroup,results,originals,cfg,verdict)
    print('verified val/test 200/600 across all methods, cameras, caps and both matching rules',len(details),flush=True)


def write_report(points,ci,groups,z,originals,cfg,verdict):
    test={(r['method'],r['cap'],r['match']):r for r in points if r['split']=='test'}
    spec=cfg['spec']
    fmt_ci=lambda x:f"{pp(x['delta'])}（{pp(x['paired_low'])} 至 {pp(x['paired_high'])}）"
    def delta(m,c,track,metric,ref='strong_prog',scope='full_cohort'):
        return next(r for r in ci if (r['method'],r['cap'],r['match'],r['metric'],r['reference'],r['scope'])==
                    (m,c,track,metric,ref,scope))
    lines=['# ProgDTD 全局—局部混合渐进编码实验','',
           '20 张验证抽样完成真实码流检查。另取 20 张不重叠验证图筛选可用配置，再在完整 200 张验证集比较。'
           '最终冻结评估使用 600 张历史测试图、155 个相机位置和 933 个人工目标框。',
           f"作为局部 z 固定消融锚点的 8 包配置为模型槽 {spec['model']}（{MODELS[spec['model']].name}）、256px、"
           f"{spec['grid']}×{spec['grid']} 潜变量分块、{spec['step']} 通道组、基础 y/z 前缀 {spec['base']}。"
           '筛选覆盖六个权重、2×2/4×4、4/8/16/32 通道组和四种基础前缀。'
           '采用平衡轮换的 48 项候选，复用整图分析、熵记录、接收端符号和检测状态。'
           '重点预算各自在验证集锁定配置，同一档的所有新策略共用配置；12、16、24 包沿用 8 包配置。','',
           '| 包数 | 权重槽 | 潜变量网格 | 通道组 | 基础 y/z |',
           '|---:|---:|---|---:|---|',
           *[f"| {cap} | {v['model']} | {v['grid']}×{v['grid']} | {v['step']} | {v['base'][0]}/{v['base'][1]} |"
             for cap,v in cfg['by_cap'].items()],'',
           '## 依赖和码流核查','',
           '初始记录给出模型、图像尺寸和全局 y/z 基础前缀。后续记录携带潜变量矩形、y 通道段和基础层依赖。'
           '全局动作推进全图最低通道深度，跳过已经局部增强的范围，相邻且深度相同的缺口合并发送。'
           '接收端按记录顺序检查每个位置的通道连续性。20 张检查逐符号通过局部→全局→局部的往返解码，'
           '已发送 y 保持不变，重复注入的 y 记录被拒绝。',
           '混合策略把可行全局方案与全局/局部贪心方案的边际收益比较，允许整图回退。'
           '部署时用发送端 ROI 与整图潜变量残差量作代理，GT 贪心只按真值重排动作，用于诊断。','',
           '## 同报文预算测试','',
           '| 包数 | 强 ProgDTD | H.265 | WebP | JPEG | 统一全局 | 纯空间 | ROI | 混合 | 混合+局部 z |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in CAPS:
        order=('strong_prog','hevc','webp','jpeg','global','spatial','roi','hybrid','hybrid_z')
        lines.append('| '+str(c)+' | '+' | '.join(pct(test[m,c,'packets']['recall']) for m in order)+' |')
    lines.extend(['','同表各方法重建评价尺寸为最长边 256px。已完成的 ProgDTD、H.265、WebP、JPEG 结果直接取上一轮缓存。'
                  '16、24 包的旧实验整体最优 ProgDTD 曾选 384px，另列其 Recall 和字节用于量化选尺寸的收益。','',
                  '| 包数 | 独立选尺寸的旧强 ProgDTD | Recall | 实际平均 B |','|---:|---:|---:|---:|'])
    for c in (16,24):
        r=[x for x in originals if x['split']=='test' and x['cap']==c]
        s=overall(r)
        lines.append(f"| {c} | {r[0]['side']} | {pct(s['recall'])} | {s['mean_bytes']:.0f} |")
    lines.extend(['','## 逐图实际字节上限匹配','',
                  '每张图使用同尺寸强 ProgDTD 已用载荷 B 作上限，包含该基线未服务时的 0B。'
                  '近等字节配对表另列使用该上限 95%–100% 的双方服务图。括号为相机位置配对 95% 区间。','',
                  '| 包数 | 策略 | Recall | 相对强基线 Recall 差 | 实际平均 B / 基线 B | PSNR 差 dB |',
                  '|---:|---|---:|---:|---:|---:|'])
    for c in CAPS:
        b=test['strong_prog',c,'matched']
        for m in ('hybrid','hybrid_z'):
            r=test[m,c,'matched']
            q=delta(m,c,'matched','psnr')
            lines.append(f"| {c} | {LABEL[m]} | {pct(r['recall'])} | {fmt_ci(delta(m,c,'matched','recall'))} | "
                         f"{r['mean_bytes']:.0f} / {b['mean_bytes']:.0f} | {fmt(q['delta'])} |")
    lines.extend(['','8 包同报文预算时，混合+局部 z 相对统一全局的 ROI 内外失真如下。'
                  '发送端 MD ROI 使用 ≥0.1 的动物预测框并集。ROI 内 PSNR 只纳入 ROI 非空且成功服务的图。'
                  '已完成的旧缓存含整体 PSNR/SSIM，ROI 内外画质仅为本轮重新构建的混合方案报告。','',
                  '| 方案 | ROI 内 PSNR | ROI 外 PSNR | 实际平均记录头 B | 仅全局增强图 | 两类增强都用到的图 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for m in ('global','hybrid','hybrid_z'):
        x=test[m,8,'packets']
        lines.append(f"| {LABEL[m]} | {fmt(x['roi_psnr'])} | {fmt(x['outside_psnr'])} | {x['header_mean_B']:.1f} | "
                     f"{x['pure_global_images']} | {x['truly_mixed_images']} |")
    lines.extend(['','## 局部 z 熵模型消融','',
                  '选同一个发送端 ROI 投影块，没有 ROI 时用固定中央块。四种码流的新增 y 区域、通道段和量化符号完全相同，'
                  '逐符号校验。全局 +8 z 与局部 +8 z 增加相同通道数，但空间支持域不同。'
                  '增强 z 只影响当前新增 y 的熵索引，已发送 y 的索引和符号不变。','',
                  '| z 条件 | 新 y 平均 B | 新 z 平均 B | 单条增强总 B | 相对固定基础 z 总差 B | 实际省字节图数 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in z:
        if r['split']=='test':
            lines.append(f"| {r['mode']} | {r['mean_new_y_B']:.2f} | {r['mean_new_z_B']:.2f} | "
                         f"{r['mean_record_B']:.2f} | {r['mean_total_difference_B']:+.2f} | {r['images_net_saving']} |")
    lines.extend(['','## 分场景与训练判定','',
                  '单动物图含一个人工框，多动物图含至少两个框，自然漏检图含至少一个原图参考漏检框。'
                  '自然漏检图可与单动物图或多动物图重叠。下表为 8 包同总预算。','',
                  '| 组别 | 图数 | 强 ProgDTD Recall | 混合+z Recall | 混合+z 自然漏检恢复 |',
                  '|---|---:|---:|---:|---:|'])
    ix={(r['method'],r['subgroup']):r for r in groups if r['split']=='test' and r['cap']==8 and r['match']=='packets'}
    for group in ('single','multi','natural_miss'):
        a,b=ix['strong_prog',group],ix['hybrid_z',group]
        lines.append(f"| {group} | {a['images']} | {pct(a['recall'])} | {pct(b['recall'])} | {pct(b['natural_recovery'])} |")
    lines.extend(['','训练门槛在验证集使用 2/4/6/8 包逐图实际字节匹配的合并结果。'
                  '要求相对强基线 Recall 提高至少 2 pp、配对 95% 区间下限大于 0、任何一档损失不超过 1 pp，并保持相近字节。'])
    for a in verdict['methods']:
        q=next(r for r in a['intervals'] if r['metric']=='recall')
        lines.append(f"- {LABEL[a['method']]} 的合并验证 Recall 差为 {fmt_ci(q)}。")
    if verdict['train']:
        path=HERE/'training_results.md'
        lines.append(path.read_text() if path.exists() else '验证门槛已达到，短程训练结果等待汇总。')
    else:
        lines.append('未达到门槛，本轮未启动短程联合丢弃训练。')
    lines.extend(['','## 口径与复跑','',
                  '- 每包 400B，应用头 8B，载荷 392B。载荷计入帧头、记录头和真实 rANS 字节。'
                  'Bpp 使用编码尺寸的宽×高作分母，包括未服务图。无足够预算时发送 0B，图和人工框保留在召回分母。',
                  '- 所有新检测使用 MD V6 Compact 640，置信度 0.2，IoU 0.5。自然漏检使用同批历史原图检测参考。'
                  '配对 Bootstrap 以相机位置为簇，2,500 次重采样。同表质量以同尺寸原图为基准；PSNR/SSIM 的配对只用双方有定义的图。',
                  '- 933 是框数，同一动物可能在多帧重复出现。WCS 历史测试集已重复使用，发布版可能漏标，MegaDetector 训练数据可能重叠。最终论文需另设独立测试集。',
                  '', '运行 ./run.sh 可复跑并从逐图缓存续跑。冻结选择保存在 frozen_hybrid.json，实际码流在 examples/，逐图与汇总表为 CSV。'])
    (HERE/'HYBRID_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='gate':
        print(json.dumps(gate(),ensure_ascii=False))
    else:
        report()
