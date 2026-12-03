"""Rate decomposition, paired camera inference, report and independent replay."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from local_experiment import *
from hybrid_io import write_csv
from hybrid_report import cached_legacy, overall as system_mean
from summary import match_boot

FACTOR=(BASELINE,'compact_header_old_z','old_header_reused_z','compact_header_reused_z')
METHODS={'compact_legacy':'Compact + independent z','compact_reuse':'Compact + reusable z',
         'strong_prog':'Tuned ProgDTD','roi':'ROI spatial','hybrid_z':'Previous hybrid + z',
         'hevc':'H.265 All-Intra','webp':'WebP','jpeg':'JPEG'}
COMPONENTS=('base_y_B','base_z_B','enh_y_B','enh_z_B','repeated_z_B','y_records','context_records',
            'physical_records','transmitted_z_symbols','overlapping_z_symbols','head_B',
            'packet_headers_B','padding_B','payload_B','packets','wire_B')
RATES={'recall':('tp','n_gt'),'precision':('tp','positive'),'small_recall':('tp_small','n_small'),
        'service_rate':('served','images'),'psnr':('psnr','valid_psnr'),'ssim':('ssim','valid_ssim'),
        'mean_bytes':('bytes','images'),'natural_recovery':('natural_recovered','n_natural')}


def data_files(stage,split):
    rows=cohort(split)
    root=HERE/'cache'/stage
    assert len(list(root.glob('*.json')))==len(rows),stage
    for row in sorted(rows,key=lambda r:str(r['image_id'])):
        state=read(str(root/f'{row["image_id"]}.json'))
        assert state['id']==str(row['image_id']) and state['camera']==row['location']
        assert state['file']==row['file_name']
        yield row,state


def common(r):
    return dict(image_id=str(r['image_id']),camera=r['location'],file_name=r['file_name'])


def physical_head(r):
    B=r['payload_B']
    pk=math.ceil(B/CAPACITY)
    return dict(packets=pk,packet_headers_B=8*pk,padding_B=CAPACITY*pk-B,wire_B=400*pk)


def factorial(stage,split):
    frozen=rec_id(*read('frozen_local.json')['recipe'])
    rows=[]; scans=[]; old=[]
    for r,cache in data_files(stage,split):
        meta={**common(r),'split':split,'historical_exact':cache['historical_exact']}
        o=cache['original']
        archive=cache['historical']
        assert o['payload_B']==o['head_B']+o['base_y_B']+o['base_z_B']+o['enh_y_B']+o['enh_z_B']
        old.append({**meta,**o,'historical_head_B':archive['header_B'],'historical_payload_B':archive['bytes'],
                    'historical_y_records':archive['records']-1})
        scan_rows=[s for s in cache['values'] if s['group']=='scan']
        scans.extend({**meta,**s} for s in scan_rows)
        source={s['mode']:s for s in cache['values'] if s['group']=='factorial'}
        for method in FACTOR:
            if method in FACTOR[:2] or split=='test':
                point={**source[method]}
            else:
                p=next(s for s in scan_rows if s['recipe']==frozen)
                point={**p,'mode':method}
                if method=='old_header_reused_z':
                    point.update(payload_B=p['old_shared_payload_B'],head_B=p['old_shared_head_B'],
                                 physical_records=1+p['context_records']+p['y_records'])
                    point.update(physical_head(point))
            B=point['payload_B']
            assert B==point['head_B']+point['base_y_B']+point['base_z_B']+point['enh_y_B']+point['enh_z_B']
            assert point['wire_B']==B+point['packet_headers_B']+point['padding_B']
            rows.append({**meta,**point,'original_B':o['payload_B'],'configuration':method,'recipe':frozen,
                         'saved_B':o['payload_B']-B,'relative_saving':1-B/o['payload_B']})
    return rows,scans,old


def smokes():
    root=HERE/'cache'/'smoke'
    assert len(list(root.glob('*.json')))==20
    out=[]
    for p in sorted(root.glob('*.json')):
        item=json.loads(p.read_text())
        out.extend(dict(image_id=item['id'],camera=item['camera'],file_name=item['file'],**r) for r in item['values'])
    assert all(r['same_final_y']==1 for r in out)
    return out


def reduce_components(rows):
    sizes={k:float(np.mean([r.get(k,0) for r in rows])) for k in COMPONENTS}
    return dict(**sizes,images=len(rows),historical_exact=sum(r.get('historical_exact',0) for r in rows),
                encode_s=mean_optional(rows,'encode_s'),decode_s=mean_optional(rows,'decode_s'))


def mean_optional(rows,key):
    valid=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(valid)) if valid else None


def fixed_ci(rows):
    factor=defaultdict(list)
    for r in rows:
        factor[r['split'],r['configuration']].append(r)
    results=[]
    for (split,conf),right in factor.items():
        left=factor[split,BASELINE]
        assert [r['image_id'] for r in right]==[r['image_id'] for r in left]
        cameras=sorted({r['camera'] for r in left})
        idx={x:i for i,x in enumerate(cameras)}
        v=np.zeros((len(cameras),4))
        for a,b in zip(left,right):
            v[idx[a['camera']]]+=(a['payload_B'],b['payload_B'],a['wire_B'],b['wire_B'])
        rng=np.random.default_rng(CFG['seed'])
        trials=rng.multinomial(len(cameras),np.full(len(cameras),1/len(cameras)),size=CFG['bootstrap_replicates'])
        draws=trials@v
        values=1-draws[:,1]/draws[:,0]
        lo,hi=np.quantile(values,[.025,.975])
        wlo,whi=np.quantile(1-draws[:,3]/draws[:,2],[.025,.975])
        results.append(dict(split=split,configuration=conf,paired_low=float(lo),paired_high=float(hi),
                            wire_saving=1-float(v[:,3].sum()/v[:,2].sum()),
                            wire_paired_low=float(wlo),wire_paired_high=float(whi),
                            rate_saving=1-float(v[:,1].sum()/v[:,0].sum()),cameras=len(cameras),
                            mean_saved_B=float((v[:,0]-v[:,1]).sum()/len(left)),
                            n_saving=sum(r['relative_saving']>0 for r in right),
                            n_at_least_five_percent=sum(r['relative_saving']>=.05 for r in right),
                            **reduce_components(right)))
    return results


def baselines(row,split):
    values=cached_legacy(row,split)
    path=HYBRID/'cache'/split/f'{row["image_id"]}.json'
    for r in json.loads(path.read_text())['states']:
        if r['method'] in ('roi','hybrid_z'):
            values.append(r)
    results=[]
    for r in values:
        assert r['n_gt']==len(row['boxes'])
        results.append({**r,'match':'packet' if r['match']=='packets' else r['match']})
    assert len(results)==6*len(CAPS)*2,(row['file_name'],len(results))
    return results


def system_data(split):
    by=defaultdict(list); detail=[]
    for row,item in data_files('system_'+split,split):
        meta={**common(row),'split':split}
        seen=set()
        for raw in item['states']+baselines(row,split):
            r={**raw,**meta}
            r.setdefault('head_B',r.get('header_B',0))
            r.setdefault('packet_headers_B',8*r['packets'])
            r.setdefault('padding_B',392*r['packets']-r['bytes'])
            key=(r['method'],r['cap'],r['match'])
            assert key not in seen
            seen.add(key)
            assert r['tp']+r['fn']==len(row['boxes'])
            assert r['tp']==r['natural_recovered']+r['original_retained']
            assert r['bytes']<=r['budget_B']
            assert r['wire_bytes']==400*r['packets'] and r['packets']==math.ceil(r['bytes']/CAPACITY)
            if r['method'].startswith('compact') and r['served']:
                assert r['bytes']==r['base_y_B']+r['base_z_B']+r['enh_y_B']+r['enh_z_B']+r['head_B']
            by[key].append(r)
            detail.append(r)
        assert len(seen)==8*len(CAPS)*2
    for (m,cap,track),rs in by.items():
        ref=by['strong_prog',cap,track]
        n=600 if split=='test' else 200
        assert len(rs)==len({r['image_id'] for r in rs})==n
        assert sum(r['n_gt'] for r in rs)==(933 if split=='test' else 311)
        assert [r['pixels'] for r in rs]==[r['pixels'] for r in ref]
        if track=='matched':
            assert [r['budget_B'] for r in rs]==[r['bytes'] for r in ref]
    return by,detail


def gate():
    factors,_,_=factorial('fixed_val','val')
    saving=next(r for r in fixed_ci(factors) if r['configuration']=='compact_header_reused_z')
    gs,_=system_data('val')
    result={}
    for track in ('packet','matched'):
        ref=[r for c in FOCUS for r in gs['strong_prog',c,track]]
        rs=[r for c in FOCUS for r in gs['compact_reuse',c,track]]
        ci=match_boot(rs,ref,dict(scope=f'validation pooled 2/4/6/8 {track}'),
                      {k:RATES[k] for k in ('recall','psnr','mean_bytes','service_rate')})
        result[track]=ci
    q={r['metric']:r for r in result['matched']}
    payload_ok=saving['rate_saving']>=CFG['gate_min_saving'] and saving['paired_low']>0
    system_ok=(q['recall']['delta']>=-CFG['gate_max_pooled_recall_loss_pp']/100
               and q['psnr']['delta']>=-CFG['gate_max_pooled_psnr_loss_db'])
    out=dict(train=bool(payload_ok and system_ok),payload_ok=bool(payload_ok),system_ok=bool(system_ok),
             fixed=saving,system=result)
    atomic(HERE/'training_gate.json',out)
    print('training gate',out['train'],'fixed saving',saving['rate_saving'],'matched recall',q['recall']['delta'],
          'matched PSNR',q['psnr']['delta'],flush=True)
    return out


def points(groups,split):
    out=[]; intervals=[]
    for (m,c,track),rs in groups.items():
        info=dict(split=split,method=m,cap=c,match=track,side=256)
        score=system_mean(rs)
        new={'head_B':mean_optional(rs,'head_B'),'enh_z_B':mean_optional(rs,'enh_z_B'),
             'repeated_z_B':mean_optional(rs,'repeated_z_B'),'context_records':mean_optional(rs,'context_records'),
             'y_records':mean_optional(rs,'y_records'),'packet_headers_B':mean_optional(rs,'packet_headers_B'),
             'padding_B':mean_optional(rs,'padding_B')}
        out.append({**info,**score,**new})
        if split=='test':
            for name in ['strong_prog']+(['compact_legacy'] if m=='compact_reuse' else []):
                refs=groups[name,c,track]
                intervals.extend(match_boot(rs,refs,{**info,'reference':name},RATES))
    return out,intervals


def near_equal(groups,split):
    out=[]
    for cap in CAPS:
        refs=groups['strong_prog',cap,'matched']
        for m in ('compact_legacy','compact_reuse'):
            rs=groups[m,cap,'matched']
            pairs=[(a,b) for a,b in zip(rs,refs) if b['bytes'] and a['bytes']>=.95*b['bytes']]
            if not pairs:
                out.append(dict(split=split,cap=cap,method=m,paired_images=0))
                continue
            a,b=zip(*pairs)
            sa,sb=system_mean(a),system_mean(b)
            out.append(dict(split=split,cap=cap,method=m,paired_images=len(a),
                            recall=sa['recall'],reference_recall=sb['recall'],psnr=sa['psnr'],reference_psnr=sb['psnr'],
                            mean_bytes=sa['mean_bytes'],reference_mean_bytes=sb['mean_bytes']))
    return out


def plot_data(ps,scan,fs):
    figures=HERE/'figures'
    test={(p['method'],p['cap']):p for p in ps if p['split']=='test' and p['match']=='packet'}
    for x,y,name in [('cap','recall','packet_recall'),('actual_bpp','psnr','rate_psnr'),
                     ('actual_bpp','recall','rate_recall')]:
        fig,ax=plt.subplots(figsize=(8.1,4.6))
        for m,label in METHODS.items():
            rows=[test[m,c] for c in CAPS if test[m,c][y] is not None]
            ax.plot([r[x] for r in rows],[r[y] for r in rows],'.-',label=label)
        ax.set(xlabel='400-byte packet budget' if x=='cap' else 'Application payload bits / coding pixel',
               ylabel='Animal recall' if y=='recall' else 'Mean served PSNR (dB)')
        if x=='cap':
            ax.set_xticks(CAPS)
        ax.legend(fontsize=7,ncol=2)
        fig.tight_layout()
        fig.savefig(figures/f'{name}.png',dpi=155)
        plt.close(fig)
    rows=[x for x in fs if x['split']=='test']
    fig,ax=plt.subplots(figsize=(8.2,4.7))
    ticks=np.arange(len(rows))
    bottoms=np.zeros(len(rows))
    for k,label in [('base_y_B','Base y'),('base_z_B','Base z'),('enh_y_B','Extra y'),('enh_z_B','Extra z'),
                    ('head_B','Frame / record metadata'),('packet_headers_B','Packet headers'),('padding_B','Packet padding')]:
        a=[r[k] for r in rows]
        ax.bar(ticks,a,bottom=bottoms,label=label)
        bottoms+=a
    ax.set(xticks=ticks,xticklabels=['Old / old z','Compact / old z','Old / reuse','Compact / reuse'],
           ylabel='Mean bytes per image')
    ax.legend(fontsize=7,ncol=2)
    fig.tight_layout()
    fig.savefig(figures/'fixed_state_byte_breakdown.png',dpi=155)
    plt.close(fig)


def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'


def pp(x):
    return '—' if x is None else f'{100*x:+.2f} pp'


def fmt(x,n=2):
    return '—' if x is None else f'{x:.{n}f}'


def verify():
    setup()
    codecs={}
    result=[]
    with torch.inference_mode():
        for path in sorted((HERE/'examples').glob('*.packets')):
            data=unpacketize(path.read_bytes())
            assert data==path.with_suffix('.payload').read_bytes()
            model=data[4]
            if model not in codecs:
                codecs[model]=SpatialCodec(model)
            codec=codecs[model]
            if data[:4]==b'LHY1':
                rx=parse_compact(codec,data)
                image=to_image(codec.raw_reconstruct(rx.y,rx.rx.size))
            elif 'old_header_reused_z' in path.name:
                rx=parse_old_shared(codec,data)
                image=to_image(codec.raw_reconstruct(rx.y,rx.rx.size))
            else:
                rx,rs=parse_stream(codec,data)
                image=rx.image(rs)[0]
            maximum=None
            jpg=path.with_suffix('.png')
            if jpg.exists():
                d=np.abs(np.asarray(image,dtype=np.int16)-np.asarray(Image.open(jpg),dtype=np.int16))
                maximum=int(d.max())
                assert maximum<=2,(path.name,maximum)
            result.append(dict(example=path.name,packet_count=path.stat().st_size//400,
                               payload_B=len(data),max_pixel_delta=maximum))
    assert len(result)>=12,len(result)
    assert len(list((HERE/'cache/fixed_test').glob('*.json')))==600
    assert len(list((HERE/'cache/system_test').glob('*.json')))==600
    for item in ('LOCAL_HYPERPRIOR_RESULTS.md','fixed_state_factorial.csv','system_results.csv',
                 'camera_paired_ci.csv','figures/fixed_state_byte_breakdown.png','run.sh'):
        assert (HERE/item).stat().st_size>0
    atomic(HERE/'verification.json',result)
    print('replayed',len(result),'examples and verified all artifact counts',flush=True)


def report():
    fixed_all=[]; scan_all=[]; overhead=[]; detail=[]; result=[]; ci=[]; near=[]
    for split in ('val','test'):
        rs,ss,oo=factorial('fixed_'+split,split)
        fixed_all.extend(rs); scan_all.extend(ss); overhead.extend(oo)
        gs,d=system_data(split)
        p,u=points(gs,split)
        detail.extend(d); result.extend(p); ci.extend(u)
        near.extend(near_equal(gs,split))
    fs=fixed_ci(fixed_all)
    group=defaultdict(list)
    for r in scan_all:
        group[r['split'],r['recipe']].append(r)
    scan=[dict(split=s,recipe=k,**reduce_components(rr)) for (s,k),rr in group.items()]
    write_csv('smoke_context_scan.csv',smokes())
    write_csv('fixed_state_factorial.csv',fixed_all)
    write_csv('fixed_state_summary.csv',fs)
    write_csv('context_scan_summary.csv',scan)
    write_csv('context_scan_per_image.csv',scan_all)
    write_csv('historical_8p_overhead_per_image.csv',overhead)
    write_csv('system_results.csv',result)
    write_csv('system_per_image.csv',detail)
    write_csv('camera_paired_ci.csv',ci)
    write_csv('near_equal_actual_bytes.csv',near)
    plot_data(result,scan,fs)
    write_report(fs,scan,overhead,result,ci)
    print('verified rows',len(fixed_all),len(detail),len(overhead),flush=True)


def write_report(fs,scan,overhead,result,ci):
    verdict=read('training_gate.json')
    frozen=read('frozen_local.json')
    tests={(r['method'],r['cap'],r['match']):r for r in result if r['split']=='test'}
    oe=[r for r in overhead if r['split']=='test']
    avg=lambda k:float(np.mean([r[k] for r in oe]))
    fac={(r['split'],r['configuration']):r for r in fs}
    old=fac['test',BASELINE]
    packed=fac['test','compact_header_reused_z']
    shorthand={'fixed':'固定基础 z','global':'全局自适应 z','independent':'独立局部 z',
               'adjacent':'相邻块共享 z','cross_group':'跨通道组复用 z'}
    mechanism,extra,halo=frozen['recipe']
    lines=['# 自适应局部超先验与紧凑码流','',
           '20 张图检查真实序列化、追加解码与错误依赖拒绝。200 张验证图冻结 z 方案及系统配置。'
           '600 张历史 WCS 测试图只用于解锁后的探索性评估，含 933 个标注框。'
           '已有检测、强 ProgDTD、ROI、H.265、WebP 和 JPEG 对照沿用缓存。','',
           '## 8 包原版混合+z 开销','',
           f"上一轮落盘记录的平均头部 **{avg('historical_head_B'):.2f}B**，"
           f"来自 **9B 帧头 + 平均 {avg('historical_y_records')+1:.2f} 条 17B 记录**（含基础层记录）。"
           '每个旧记录的类型、依赖、通道和坐标等字段共 9B，y/z 两个长度字段共 8B。'
           f"重放的逐图字节组件完全一致 {sum(r['historical_exact'] for r in oe)}/{len(oe)} 张。"
           '下表为对应数据重放后的实际序列化口径。','',
           '| 基础 y B | 基础 z B | 增强 y B | 增强 z B | 完全重复 z B | 记录和帧头 B | 应用包头 B | 末包填充 B | 平均线缆 B |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
           '| '+' | '.join(fmt(avg(k)) for k in ('base_y_B','base_z_B','enh_y_B','enh_z_B','repeated_z_B','head_B',
                                                  'packet_headers_B','padding_B','wire_B'))+' |',
           f"平均发送 {avg('transmitted_z_symbols'):.1f} 个增强 z 符号，其中 "
           f"{avg('overlapping_z_symbols'):.1f} 个先前在同一通道及位置发送过。"
           '完全重复 z B 只计算矩形、通道段和编码字节均相同的完整上下文。'
           '不同矩形的部分重叠另外数符号，避免按比例虚估可省字节。','',
           '## 紧凑格式与固定重建消融','',
           '紧凑格式用网格边界号编码矩形、通道组编号编码增量，省去逐条父记录号。'
           '预期起始深度用于依赖校验，批内 z 表以 ID 复用。接收端检查每个位置的深度与上下文状态，'
           '真实追加解码后已发送整数 y 保持相同；20 张检查拒绝重复 y、未知 z 引用和截断流。'
           '本权重的 GaussianConditional 只使用尺度索引；增强 z 改变概率分配，y 的量化均值保持为零。'
           'z 的中位数量化沿用原熵瓶颈。基础 z 较浅时，补充超先验可让新增 y 使用更适合当前符号的尺度表，'
           '因此相同的 y 能得到较短的 rANS 串。四种条件真实编码和解码，相对旧流的最终量化 y 与空间深度逐元素一致。',
           f"验证选中 **{shorthand[mechanism]}、新增 {extra} 个 z 通道、支持域 halo={halo}**。"
           '20 张检查扫描新增 4/8/16/32 通道及 halo 0/1；验证集复核各结构模式入围者，'
           '测试只使用冻结配方。旧头+复用 z 使用实际 17B 上下文定义记录和引用记录。','',
           '| 真实格式 | 平均 y B（基础+增强） | 平均 z B（基础+增强） | 平均头 B | 平均载荷 B | 平均线缆 B | 相对旧流节省 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for c in FACTOR:
        r=fac['test',c]
        lines.append(f"| {c} | {r['base_y_B']+r['enh_y_B']:.2f} | {r['base_z_B']+r['enh_z_B']:.2f} | "
                     f"{r['head_B']:.2f} | {r['payload_B']:.2f} | {r['wire_B']:.2f} | {pct(r['rate_saving'])} |")
    lines.extend(['',
        f"紧凑+复用的固定重建载荷从 **{old['payload_B']:.2f}B** 降至 **{packed['payload_B']:.2f}B**，"
        f"节省 **{pct(packed['rate_saving'])}**（相机位置配对 95% CI **{pct(packed['paired_low'])} 至 {pct(packed['paired_high'])}**）。"
        f"{packed['n_at_least_five_percent']}/600 张单图达到 5% 节省。"
        f"计入整包计费与填充后，实际报文字节节省 **{pct(packed['wire_saving'])}**"
        f"（95% CI {pct(packed['wire_paired_low'])} 至 {pct(packed['wire_paired_high'])}）。"
        '复用只在 y 节省覆盖实际 z 与描述符成本时采用。','',
        '| 验证集各结构最佳入围配方 | 增强 y B | 增强 z B | 元数据 B | 完整载荷 B |',
        '|---|---:|---:|---:|---:|'])
    for kind in MODES:
        r=min((s for s in scan if s['split']=='val' and s['recipe'].startswith(kind+':')),key=lambda s:s['payload_B'])
        suffix=r['recipe'].split(':')
        lines.append(f"| {shorthand[kind]}（+{suffix[1]}，halo {suffix[2]}） | {r['enh_y_B']:.2f} | {r['enh_z_B']:.2f} | "
                     f"{r['head_B']:.2f} | {r['payload_B']:.2f} |")
    lines.extend(['','## 统一报文预算下的系统测试','',
        '| 总包数 | 强 ProgDTD Recall | ROI Recall | H.265 Recall | WebP Recall | 紧凑独立 z Recall | 紧凑复用 Recall | 复用平均载荷 B |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for cap in CAPS:
        methods=('strong_prog','roi','hevc','webp','compact_legacy','compact_reuse')
        v=[tests[m,cap,'packet'] for m in methods]
        lines.append('| '+str(cap)+' | '+' | '.join(pct(o['recall']) for o in v)+f" | {v[-1]['mean_bytes']:.0f} |")
    lines.extend(['', f"24 包时复用方案平均使用 {tests['compact_reuse',24,'packet']['mean_bytes']:.0f}B，"
                  f"强 ProgDTD 使用 {tests['strong_prog',24,'packet']['mean_bytes']:.0f}B。"
                  '有限的候选路径在高预算下留下了较多余量，因此该比较反映当前码率分配器的实际表现。'])
    lines.extend(['','## 逐图实际载荷上限匹配','',
                  '每图使用强 ProgDTD 实际发送载荷作为上限，基线无服务时上限为 0B。'
                  '系统只对实际紧凑序列化后可装入的候选进行检测，不用测试真值挑候选。',
                  '预算匹配后仍存在码率离散，表中报告双方实际均值。另表列出实际字节落在强基线 95%–100% 的配对子集。','',
                  '| 包数 | 复用 Recall | 强 ProgDTD Recall | Recall 差及相机配对 95% CI | 复用/基线 B | PSNR 差 dB |',
                  '|---:|---:|---:|---|---:|---:|'])
    for c in CAPS:
        a,b=tests['compact_reuse',c,'matched'],tests['strong_prog',c,'matched']
        rel={r['metric']:r for r in ci if (r['method'],r['cap'],r['match'],r['reference'])==
             ('compact_reuse',c,'matched','strong_prog')}
        d=rel['recall']
        lines.append(f"| {c} | {pct(a['recall'])} | {pct(b['recall'])} | "
                     f"{pp(d['delta'])}（{pp(d['paired_low'])} 至 {pp(d['paired_high'])}） | "
                     f"{a['mean_bytes']:.0f} / {b['mean_bytes']:.0f} | {fmt(rel['psnr']['delta'])} |")
    a=tests['compact_reuse',8,'packet']
    lines.extend(['',
                  f"8 包同报文上限时，紧凑复用方案 Precision {pct(a['precision'])}、小目标 Recall {pct(a['small_recall'])}、"
                  f"服务率 {pct(a['service_rate'])}、PSNR {fmt(a['psnr'])} dB、SSIM {fmt(a['ssim'],4)}，"
                  f"ROI 内/外 PSNR {fmt(a['roi_psnr'])}/{fmt(a['outside_psnr'])} dB。"
                  f"候选生成加序列化平均 {fmt(a['encode_s'],3)}s，实际选中流的解码和合成平均 {fmt(a['decode_s'],3)}s。"
                  'ROI 取发送端原图得分 ≥0.1 的框并集。强 ProgDTD 和传统编码只复用缓存中的整体画质；已有 ROI 重建的缓存保留原有 ROI 内外统计。',
                  '', '## 训练决策',''])
    g=verdict['fixed']
    q={r['metric']:r for r in verdict['system']['matched']}
    lines.append(f"验证集固定重建节省 {pct(g['rate_saving'])}（95% CI {pct(g['paired_low'])} 至 {pct(g['paired_high'])}）。"
                 f"系统在 2/4/6/8 包逐图匹配合并后的 Recall 差 {pp(q['recall']['delta'])}（{pp(q['recall']['paired_low'])} 至 {pp(q['recall']['paired_high'])}），"
                 f"PSNR 差 {fmt(q['psnr']['delta'])} dB。")
    lines.append('训练门槛为固定重建节省至少 5%、相机配对区间下限大于 0，且实际匹配下合并 Recall 落后不超过 1 pp、PSNR 落后不超过 0.5 dB。')
    if verdict['train']:
        p=HERE/'training_results.md'
        lines.append(p.read_text() if p.exists() else '验证门槛通过，短程训练结果等待汇总。')
    else:
        lines.append('联合条件未通过，本轮未扩大训练。')
    lines.extend(['','## 评价口径与独立测试','',
                  '- 报文为 400B，其中 8B 应用包头、392B 有效载荷。载荷含所有帧/记录头及熵流，Wire B 另含应用头和尾部填充。'
                  'Bpp 使用全部图目标编码尺寸宽×高作分母。未服务发送 0B，人工框留在召回分母。',
                  '- 评价使用同一 256px 重建尺寸、MegaDetector V6 Compact 640 输入、动物置信度 0.2 与 IoU 0.5。'
                  'PSNR/SSIM 配对仅使用双方可解码图。缓存版本的时间与新系统搜索墙钟不直接对等。',
                  '- 历史测试仅做探索，WCS 发布标注可能漏标且检测训练数据可能重叠。最终结论需独立外部测试集。','',
                  'run.sh 可复跑和续跑。逐图旧开销、四组固定重建、扫描、所有系统指标及相机配对区间均有 CSV。examples/ 提供实有码流。'])
    (HERE/'LOCAL_HYPERPRIOR_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='gate':
        gate()
    elif sys.argv[1]=='verify':
        verify()
    else:
        report()
