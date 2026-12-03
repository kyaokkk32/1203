"""Cohort invariants, matched-byte comparisons, paired intervals and report."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shared import HERE, CFG, CAPS, SIDES, MODELS, BYTES, load, cohort, write_csv, atomic, average_precision

FOCUS=(2,4,6,8)
COUNT=('n_gt','tp','fp','fn','n_small','tp_small','n_original','original_retained','n_natural','natural_recovered')
RATIOS={'recall':('tp','n_gt'),'precision':('tp','positive'),'small_recall':('tp_small','n_small'),
        'natural_recovery':('natural_recovered','n_natural'),'original_retention':('original_retained','n_original'),
        'service_rate':('served','images'),'mean_bytes':('bytes','images'),'actual_bpp':('bits','pixels'),
        'psnr':('psnr','valid_psnr'),'ssim':('ssim','valid_ssim'),
        'packets':('packets','images'),'wire_bytes':('wire_bytes','images'),
        'encode_s':('encode_s','images'),'decode_s':('decode_s','images')}
LABELS={'progdtd':'ProgDTD','legacy_roi':'Archived ROI ProgDTD','jpeg':'JPEG','webp':'WebP','hevc':'H.265 All-Intra',
        'uniform':'Uniform channel','spatial_balanced':'Balanced spatial','spatial_roi':'ROI spatial',
        'spatial_joint':'Spatial-channel','spatial_joint_z':'Spatial-channel + optional z','oracle_gt':'GT Oracle'}


def overall(rows):
    assert rows
    sums={k:sum(r.get(k,0) for r in rows) for k in COUNT}
    frames=len(rows)
    served=sum(r['served'] for r in rows)
    real=sum(r['bytes'] for r in rows)
    total_pixels=sum(r['pixels'] for r in rows)
    mean=lambda k: float(np.mean([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows) else None
    ratio=lambda a,b:sums[a]/sums[b] if sums[b] else None
    pred=sums['tp']+sums['fp']
    return dict(images=frames,cameras=len({r['camera'] for r in rows}),served=served,unserved=frames-served,service_rate=served/frames,
                recall=ratio('tp','n_gt'),precision=sums['tp']/pred if pred else None,small_recall=ratio('tp_small','n_small'),
                natural_recovery=ratio('natural_recovered','n_natural'),original_retention=ratio('original_retained','n_original'),
                ap50=average_precision(rows),actual_bpp=8*real/total_pixels,total_pixels=total_pixels,total_bytes=real,
                wire_bpp=8*sum(r['wire_bytes'] for r in rows)/total_pixels,mean_bytes=real/frames,
                mean_packets=mean('packets'),mean_wire_bytes=mean('wire_bytes'),
                psnr=mean('psnr'),ssim=mean('ssim'),encode_s=mean('encode_s'),selected_encode_s=mean('selected_encode_s'),
                decode_s=mean('decode_s'),local_z_records=sum(r.get('local_z_records',0) for r in rows),
                mean_records=mean('records'),mean_y_depth=mean('mean_y_depth'),
                lossless_pixels=sum(r.get('lossless_pixels',0) for r in rows),reused=sum(r.get('reused',0) for r in rows),
                **sums)


def stage_rows(stage,split):
    result={}
    for key,img in load(stage,split).items():
        for row in img['states']:
            group=tuple(row.get(k,'') for k in ('method','side','model','variant','cap','match'))
            item={**row,'image':img['file'],'image_id':key,'camera':img['location'],'group':img['group'],'split':split}
            result.setdefault(group,[]).append(item)
    for group,rows in result.items():
        n=len(cohort(split))
        assert len(rows)==len({r['image_id'] for r in rows})==n,(stage,group,len(rows),n)
        if split=='test':
            assert sum(r['n_gt'] for r in rows)==933,(stage,group)
    return result


def match_boot(rows,references,meta,ratios=RATIOS,with_ap=False):
    assert [r['image_id'] for r in rows]==[r['image_id'] for r in references]
    locations=sorted({r['camera'] for r in rows})
    ind={r:i for i,r in enumerate(locations)}
    rng=np.random.default_rng(CFG['seed'])
    runs=rng.multinomial(len(locations),np.full(len(locations),1/len(locations)),size=CFG['bootstrap_replicates'])
    def value(row,k):
        if k=='positive':
            return row['tp']+row['fp']
        if k=='images':
            return 1.
        if k=='bits':
            return row['bytes']*8
        if k.startswith('valid_'):
            return int(row.get(k[6:]) is not None)
        return row.get(k) or 0.
    def matrix(source,partner,num,den,quality=False):
        out=np.zeros((len(locations),2))
        for row,other in zip(source,partner):
            if quality and (row.get(num) is None or other.get(num) is None):
                continue
            out[ind[row['camera']]]+=(value(row,num),value(row,den))
        return out
    def divide(a):
        return np.divide(a[...,0],a[...,1],out=np.full(a.shape[:-1],np.nan),where=a[...,1]>0)
    def stats(vals):
        vals=vals[np.isfinite(vals)]
        return np.quantile(vals,[.025,.975]).tolist()+[len(vals)] if len(vals) else [None,None,0]
    def norm(a):
        return float(a) if np.isfinite(a) else None
    results=[]
    for k,(num,den) in ratios.items():
        a=matrix(rows,references,num,den,k in ('psnr','ssim'))
        b=matrix(references,rows,num,den,k in ('psnr','ssim'))
        estimate=divide(a.sum(0))
        ref=divide(b.sum(0))
        x,y=divide(runs@a),divide(runs@b)
        lo,hi,n=stats(x)
        dlo,dhi,dn=stats(x-y)
        results.append({**meta,'metric':k,'estimate':norm(estimate),'reference_estimate':norm(ref),'delta':norm(estimate-ref),
                        'ci_low':lo,'ci_high':hi,'paired_low':dlo,'paired_high':dhi,'cameras':len(locations),
                        'samples':n,'paired_samples':dn})
    if with_ap:
        def ap_samples(source):
            ground=np.zeros(len(locations),dtype=np.int32)
            detections=[]
            for row in source:
                j=ind[row['camera']]
                ground[j]+=row['n_gt']
                detections.extend((score,hit,j) for score,hit in row['outcomes'])
            detections.sort(reverse=True)
            if detections:
                hits=np.array([hit for _,hit,_ in detections],dtype=np.int32)
                cameras=np.array([j for _,_,j in detections],dtype=np.int32)
            else:
                hits,cameras=np.array([],dtype=np.int32),np.array([],dtype=np.int32)
            counts=runs@ground
            output=np.full(len(runs),np.nan)
            for a in range(0,len(runs),128):
                b=min(a+128,len(runs))
                weights=runs[a:b,cameras].astype(np.int32)
                true_increments=weights*hits
                tp=true_increments.cumsum(axis=1,dtype=np.int32)
                detected=weights.cumsum(axis=1,dtype=np.int32)
                precision=np.divide(tp,detected,out=np.zeros(tp.shape),where=detected>0)
                upper=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
                area=np.sum(upper*true_increments,axis=1)
                output[a:b]=np.divide(area,counts[a:b],out=np.full(b-a,np.nan),where=counts[a:b]>0)
            return output
        a,b=ap_samples(rows),ap_samples(references)
        lo,hi,n=stats(a)
        dl,dh,dn=stats(a-b)
        estimate,ref=average_precision(rows),average_precision(references)
        results.append({**meta,'metric':'ap50','estimate':estimate,'reference_estimate':ref,
                        'delta':estimate-ref if estimate is not None and ref is not None else None,
                        'ci_low':lo,'ci_high':hi,'paired_low':dl,'paired_high':dh,
                        'cameras':len(locations),'samples':n,'paired_samples':dn})
    return results


def train_gate():
    spaces=stage_rows('space','val')
    progs=stage_rows('prog','val')
    model=json.loads(Path('freeze_prog.json').read_text())['prog']
    def pool(stage,method,match,existing=False):
        eligible=[(k,v) for k,v in stage.items() if k[0]==method and k[4] in FOCUS and k[5]==match and k[1]==256
                  and (not existing or k[2]==model[f'{k[1]}:{k[4]}'])]
        return [r for k,v in sorted(eligible,key=lambda q:q[0][4]) for r in v]
    anchor=pool(spaces,'uniform','matched')
    baseline=pool(progs,'progdtd','packets',True)
    outputs=[]
    for m in ('spatial_joint','spatial_joint_z'):
        rows=pool(spaces,m,'matched')
        assert len(rows)==len(anchor)==len(baseline)==800
        ci=match_boot(rows,anchor,{'method':m,'reference':'uniform','scope':'val pooled 2/4/6/8'},
                      {k:RATIOS[k] for k in ('recall','psnr','mean_bytes')})
        s={r['metric']:r for r in ci}
        recall=s['recall']
        psnr=s['psnr']
        base_stats=overall(baseline)
        joint_stats=overall(rows)
        # The closest uniform comparison uses the same per-image byte ceiling. A second
        # screen avoids training for gains over a coarse uniform group schedule alone.
        clear=((recall['delta'] is not None and recall['delta']>=CFG['training_gate_min_recall_gain']
                and recall['paired_low'] is not None and recall['paired_low']>0)
               or (psnr['delta'] is not None and psnr['delta']>=CFG['training_gate_min_quality_gain_db']
                   and psnr['paired_low'] is not None and psnr['paired_low']>0
                   and recall['paired_low'] is not None and recall['paired_low']>=-.01))
        screen=(joint_stats['mean_bytes']<=base_stats['mean_bytes']*1.05
                and joint_stats['recall']>=base_stats['recall']-.01)
        outputs.append(dict(method=m,pass_gate=bool(clear and screen),clear_vs_uniform=bool(clear),
                            competitive_vs_validated_full_prefix=bool(screen),joint_recall=joint_stats['recall'],
                            full_prefix_recall=base_stats['recall'],joint_mean_bytes=joint_stats['mean_bytes'],
                            full_prefix_mean_bytes=base_stats['mean_bytes'],intervals=ci))
    verdict={'train':any(r['pass_gate'] for r in outputs),'results':outputs}
    atomic('training_gate.json',verdict)
    return verdict


def packet_result_set(samples,split,freeze):
    output={}
    rowsets={}
    for stage,data in samples.items():
        for key,rows in data.items():
            method,side,model,variant,cap,track=key
            label=dict(split=split,stage=stage,method=method,side=side,model=model,variant=variant,cap=cap,match=track)
            output[stage,key]={**label,**overall(rows),
                               'quality_reference':rows[0].get('quality_ref','uncoded image at the coding size')}
            if not track=='packets':
                continue
            if stage=='prog' and (side!=freeze['prog_sides'][str(cap)] or model!=freeze['prog'][f'{side}:{cap}']):
                continue
            if stage=='conventional':
                pick=freeze['classical'][f'{method}:{cap}']
                if (side,variant)!=(pick['side'],pick['variant']):
                    continue
            assert (method,cap) not in rowsets
            rowsets[method,cap]=rows,output[stage,key]
    return output,rowsets


def same_bytes(samples,freeze):
    table=[]
    pairs=[]
    prog=samples['prog']
    for stage in ('legacy','conventional','space'):
        for key,rows in samples[stage].items():
            method,side,model,variant,cap,track=key
            if track!='matched':
                continue
            if stage=='space' and method=='uniform':
                continue
            grade=freeze['prog'][f'{side}:{cap}']
            refs=(samples['space']['uniform',side,model,'',cap,'matched'] if stage=='space'
                  else prog['progdtd',side,grade,'',cap,'packets'])
            assert [r['budget_B'] for r in rows]==[r['bytes'] for r in refs]
            assert [r['image_id'] for r in rows]==[r['image_id'] for r in refs]
            same=[(a,b) for a,b in zip(rows,refs) if b['bytes'] and a['bytes']/b['bytes']>=.95 and a['served']]
            ref='uniform' if stage=='space' else 'progdtd'
            meta=dict(method=method,side=side,model=model,variant=variant,cap=cap,reference=ref)
            result=overall(rows)
            reference=overall(refs)
            result.update(reference_mean_bytes=reference['mean_bytes'],reference_recall=reference['recall'],
                          delta_recall=result['recall']-reference['recall'],
                          paired_within_5_percent=len(same),mean_achieved_ratio=result['total_bytes']/reference['total_bytes']
                          if reference['total_bytes'] else None)
            if same:
                r,z=zip(*same)
                result['near_exact_recall']=overall(r)['recall']
                result['near_exact_reference_recall']=overall(z)['recall']
                if stage!='legacy':
                    result['near_exact_psnr']=overall(r)['psnr']
                    result['near_exact_reference_psnr']=overall(z)['psnr']
            table.append({**meta,**result})
            ratios={k:v for k,v in RATIOS.items() if stage!='legacy' or k not in ('psnr','ssim')}
            pairs.extend(match_boot(rows,refs,{**meta,'comparison':'matched'},ratios,with_ap=True))
            if len(same)>=10:
                a,b=zip(*same)
                pairs.extend(match_boot(a,b,{**meta,'comparison':'within_5_percent',
                                              'paired_images':len(same)},ratios))
    return table,pairs


def test_boot(samples,winners,freeze):
    pairs=[]
    for (method,cap),(rows,score) in winners.items():
        side=score['side']
        if method in ('spatial_balanced','spatial_roi','spatial_joint','spatial_joint_z','oracle_gt','uniform'):
            reference='uniform'
            refs=samples['space']['uniform',side,score['model'],'',cap,'packets']
        else:
            reference='progdtd'
            model=freeze['prog'][f'{side}:{cap}']
            refs=samples['prog']['progdtd',side,model,'',cap,'packets']
        meta=dict(method=method,side=side,model=score['model'],variant=score['variant'],cap=cap,
                  reference=reference,comparison='packets')
        ratios={k:v for k,v in RATIOS.items() if method!='legacy_roi' or k not in ('psnr','ssim')}
        pairs.extend(match_boot(rows,refs,meta,ratios,with_ap=True))
    return pairs


def figures(winners):
    for axis,measure,name in [('actual_bpp','psnr','rate_psnr'),('actual_bpp','recall','rate_recall'),('cap','recall','packets_recall')]:
        fig,ax=plt.subplots(figsize=(8.5,5.0))
        for method,label in LABELS.items():
            points=[winners[method,cap][1] for cap in CAPS if (method,cap) in winners]
            points=[r for r in points if r[measure] is not None]
            if not points or method in ('oracle_gt','legacy_roi') and measure=='psnr':
                continue
            ax.plot([r[axis] for r in points],[r[measure] for r in points],'o-',markersize=3,label=label)
        ax.set(xlabel='Actual payload bits per coding pixel' if axis=='actual_bpp' else '400-byte packet budget',
               ylabel='Animal recall' if measure=='recall' else 'Mean served PSNR (dB)')
        if axis=='cap':
            ax.set_xticks(CAPS)
        ax.legend(fontsize=7,ncol=2)
        fig.tight_layout()
        fig.savefig(HERE/'figures'/f'{name}.png',dpi=160)
        plt.close(fig)


def pct(x):
    return '—' if x is None else f'{x*100:.2f}%'


def pp(x):
    return '—' if x is None else f'{100*x:+.2f} pp'


def report():
    freeze=json.loads(Path('frozen.json').read_text())
    gate=json.loads(Path('training_gate.json').read_text()) if Path('training_gate.json').exists() else train_gate()
    all_scores=[]
    selected_scores=[]
    rows_by_split={}
    per_image=[]
    for split in ('val','test'):
        samples={stage:stage_rows(stage,split) for stage in ('prog','legacy','space','conventional')}
        stats,winners=packet_result_set(samples,split,freeze)
        all_scores.extend(stats.values())
        selected_scores.extend(score for _,score in winners.values())
        rows_by_split[split]=samples,winners
        for stage,groups in samples.items():
            for rows in groups.values():
                per_image.extend({'stage':stage,**r} for r in rows)
    samples,winners=rows_by_split['test']
    matched,ci=same_bytes(samples,freeze)
    ci.extend(test_boot(samples,winners,freeze))
    previews=defaultdict(list)
    for path in sorted((HERE/'cache/model_scout/val').glob('*.json')):
        item=json.loads(path.read_text())
        for row in item['states']:
            previews[row['model'],row['side'],row['cap']].append({**row,'camera':item['location']})
    assert len(previews)==len(MODELS)*len(SIDES)*len(CAPS)
    assert all(len(v)==25 for v in previews.values())
    write_csv('scout_checkpoint_scores.csv',[dict(model=m,weight=MODELS[m].name,side=s,cap=c,**overall(v))
                                             for (m,s,c),v in previews.items()])
    write_csv('baseline_and_spatial_curves.csv',all_scores)
    write_csv('validation_locked_packet_comparison.csv',selected_scores)
    write_csv('matched_actual_bytes.csv',matched)
    write_csv('bootstrap_ci.csv',ci)
    write_csv('per_image_tp_fp_fn.csv',per_image)
    gt=[{'split':s,'image_id':r['image_id'],'file_name':r['file_name'],'camera':r['location'],'gt_boxes':len(r['boxes'])}
        for s in ('val','test') for r in cohort(s)]
    write_csv('per_image_gt.csv',gt)
    counts={s:Counter(min(r['gt_boxes'],5) for r in gt if r['split']==s) for s in ('val','test')}
    write_csv('gt_count_distribution.csv',[dict(split=s,gt_count=str(k) if k<5 else '5+',images=a[k])
                                           for s,a in counts.items() for k in range(6)])
    smoke=[]
    for key,item in load('smoke','smoke').items():
        smoke.extend([{'image':item['file'],'camera':item['location'],**r} for r in item['states']])
    write_csv('smoke_diagnostics.csv',smoke)
    figures(winners)
    make_report(winners,matched,ci,freeze,gate,counts,smoke)


def make_report(winners,matched,ci,freeze,gate,counts,smoke):
    def score(m,c):
        return winners[m,c][1]
    def fmt(x,n=2):
        return '—' if x is None else f'{x:.{n}f}'
    def interval(method,side,cap,metric,comparison):
        row=next(r for r in ci if (r['method'],r['side'],r['cap'],r['metric'],r['comparison'])
                 ==(method,side,cap,metric,comparison))
        if metric in ('recall','natural_recovery','original_retention'):
            return f"{pp(row['delta'])}（{pp(row['paired_low'])} 至 {pp(row['paired_high'])}）"
        return f"{fmt(row['delta'])}（{fmt(row['paired_low'])} 至 {fmt(row['paired_high'])}）"
    methods=('progdtd','legacy_roi','jpeg','webp','hevc')
    spaces=('uniform','spatial_balanced','spatial_roi','spatial_joint','spatial_joint_z','oracle_gt')
    pkt='| 报文 | '+' | '.join(LABELS[m]+' 的 Recall / 实际 B' for m in methods)+' |'
    delim='|'+'---|'*(len(methods)+1)
    old=Counter()
    example_sets=defaultdict(list)
    for r in smoke:
        if r['method'] in ('mask_only','fixed_z','local_z'):
            example_sets[r['grid'],r['group'],r['method']].append(r)
    lines=['# ProgDTD 潜变量空间—通道编码实验','',
           '先完成 20 张流程检查；25 张与流程检查不重叠的验证图用于筛选，再用完整 200 张验证集选配置。'
           '最终评估使用冻结后的 600 张历史测试图、155 个相机位置、933 个发布版人工动物框。'
           '933 是框总数，连续帧或重复个体可能贡献多个框。','',
           '## 正确性与 Kodak','',
           '六个官方权重的 SHA-256 与现有清单一致。每个权重对 24 张 Kodak 图运行官方全前缀前向与独立熵解码。'
           '全前缀的解码 y 与官方量化 y 逐符号相等，PSNR 与已有复现 CSV 的容许差为 0.03 dB。'
           '按官方预处理将 Kodak 图重采样到 512×512，切成四块 256×256，记录四块估计 bpp、实际熵编码 bpp 和 MS-SSIM。'
           '发布脚本返回最后一个块的理论 bpp，本轮把该值和全图四块平均分别列出。',
           'WCS 用 RGB PIL 图进入 MD V6 Compact，验证加载器内部 RGB→BGR、推理前 BGR→RGB 和 0–1 归一化。'
           'ProgDTD 使用 RGB 0–1 输入、右侧和下侧复制 padding 至 64 的倍数、RGB 裁回编码尺寸。'
           '全局 z 的截断尾部使用熵瓶颈中位数量化，y 尾部置零。'
           '缓存 CDF 查表和 CPU 二分得到的索引、y 字节及 z 字节与原 CompressAI 接口对六个权重逐项核对。',
           '缓存仅取上一轮已审计的 RGB/PIL 检测结果。对模型 0 的相同前缀复用实际 y/z 字符串长度与检测记录，'
           '本轮记录头替换后按字段重新计费。历史 ROI 使用旧记录原始成本，只从预算内已存动作选取；新增的 1、2、6 包取能装入的历史动作。'
           'ROI 图像指标来自其 640px 拼合画布，其他方法来自同编码尺寸的未压缩图。','',
           '## 极低码率基线','',
           '下表是每档预算独立由验证集选择的配置。每格为全动物微平均 Recall 与平均实际有效载荷。'
           '同档实用比较允许各自用验证集选择分辨率。CSV 另给出同分辨率、贴合每图实际字节和相同总报文预算的对照。',
           '',pkt,delim]
    for c in CAPS:
        lines.append('| '+str(c)+' | '+' | '.join(f"{pct(score(m,c)['recall'])} / {fmt(score(m,c)['mean_bytes'],0)}"
                                                for m in methods)+' |')
    lines.extend(['', '模型槽位按权重文件名排序。'])
    lines.extend(f"- 模型 {i} · {p.name}" for i,p in enumerate(MODELS))
    for c in FOCUS:
        r=score('progdtd',c)
        w=score('webp',c)
        h=score('hevc',c)
        lines.append(f"- {c} 包时，ProgDTD 选择 {r['side']}px 和模型 {r['model']}，"
                     f"服务率 {pct(r['service_rate'])}。WebP 为 {w['side']}px，H.265 为 {h['side']}px（{h['variant']}）。")
    lines.extend(['', '各档配置独立锁定，可能选中不同权重，测试 Recall 和服务率允许随预算不单调。'
                  '以 256px 同档、同分辨率的配对口径，传统方法相对 ProgDTD 的 Recall 差及 95% 区间如下。',
                  '', '| 报文 | H.265 − ProgDTD | WebP − ProgDTD |','|---:|---:|---:|'])
    for cap in FOCUS:
        lines.append(f"| {cap} | {interval('hevc',256,cap,'recall','packets')} | "
                     f"{interval('webp',256,cap,'recall','packets')} |")
    lines.extend(['', 'H.265 使用 FFmpeg/libx265 的 keyint=1，关闭无关的用户数据 SEI。'
                  '验证搜索 QP 与 CRF 两个梯度，保留各图 Annex-B 流的 VPS/SPS/PPS 和独立帧。'
                  '应用头计入编码尺寸，YUV 4:2:0 需要的偶数边扩展在解码时裁回。JPEG 和 WebP 使用实际 Pillow 字节。',
                  '', '## 真实潜变量空间增强','',
                  f"正式配置为 {freeze['spatial']['side']}px、{freeze['spatial']['grid']}×{freeze['spatial']['grid']} latent 网格，"
                  f"基础前缀 y/z={freeze['spatial']['base']}，首组 {freeze['spatial']['step']} 通道。"
                  '整幅图只做一次 analysis，所有空间操作发生在整图 y/z 上。'
                  '记录保留基础层依赖、y 空间坐标和通道段，并可承载局部 z。独立 rANS 记录只覆盖新增通道，'
                  '接收端检查每块深度连续且符号与发送端目标一致。D 在收益足以覆盖新增 z 时才采用它。'
                  '每块局部 z 只改变当前新 y 的概率索引，先前已解码的 y 保持原值。','',
                  '| 分块 | 通道组 | 块内 MSE（基础→掩码） | 块外变化 MAE | 边界 MSE（基础→掩码） | 固定 z / 局部 z 平均 B |',
                  '|---:|---:|---:|---:|---:|---:|'])
    for grid in CFG['spatial_grids']:
        for step in CFG['group_sizes']:
            r=example_sets[grid,step,'mask_only']
            mean=lambda key:float(np.mean([x[key] for x in r if x[key] is not None]))
            cb=lambda mode:float(np.mean([x['bytes'] for x in example_sets[grid,step,mode]]))
            lines.append(f"| {grid}×{grid} | {step} | {mean('inside_mse_base'):.1f} → {mean('inside_mse'):.1f} | "
                         f"{mean('outside_change_mae'):.2f} | {mean('border_mse_base'):.1f} → {mean('border_mse'):.1f} | "
                         f"{cb('fixed_z'):.0f} / {cb('local_z'):.0f} |")
    lines.extend(['', '掩码列只做诊断，未计入正式码率结论。块外图像变化来自合成网络的感受野。'
                  '边界值为潜变量块像素投影边界窄带 MSE；数值用于衡量该区域重建误差。',
                  '', '| 总报文 | 统一前缀 | 均匀空间 | ROI 空间 | 空间—通道 | 空间—通道+局部 z | GT 贪心 |',
                  '|---:|---:|---:|---:|---:|---:|---:|'])
    for c in CAPS:
        lines.append('| '+str(c)+' | '+' | '.join(pct(score(m,c)['recall']) for m in spaces)+' |')
    lines.extend(['','下表比较每张图以统一通道策略所用实际有效载荷为上限。括号为相机位置配对 95% 区间。'
                  '有离散码率间隙，CSV 同时给出实用字节利用率，以及落在统一码率 95%–100% 的配对样本数。','',
                  '| 总报文 | 策略 | Recall 差 | PSNR 差 dB | 平均实际 B / 参照 B | 近等字节对数 |',
                  '|---:|---|---:|---:|---:|---:|'])
    for m in ('spatial_joint','spatial_joint_z'):
        for c in FOCUS:
            r=next(x for x in matched if x['method']==m and x['cap']==c)
            lines.append(f"| {c} | {LABELS[m]} | {interval(m,256,c,'recall','matched')} | "
                         f"{interval(m,256,c,'psnr','matched')} | {r['mean_bytes']:.0f} / {r['reference_mean_bytes']:.0f} | "
                         f"{r['paired_within_5_percent']} |")
    lines.extend(['', '## 继续训练判定',''])
    for g in gate['results']:
        rec=next(r for r in g['intervals'] if r['metric']=='recall')
        q=next(r for r in g['intervals'] if r['metric']=='psnr')
        lines.append(f"- {LABELS[g['method']]} 在验证集 2/4/6/8 包合并的相同字节上限下，"
                     f"Recall 差 {pp(rec['delta'])}（{pp(rec['paired_low'])} 至 {pp(rec['paired_high'])}），"
                     f"PSNR 差 {fmt(q['delta'])} dB（{fmt(q['paired_low'])} 至 {fmt(q['paired_high'])}）。"
                     f"同尺寸验证选定全图 ProgDTD 的合并 Recall 为 {pct(g['full_prefix_recall'])}，"
                     f"联合策略为 {pct(g['joint_recall'])}。")
    lines.append('验证门槛使用至少 2 pp 的 Recall 提升且区间下限为正，或至少 0.5 dB 的 PSNR 提升且区间下限为正、'
                 'Recall 降幅区间下限不低于 −1 pp。另与同尺寸验证选定全图前缀比较整体 Recall 和字节。')
    if gate['train']:
        status=Path('training_results.md')
        if status.exists():
            lines.append(status.read_text())
        else:
            lines.append('验证结果达到设定门槛，短程微调结果仍待汇总。')
    else:
        lines.append('联合编码在验证集未达到门槛，本轮停止在编码实验，未启动 A/B/C 微调。')
    lines.extend(['','## GT 数量、统一口径与论文适用范围','',
                  '| 数据 | 0 框 | 1 框 | 2 框 | 3 框 | 4 框 | ≥5 框 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for s in ('val','test'):
        lines.append('| '+s+' | '+' | '.join(str(counts[s][i]) for i in range(6))+' |')
    lines.extend(['',
                  '- 每种配置均核对唯一图像数、GT 总数、TP+FN及自然漏检恢复计数。接收端统一 MD V6 Compact 640，动物置信度 0.2，IoU 0.5；'
                  'AP50 从分数 ≥0.05 的输出计算。自然漏检和原图已检沿用历史原图参考，所有图保留在召回分母。',
                  '- 每包 400B 含 8B 应用报文头，有效载荷 392B。应用帧头、复用模型槽、空间坐标、通道范围、依赖和 z 全计入。'
                  '实际 bpp 按 8×应用有效载荷总 B 除以所有目标编码尺寸的宽×高之和，另报含包头及填充 bpp。'
                  'PSNR/SSIM 为成功解码样本平均，配对质量区间仅用双方均服务且质量有定义的图。',
                  '- 传统编码总编码时间是所有尝试的单次耗时之和，另列所选编码的耗时。可并行运行的搜索总工作量与实际墙钟不同。'
                  '报文上限不足的样本发送 0B。Oracle 只使用真实标注给候选排序，作为诊断动作。',
                  '- 历史 WCS 测试集已被重复用于研究，发布版可能漏标且 MegaDetector 训练数据可能重叠。论文仍需独立测试集。',
                  '', '复现入口为 ./run.sh，验证锁定文件为 frozen.json，实际码流和潜变量可视化见 examples/，阶段日志见 logs/。'])
    Path('SPATIAL_CHANNEL_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='gate':
        print(json.dumps(train_gate(),ensure_ascii=False))
    else:
        report()
