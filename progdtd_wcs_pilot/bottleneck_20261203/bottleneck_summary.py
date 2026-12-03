"""Select on validation, generate paired camera intervals and write the Chinese report."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_detection import average_precision

C = json.loads(Path('config.json').read_text())
CAPS = C['budgets_packets']
SIDES = C['sides']
RATIO = {'recall':('tp','n_gt'), 'small_recall':('tp_small','n_small'),
         'natural_recovery':('natural_recovered','n_natural'),
         'original_retention':('original_retained','n_original'),
         'compression_recovery':('compression_recovered','n_compression'),
         'new_natural_recovery':('newly_natural_recovered','n_base_natural_missed')}
SUM = ('tp','fp','fn','n_gt','tp_small','n_small','n_natural','natural_recovered','n_original',
       'original_retained','n_compression','compression_recovered','n_base_natural_missed','newly_natural_recovered')


def load(stage, split):
    paths = sorted((Path('cache')/stage/split).glob('*.json'))
    expected = C['validation_images'] if split=='val' else C['test_images']
    assert len(paths)==expected, (stage, split, len(paths), expected)
    return [json.loads(p.read_text()) for p in paths]


def write_csv(path, rows, fields=()):
    keys = list(dict.fromkeys([*fields,*(k for row in rows for k in row)]))
    temp = Path(path).with_suffix('.tmp')
    with temp.open('w',newline='') as out:
        w = csv.DictWriter(out,keys)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def aggregate(rows):
    n = len(rows)
    assert n
    totals = {k:sum(r.get(k,0) for r in rows) for k in SUM}
    div = lambda a,b: a/b if b else None
    metrics = {label:div(totals[a],totals[b]) for label,(a,b) in RATIO.items()}
    fields = ('psnr','ssim','native_psnr','native_ssim','encode_s','decode_s','bytes','packets','wire_bytes',
              'base_bytes','region_records','y_bytes','z_bytes','metadata_bytes')
    means = {}
    for k in fields:
        known = [r[k] for r in rows if r.get(k) is not None]
        if known:
            means['mean_'+k] = sum(known)/(n if k in ('bytes','packets','wire_bytes','encode_s','decode_s') else len(known))
    for k in ('bytes','packets','wire_bytes'):
        means['total_'+k] = sum(r.get(k,0) for r in rows)
    served = sum(r['served'] for r in rows)
    ap_at_operating_point = average_precision([{'n_gt':r['n_gt'], 'outcomes':[p for p in r['outcomes']
                                                if p[0]>=C['confidence']]} for r in rows])
    return dict(images=n, cameras=len({r['location'] for r in rows}), served=served, unserved=n-served,
                base_unserved=sum(not r.get('base_fits',r['served']) for r in rows),
                lossless_pixels=sum(r.get('lossless_pixels',0) for r in rows),
                precision=div(totals['tp'],totals['tp']+totals['fp']),
                ap50_min_conf_005=average_precision(rows),ap50_min_conf_020=ap_at_operating_point,
                **totals,**metrics,**means)


def index_base(images):
    data = defaultdict(list)
    for img in images:
        for r in img['states']:
            key = (r['method'],r['side'],tuple(r.get('fractions',())))
            data[key].append({**r,'location':img['location'],'image':img['file'],'group':img['group']})
    return data


def index_region(images):
    data = defaultdict(list)
    for img in images:
        for r in img['states']:
            key = (r['method'],r['side'],tuple(r['fractions']),r['cap'])
            data[key].append({**r,'location':img['location'],'image':img['file'],'group':img['group']})
    return data


def gate(rows, cap):
    out = []
    for row in rows:
        if row['packets']<=cap:
            out.append(row)
        else:
            out.append({**row, 'target_bytes':row['bytes'], 'served':0, 'bytes':0,'packets':0,'wire_bytes':0,
                        'tp':0,'fp':0,'fn':row['n_gt'],'tp_small':0,'natural_recovered':0,'original_retained':0,
                        'psnr':None,'ssim':None,'native_psnr':None,'native_ssim':None,'lossless_pixels':0,
                        'decode_s':None,'outcomes':[]})
    return out


def select_base():
    configs = index_base(load('base','val'))
    points = {}
    for (method,side,f), rows in configs.items():
        if method!='progdtd':
            continue
        for cap in CAPS:
            stats = aggregate(gate(rows,cap))
            points[side,f,cap] = dict(side=side,fractions=list(f),cap=cap,**stats)
    winners = []
    scoring = lambda a:(a['recall'],a['precision'] or 0,-a['mean_bytes'])
    for cap in CAPS:
        for side in SIDES:
            winners.append(max((p for p in points.values() if (p['side'],p['cap'])==(side,cap)),key=scoring))
    global_winners = [max((p for p in winners if p['cap']==cap),key=scoring) for cap in CAPS]
    valid = {cap:[p for p in points.values() if p['cap']==cap and
                  p['served']/p['images']>=C['base_gate_min_served'] and p['recall']>=C['base_gate_min_recall']]
             for cap in CAPS[1:-1]}
    usable = next((valid[cap] for cap in valid if valid[cap]),[])
    chosen = max(usable,key=scoring,default=None)
    selection = [{'side':chosen['side'],'fractions':chosen['fractions'],'selected_base_at_cap':chosen['cap'],
                  'validation_base_recall':chosen['recall'],'validation_base_served':chosen['served']}] if chosen else []
    fields = ('side','fractions','cap','recall','precision','served','mean_bytes')
    minimal = lambda rows:[{k:r[k] for k in fields} for r in rows]
    Path('frozen_base.json').write_text(json.dumps(dict(by_side_budget=minimal(winners), by_budget=minimal(global_winners),
                                                   region=selection),indent=2))
    return selection


def select_region(selection):
    result = []
    if selection:
        regions = index_region(load('region','val'))
        for spec in selection:
            values = []
            for share in C['mixed_roi_shares']:
                summaries = [aggregate(rows) for (method,side,fracs,cap),rows in regions.items()
                             if method==f'mixed_{share:g}' and side==spec['side'] and list(fracs)==spec['fractions']
                             and cap>=spec['selected_base_at_cap']]
                values.append((np.mean([s['recall'] for s in summaries]),
                               np.mean([s['natural_recovery'] for s in summaries]),share))
            best = max(values,key=lambda v:(v[0],v[1],-abs(v[2]-.5)))
            result.append({**spec,'mixed_roi_share':best[2],'validation_mix_grid':values})
    Path('frozen_selection.json').write_text(json.dumps(result,indent=2))
    return result


def boot(rows, reference_rows, seed, **label):
    assert [r['image'] for r in rows]==[r['image'] for r in reference_rows]
    locations = sorted({r['location'] for r in rows})
    idx = {s:i for i,s in enumerate(locations)}
    counts = np.random.default_rng(seed).multinomial(len(locations),np.full(len(locations),1/len(locations)),
                                                       size=C['bootstrap_replicates'])
    ratios = {**RATIO,'precision':('tp','tp_fp')}
    for name in ('psnr','ssim','bytes','packets','encode_s','decode_s'):
        ratios[name] = (name,name+'_count')
    def vec(source, a,b,name):
        vals = np.zeros((len(locations),2))
        for r in source:
            num = r.get(a)
            if name=='precision':
                den = r['tp']+r['fp']
            elif b.endswith('_count'):
                den = int(num is not None or name in ('bytes','packets','encode_s','decode_s'))
            else:
                den = r[b]
            vals[idx[r['location']]] += (0 if num is None else num, den)
        return vals
    def division(a):
        return np.divide(a[...,0],a[...,1],out=np.full(a.shape[:-1],np.nan),where=a[...,1]>0)
    output = []
    for name,(a,b) in ratios.items():
        va,vb = vec(rows,a,b,name),vec(reference_rows,a,b,name)
        x,y = division(counts@va),division(counts@vb)
        delta = (x-y)[np.isfinite(x-y)]
        marginal = x[np.isfinite(x)]
        lo,hi = np.quantile(marginal,[.025,.975]) if len(marginal) else [None,None]
        dl,dh = np.quantile(delta,[.025,.975]) if len(delta) else [None,None]
        point,ref = division(va.sum(axis=0)),division(vb.sum(axis=0))
        output.append(dict(**label,metric=name,cameras=len(locations),replicates=len(marginal),
                           paired_replicates=len(delta),estimate=float(point) if np.isfinite(point) else None,
                           ci_low=lo,ci_high=hi,delta=float(point-ref) if np.isfinite(point-ref) else None,
                           paired_ci_low=dl,paired_ci_high=dh))
    return output


def resolution(index, split):
    raw = []
    for (method,side,f), rows in index.items():
        if method=='progdtd' and f!=(1,1):
            continue
        for subgroup in ('all','multi','small','night','ordinary','empty'):
            chosen = [r for r in rows if subgroup=='all' or r['group']==subgroup]
            if chosen:
                raw.append(dict(split=split,method=method,side=side,stratum=subgroup,**aggregate(chosen)))
    return raw


def rates(index, split, freeze):
    rows = []
    wanted = {(a['side'],tuple(a['fractions']),a['cap']) for a in freeze['by_side_budget']}
    for (method,side,f), img in index.items():
        if method!='progdtd':
            continue
        for cap in [0,*CAPS]:
            selected = (side,f,cap) in wanted
            if split=='test' and cap and not selected:
                continue
            rows.append(dict(split=split,side=side,y=img[0]['y'],z=img[0]['z'],y_fraction=f[0],z_fraction=f[1],
                             cap=cap,selected_on_val=int(selected),**aggregate(gate(img,cap) if cap else img)))
    return rows


def make_figures(ress, rds, regs):
    out = Path('figures')
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2,3.8))
    for method,label in [('resize','Resize only'),('progdtd','ProgDTD full prefix')]:
        rs = sorted([r for r in ress if (r['split'],r['stratum'],r['method'])==('test','all',method)],key=lambda r:r['side'])
        ax.plot([r['side'] for r in rs],[r['recall'] for r in rs],'.-',label=label)
    original = next(r for r in ress if (r['split'],r['stratum'],r['method'])==('test','all','original_receiver'))
    ax.axhline(original['recall'],color='gray',linestyle='--',label='Native image, same receiver')
    ax.set(xlabel='Longest side (pixels)',ylabel='Animal recall',xticks=SIDES)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'resolution_recall.png',dpi=165)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2,3.8))
    for side in SIDES:
        pts = sorted([r for r in rds if r['split']=='test' and r['side']==side and r['cap']>0],key=lambda r:r['cap'])
        ax.plot([r['cap'] for r in pts],[r['recall'] for r in pts],'.-',label=f'{side}px')
    ax.set(xlabel='Total packet budget',ylabel='Animal recall',xticks=CAPS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'packet_recall.png',dpi=165)
    plt.close(fig)
    if regs:
        fig, (ax, bx) = plt.subplots(1,2,figsize=(11.5,4))
        groups = defaultdict(list)
        for r in regs:
            if r['split']=='test':
                groups[r['method']].append(r)
        for method, pts in groups.items():
            pts.sort(key=lambda r:r['cap'])
            for axis,metric in [(ax,'recall'),(bx,'natural_recovery')]:
                axis.plot([r['cap'] for r in pts],[r[metric] for r in pts],'.-',label=method)
        ax.set(ylabel='Animal recall')
        bx.set(ylabel='Original-miss recovery')
        for axis in (ax,bx):
            axis.set(xlabel='Total packet budget',xticks=CAPS)
        bx.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out/'region_recovery.png',dpi=165)
        plt.close(fig)


def finalize(selection):
    freeze = json.loads(Path('frozen_base.json').read_text())
    ress,rds,regs,fixed,ci = [],[],[],[],[]
    for split in ('val','test'):
        base = index_base(load('base',split))
        ress.extend(resolution(base,split))
        rds.extend(rates(base,split,freeze))
        reg = index_region(load('region',split)) if selection else {}
        ref = base['original',0,()]
        if split=='test':
            for (method,side,f), rows in base.items():
                tags = dict(split=split,experiment='resolution',side=side,fractions=list(f),method=method,cap=0)
                if method=='resize':
                    ci.extend(boot(rows,base['original_receiver',0,()],C['seed'],reference='original_receiver',**tags))
                elif method=='original_receiver':
                    ci.extend(boot(rows,ref,C['seed'],reference='original',**tags))
                elif method=='progdtd' and f==(1,1):
                    ci.extend(boot(rows,base['resize',side,()],C['seed'],reference='resize',**tags))
            ci.extend(boot(ref,ref,C['seed'],split=split,experiment='resolution',side=0,
                           fractions=[],method='original',cap=0,reference='original'))
        for (method,side,f,cap), rows in reg.items():
            tags = dict(split=split,side=side,fractions=list(f),method=method,cap=cap)
            summary = dict(**tags,**aggregate(rows))
            if method in ('jpeg','webp','jpeg_roi'):
                fixed.append(summary)
            else:
                regs.append(summary)
                fixed.append(summary)
            if split=='test':
                base_rows = reg['base',side,f,cap]
                fields = dict(experiment='fixed_budget' if method in ('jpeg','webp','jpeg_roi') else 'region',**tags)
                ci.extend(boot(rows,base_rows,C['seed'],reference='base',**fields))
                if method=='explore' or method.startswith('mixed_'):
                    ci.extend(boot(rows,reg['roi',side,f,cap],C['seed'],reference='roi',**fields))
        for winner in freeze['by_side_budget']:
            cap,side,f = winner['cap'],winner['side'],tuple(winner['fractions'])
            rows = gate(base['progdtd',side,f],cap)
            tags = dict(split=split,side=side,fractions=list(f),method='progdtd_val_selected',cap=cap)
            if not selection or side==selection[0]['side']:
                fixed.append(dict(**tags,**aggregate(rows)))
            if split=='test':
                ci.extend(boot(rows,ref,C['seed'],reference='original',experiment='rate',**tags))
    write_csv('resolution_comparison.csv',ress)
    write_csv('rate_distortion_detection.csv',rds)
    write_csv('region_exploration.csv',regs,('split','method','side','cap'))
    write_csv('fixed_budget_comparison.csv',fixed,('split','method','side','cap'))
    write_csv('bootstrap_ci.csv',ci)
    make_figures(ress,rds,regs)
    report(ress,rds,regs,fixed,ci,selection,freeze)


def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'


def pp(x):
    return '—' if x is None else f'{100*x:+.2f} 个百分点'


def report(ress,rds,regs,fixed,ci,selection,freeze):
    allres = {(r['method'],r['side']):r for r in ress if r['split']=='test' and r['stratum']=='all'}
    original = allres['original',0]
    original_receiver = allres['original_receiver',0]
    audit = json.loads(Path('oracle_audit.json').read_text())
    manifest = json.loads(Path('manifest_audit.json').read_text())
    rd = {(r['side'],r['cap'],r['y_fraction'],r['z_fraction']):r for r in rds if r['split']=='test'}
    winners = freeze['by_budget']
    peak = max(r['recall'] for r in winners)
    near = next(r for r in winners if r['recall']>=peak-C['budget_recommendation_val_recall_margin'])
    focus = near['cap']
    pick = rd[(near['side'],focus,*near['fractions'])]
    val,test = manifest['val'],manifest['test']
    lines = ['# ProgDTD 极低码率动物可检测性与抗漏检实验','',
        f"20 张验证集抽样完成流程检查。正式验证集 {val['images']} 张（{val['cameras']} 个相机位置，{val['gt_boxes']} 个动物框），"
        f"测试集 {test['images']} 张（{test['cameras']} 个位置，{test['gt_boxes']} 个框）。"
        "已逐图核对本地 WCS 框、原标注尺寸和官方相机划分，配置及混合比例在验证集冻结。",
        '', '## 分辨率与压缩失真','',
        f"原图参考 Recall **{pct(original['recall'])}**，Precision **{pct(original['precision'])}**。"
        f"该参考使用已有 MD V6 Compact 1280 预测，用于定义自然漏检。原图直接走同一 640 接收链路的 Recall 为 **{pct(original_receiver['recall'])}**，"
        "与缩放图和重建图使用相同的检测器设置，用于分解下表的分辨率和失真差值。",
        '', '| 最长边 | 缩放 Recall | 全前缀 Recall | 原图参考→缩放降幅 | 缩放→重建降幅 | 小框 Recall（缩放 / 重建） | PSNR | SSIM |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    dominant = defaultdict(list)
    for side in SIDES:
        a,b = allres['resize',side],allres['progdtd',side]
        res_loss,comp_loss = original_receiver['recall']-a['recall'],a['recall']-b['recall']
        dominant['缩放阶段' if res_loss >= comp_loss else '压缩阶段'].append(str(side))
        lines.append(f"| {side} | {pct(a['recall'])} | {pct(b['recall'])} | {pp(res_loss)} | {pp(comp_loss)} | "
                     f"{pct(a['small_recall'])} / {pct(b['small_recall'])} | {b['mean_psnr']:.2f} | {b['mean_ssim']:.4f} |")
    lines.extend(['', '。'.join(f"{'、'.join(sides)}px 的较大 Recall 降幅出现在{label}" for label,sides in dominant.items())+'。',
        '', '## 真实报文预算与基础层','',
        f"在各档使用其验证集最优配置。若要求验证 Recall 距峰值不超过 2 个百分点，最省包的选择为 **{near['side']}px / {focus} 包**"
        f"（y/z={pick['y']}/{pick['z']}）。其测试 Recall {pct(pick['recall'])}，Precision {pct(pick['precision'])}，"
        f"原图已检框保持 {pct(pick['original_retention'])}，小框 Recall {pct(pick['small_recall'])}，"
        f"未服务 {pick['unserved']} 张，平均发送 {pick['mean_bytes']:.0f}B 载荷、{pick['mean_packets']:.2f} 包，"
        f"含包头与末包填充平均 {pick['mean_wire_bytes']:.0f}B。",
        '', '| 总包数 | 验证选定最长边 | y/z | 测试 Recall | 测试 Precision | 未服务 |',
        '|---:|---:|---:|---:|---:|---:|'])
    for r in winners:
        v = rd[(r['side'],r['cap'],*r['fractions'])]
        lines.append(f"| {r['cap']} | {r['side']} | {v['y']}/{v['z']} | {pct(v['recall'])} | {pct(v['precision'])} | {v['unserved']} |")
    lines.extend(['', '## 区域增强、传统编码与训练空间',''])
    if selection:
        spec = selection[0]
        side,base_cap = spec['side'],spec['selected_base_at_cap']
        mix = f"mixed_{spec['mixed_roi_share']:g}"
        same = {(r['method'],r['cap']):r for r in fixed if r['split']=='test' and r['side']==side}
        base = same['base',base_cap]
        lines.extend([
            f"共同基础层为 **{side}px**，y/z 前缀比例为 {spec['fractions']}。以服务率 ≥90%、Recall ≥3% 为区域实验入口，优先检查 8 包档。在验证选择的 {base_cap} 包下，"
            f"验证服务 {spec['validation_base_served']}/{val['images']} 张，验证 Recall {pct(spec['validation_base_recall'])}。"
            f"同预算测试基础层 Recall **{pct(base['recall'])}**，原图已检动物保持率 **{pct(base['original_retention'])}**，"
            f"小目标 Recall **{pct(base['small_recall'])}**，未服务 {base['unserved']} 张。",
            f"混合策略比较了 25%、50%、75% 的初始 ROI 预算份额。验证集按关注预算的平均 Recall 冻结为 **{100*spec['mixed_roi_share']:.0f}%**。"
            f"下表固定 {focus} 包，整图和区域基础层使用 {side}px。",
            '', '| 方法 | Recall | Precision | 原图漏检恢复 | 原图已检保持 | 基础层压缩漏检恢复 | 小框 Recall | 平均载荷 B | 未服务 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        names = dict(base='全图基础层',uniform='全图渐进增强',roi='ROI 优先',explore='框外探索',jpeg='JPEG',webp='WebP',
                     jpeg_roi='基础层 + 原分辨率 JPEG ROI',progdtd_val_selected='同尺寸验证选定 ProgDTD',
                     oracle_gt_greedy='GT 贪心 Oracle',oracle_observed_slate='已测策略 Oracle',**{mix:'混合增强'})
        for m,label in names.items():
            r = same.get((m,focus))
            if r:
                lines.append(f"| {label} | {pct(r['recall'])} | {pct(r['precision'])} | {pct(r['natural_recovery'])} | "
                             f"{pct(r['original_retention'])} | {pct(r['compression_recovery'])} | "
                             f"{pct(r['small_recall'])} | {r.get('mean_bytes',0):.0f} | {r['unserved']} |")
        def interval(m,metric):
            return next(r for r in ci if r['method']==m and r['reference']=='roi' and r['side']==side
                        and r['cap']==focus and r['metric']==metric)
        explored,mixed = interval('explore','natural_recovery'),interval(mix,'natural_recovery')
        formatted = lambda r: f"{pp(r['delta'])}（95% CI {pp(r['paired_ci_low'])} 至 {pp(r['paired_ci_high'])}）"
        lines.extend(['',f"相对 ROI 优先，框外探索的原图漏检恢复差为 **{formatted(explored)}**，混合增强为 **{formatted(mixed)}**。"])
        if any(r['paired_ci_low'] is not None and r['paired_ci_low']>0 for r in (explored,mixed)):
            lines.append('保留观察到显著恢复收益的区域分配策略，并用原图已检框保持率衡量部署取舍。')
        else:
            lines.append('当前配对结果未证实框外预算提高自然漏检恢复率。建议修改抗漏检创新点，保留独立区域记录和自然漏检分层，将优于 ROI 降为待验证假设。')
        lines.extend(['', '| 预算 | 框外 vs ROI 自然漏检恢复配对差 | 混合 vs ROI 自然漏检恢复配对差 | 混合 vs ROI 总 Recall 差 |',
                      '|---:|---|---|---|'])
        for cap in CAPS:
            def contrast(method, metric):
                return next(r for r in ci if r['method']==method and r['reference']=='roi' and r['side']==side
                            and r['cap']==cap and r['metric']==metric)
            lines.append(f"| {cap} | {formatted(contrast('explore','natural_recovery'))} | "
                         f"{formatted(contrast(mix,'natural_recovery'))} | {formatted(contrast(mix,'recall'))} |")
        lines.append('分预算区间未做多重比较校正，用于观察预算间的变化。')
        b,o,w = (same[m,focus] for m in ('base','oracle_observed_slate','webp'))
        lines.append(f"已测策略 Oracle 相对基础层的自然漏检恢复差为 {pp(o['natural_recovery']-b['natural_recovery'])}，"
                     f"同尺寸 WebP 相对基础层的 Recall 差为 {pp(w['recall']-b['recall'])}。"
                     "前者衡量已有区域动作可选空间，后者衡量已观察到的同预算整图编码差距。本轮未训练模型。")
    else:
        lines.append('验证集没有达到预设服务率与 Recall 门槛的全图基础层，按条件跳过区域增强。')
    lines.extend([
        '', '## 历史 Oracle 异常复核','',
        f"256px、基础层包数 +8 的历史比较使用相同四块候选、可行包数与 {audit['denominator']} 个原图漏检框分母。"
        f"低阈值 ROI 恢复 {audit['counts']['low_threshold']} 个（{pct(audit['rates']['low_threshold'])}），"
        f"旧 Oracle 恢复 {audit['counts']['old_oracle']} 个（{pct(audit['rates']['old_oracle'])}）。"
        "原代码把已命中框的数量作为框索引上界，漏掉索引超过该上界的原图漏检框。"
        f"按完整索引修正后恢复 {audit['counts']['corrected_oracle']} 个（{pct(audit['rates']['corrected_oracle'])}）。"
        "已逐图验证修正 Oracle 对该目标的恢复数至少等于低阈值 ROI。该上界限于旧候选及原图漏检恢复指标。",
        '', '## 评价口径与复现','',
        '- 动物分数阈值 0.2、IoU 0.5，按分数一对一匹配。CSV 同时给出从 ≥0.05 和 ≥0.20 导出检测计算的截断 AP50。'
        '标注横纵坐标按实际尺度分别映射。小框面积 ≤标注图面积 1%。场景分层沿用历史清单的互斥分组，'
        '按多框、小框、时钟夜间、普通顺序划分，空标注图单列。',
        '- 分辨率表的 PSNR/SSIM 以同尺寸未压缩图为基准，另有以 640px 原图参考测量总像素损失的列。'
        '区域和传统对照统一在 640px 参考画布上计算。PSNR 平均纳入有有限值的服务图，像素完全一致时单列计数，SSIM 记 1。',
        '- 400B 报文含 8B 包头。画帧头、记录头、坐标、依赖、y/z 通道计数和真实熵编码字节计入有效载荷。'
        '基础层装不下时图及人工框保留在分母。编码时间含试编码，发送端原图检测来自历史缓存。'
        '区域按相同尺寸小批处理，批次时间按块分摊。并行测试批次共享 GPU，绝对时间反映该服务器负载。',
        '- 整图增量发送相同 y 表示的后续通道，显式依赖基础层，重复 z 计费。区域增强从原始像素裁剪 4×4 网格，'
        '逐块试编、按分值每字节贪心选块，接收端贴回独立解码结果。区域各用独立编码记录。单向传输，无接收端反馈。'
        'GT 贪心和已测策略 Oracle 仅用于诊断，后者只在实际已测状态内取最大值。',
        '- 自然漏检分母是所有原图漏检人工框。压缩漏检分母是原图已检、共同基础层成功服务后仍漏检的框。'
        'Bootstrap 以相机位置为簇，用相同位置权重计算两种策略的配对差，报告百分位 95% 区间。',
        '- 结果相对当前 WCS 发布版标注；漏标可能把真实动物计作 FP，MegaDetector 的训练数据也可能与 WCS 重叠。'
        '独立泛化仍待验证。','',
        '复现入口为 ./run.sh。逐图缓存和日志位于 cache/、logs/，验证选择位于 frozen_base.json 和 frozen_selection.json。'
        '示例图绿色为人工框、红色为检测框。examples/ 提供 400B 定长封包及对应有效载荷。'])
    Path('BOTTLENECK_RESULTS.md').write_text('\n'.join(lines)+'\n')
