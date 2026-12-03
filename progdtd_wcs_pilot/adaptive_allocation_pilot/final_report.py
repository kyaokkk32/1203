"""Final camera-paired task evaluation; selectors consume sender features only."""
from audit import *
import sys
sys.path.insert(0,str(ROOT/'hybrid_spatial_channel_pilot'))
from hybrid_io import cohort,old_prog,average_precision
from expanded_pool import pool
from rank_cached import features
from hybrid_report import cached_legacy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def mean(rs,k):
    a=[float(r[k]) for r in rs if r.get(k) is not None]
    return float(np.mean(a)) if a else None

def metrics(rs):
    def total(k):return sum(float(r.get(k) or 0) for r in rs)
    def ratio(a,b):return total(a)/max(1,total(b))
    return dict(images=len(rs),gt=total('n_gt'),tp=total('tp'),fp=total('fp'),fn=total('fn'),recall=ratio('tp','n_gt'),precision=total('tp')/max(1,total('tp')+total('fp')),ap50=average_precision(rs),small_recall=ratio('tp_small','n_small'),natural_recovery=ratio('natural_recovered','n_natural'),retention=ratio('original_retained','n_original'),psnr=mean(rs,'psnr'),ssim=mean(rs,'ssim'),payload_B=mean(rs,'bytes'),wire_B=mean(rs,'wire_bytes'),service=mean(rs,'served'),bpp=8*total('bytes')/max(1,total('pixels')),wire_bpp=8*total('wire_bytes')/max(1,total('pixels')),roi_psnr=mean(rs,'roi_psnr'),outside_psnr=mean(rs,'outside_psnr'),decode_s=mean(rs,'decode_s'),encode_search_and_detection_s=mean(rs,'encode_search_and_detection_s'),new_candidate_pipeline_s=mean(rs,'new_candidate_pipeline_s'))

def main():
    assert len(list((HERE/'cache'/'val').glob('*.json')))==200
    assert len(list((HERE/'cache'/'test').glob('*.json')))==600
    weights=np.array(load(HERE/'frozen_expanded_ranker.json')['weights'])
    selected=[];pareto=[];progress=[];util=[]
    for split in ['val','test','external']:
        if split=='external':
            paths=list((HERE/'cache'/'external').glob('*.json'))
            expected=len(load(HERE/'external_cct'/'frozen_external_manifest.json'))
            assert len(paths)==expected,(len(paths),expected)
            for p in paths:
                d=load(p)
                for r in d['states']:selected.append({**r,'split':split,'image_id':d['id'],'camera':d['camera']})
            continue
        rows=cohort(split)
        assert len(rows)==(200 if split=='val' else 600)
        for row in rows:
            i=str(row['image_id']);candidates=pool(split,i);anchors=old_prog(split,i)
            cache=load(HERE/'cache'/split/(i+'.json'))
            legacy=cached_legacy(row,split)
            for trace in cache['audit']:
                final=trace['trace'][-1]
                util.append(dict(split=split,image_id=i,group=trace['group'],policy=trace['policy'],**final))
            for cap in CAPS:
                for match,limit in [('packet',392*cap),('matched',anchors[cap]['bytes'])]:
                    feasible=[r for r in candidates if r['bytes']<=limit]
                    assert all('oracle' not in str(r.get('method','')).lower() for r in feasible)
                    choices={'strong_global':anchors[cap],
                             'linear_sender':max(feasible,key=lambda r:float(features(r)@weights)),
                             'confidence_rule':max(feasible,key=lambda r:sum(s for s,_ in r.get('outcomes',[]))),
                             'sender_psnr':max(feasible,key=lambda r:r.get('psnr') or -1),
                             'diagnostic_recall':max(feasible,key=lambda r:(r['tp'],-r['fp'],-r['bytes']))}
                    for policy in ['global','spatial','hybrid']:
                        subset=[r for r in feasible if r['candidate'].startswith('new:') and r['policy']==policy and r['group']==load(HERE/'frozen_progressive.json')['by_policy'][policy]]
                        if subset:choices['prefix_'+policy]=max(subset,key=lambda r:r.get('psnr') or -1)
                    for old in legacy:
                        if old['method']!='strong_prog' and old['cap']==cap and old['match']==('packets' if match=='packet' else match) and old['bytes']<=limit:
                            choices[old['method']]=old
                    for method,r in choices.items():
                        assert r['bytes']<=limit and r['tp']+r['fn']==len(row['boxes'])
                        selected.append({**r,'split':split,'image_id':i,'camera':row['location'],'selector':method,'cap':cap,'match':match,'budget_B':limit,'new_candidate_pipeline_s':cache['total_s']})
                    for r in feasible:
                        if not any(t['tp']>=r['tp'] and (t.get('psnr') or -1)>=(r.get('psnr') or -1) and (t['tp']>r['tp'] or (t.get('psnr') or -1)>(r.get('psnr') or -1)) for t in feasible):
                            pareto.append(dict(split=split,image_id=i,cap=cap,match=match,candidate=r['candidate'],tp=r['tp'],psnr=r.get('psnr'),bytes=r['bytes']))
    save('allocation_per_image.csv',[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in selected]);save('exact_pareto.csv',pareto);save('new_path_utilization.csv',util)
    grouped=defaultdict(list)
    for r in selected:grouped[r['split'],r['match'],r['cap'],r['selector']].append(r)
    distribution=[]
    for split in ['val','test','external']:
        rs=grouped[split,'packet',8,'strong_global']
        for count in range(6):
            n=sum((r['n_gt']==count if count<5 else r['n_gt']>=5) for r in rs)
            distribution.append(dict(split=split,gt_count=str(count) if count<5 else '5+',images=n))
    save('gt_count_distribution.csv',distribution)
    summary=[];cis=[]
    for (split,match,cap,method),rs in grouped.items():
        summary.append(dict(split=split,match=match,cap=cap,method=method,**metrics(rs)))
        base={r['image_id']:r for r in grouped[split,match,cap,'strong_global']}
        if method=='strong_global':continue
        camera=defaultdict(lambda:np.zeros(6))
        for r in rs:
            b=base[r['image_id']];v=camera[r['camera']]
            v[:2]+=r['tp']-b['tp'],r['n_gt']
            v[2:4]+=r['bytes']-b['bytes'],1
            if r.get('psnr') is not None and b.get('psnr') is not None:v[4:]+=r['psnr']-b['psnr'],1
        a=np.array(list(camera.values()));rng=np.random.default_rng(20261203)
        draws=np.array([a[rng.integers(len(a),size=len(a))].sum(0) for _ in range(2500)])
        for metric,j in [('recall',0),('payload_B',2),('psnr',4)]:
            if a[:,j+1].sum()==0:continue
            samples=draws[:,j]/np.maximum(draws[:,j+1],1);lo,hi=np.quantile(samples,[.025,.975])
            cis.append(dict(split=split,match=match,cap=cap,method=method,metric=metric,delta=a[:,j].sum()/a[:,j+1].sum(),low=lo,high=hi))
    ratio_specs={'precision':('tp','positive'),'small_recall':('tp_small','n_small'),
                 'natural_recovery':('natural_recovered','n_natural'),'retention':('original_retained','n_original')}
    for (split,match,cap,method),rs in grouped.items():
        if method=='strong_global':continue
        base={r['image_id']:r for r in grouped[split,match,cap,'strong_global']}
        for metric,(num,den) in ratio_specs.items():
            camera=defaultdict(lambda:np.zeros(4))
            for r in rs:
                b=base[r['image_id']]
                def denominator(v):return v['tp']+v['fp'] if den=='positive' else v[den]
                camera[r['camera']]+=r[num],denominator(r),b[num],denominator(b)
            a=np.array(list(camera.values()));rng=np.random.default_rng(20261203)
            draws=np.array([a[rng.integers(len(a),size=len(a))].sum(0) for _ in range(2500)])
            samples=draws[:,0]/np.maximum(1,draws[:,1])-draws[:,2]/np.maximum(1,draws[:,3])
            lo,hi=np.quantile(samples,[.025,.975]);v=a.sum(0)
            cis.append(dict(split=split,match=match,cap=cap,method=method,metric=metric,delta=v[0]/max(1,v[1])-v[2]/max(1,v[3]),low=lo,high=hi))
    save('allocation_summary.csv',summary);save('camera_bootstrap.csv',cis)
    for split in ['val','test','external']:
        for match in ['packet','matched']:
            for x,y,name in [('cap','recall','packet_recall'),('payload_B','recall','rate_recall'),('payload_B','psnr','rate_psnr')]:
                plt.figure(figsize=(7,4))
                for m in ['strong_global','prefix_global','linear_sender','sender_psnr','hevc','webp','diagnostic_recall']:
                    a=sorted([r for r in summary if r['split']==split and r['match']==match and r['method']==m],key=lambda r:r['cap'])
                    if a:plt.plot([r[x] for r in a],[r[y] for r in a],marker='o',label=m)
                plt.xlabel(x);plt.ylabel(y);plt.legend(fontsize=8);plt.tight_layout();plt.savefig(HERE/'figures'/f'{split}_{match}_{name}.png');plt.close()
    write_narrative(summary)

def write_narrative(summary):
    lines=['# 自适应全局—局部码率分配结果','','200张验证图冻结发送端线性排序权重及正则参数，600张历史WCS图只做探索；外部CCT固定29个位置、87张人工框图，按相机位置配对Bootstrap 2500次。933是WCS测试框数。自然漏检参考在WCS复用历史原图1280检测，在CCT使用原图640检测；各数据集内部所有方法共用同一参考。外部候选包含验证锁定的强全局和新增累计路径，未复刻全部旧ROI与旧混合轨迹，因此迁移结果同时受候选覆盖差异影响。外部CCT按固定图像ID哈希每位置选3个不同序列，共87张，均含人工动物框，不含空图，外部Precision不覆盖完整空图部署分布。CCT属于已公开的MegaDetector训练来源，具体训练相机未披露，本轮外部评估不构成与检测器训练独立的泛化证明。','','## 真实编码与预算利用率','','复用六权重历史强ProgDTD/空间/混合缓存。新增真实累计路径用权重0、256px、4×4潜变量网格、基础y/z=4/3，首次增强共享新增32个z通道。20图扫描4/8/16/32通道组，筛选8/32进入完整200图。每步真实序列化追加批次，仅传新增y，共享z只定义一次，按累计总字节报价。每个保存状态独立解码并与整数y目标核对。旧混合24包在200验证及600历史测试图中全部达到平均192个y通道，即该权重通道上限。3534B余量主要来自256px权重0全部通道已经耗尽，不能归因于分配器纯粹提前停止。共享z后报价与回投预算能改善中间码率，但高预算还需要更高质量权重或分辨率。historical_terminal_depth.csv保存逐图核查，新路径日志区分预算拒绝与通道耗尽。有限候选的完整穷举选择仅限已测候选，GT不进入部署打分。所有oracle_gt及其他Oracle命名的历史候选在池入口直接剔除，GT生成的候选不得进入验证拟合或部署选择。','','全局回退包含历史强全局配置；累计全局基线也使用共享z。逐预算全局回退可切换模型或基础前缀，属于独立预算编码。各条新增固定路径的前缀才属于累计续传。cumulative系列的通道组大小按200验证图固定，并写入frozen_progressive.json，测试各预算沿同一条路径。发送端线性分数使用重建PSNR/SSIM、检测置信统计、字节及候选族。GT只用于验证拟合及诊断，未使用测试GT调参。当前尚未实现中间检测特征张量差，分数统计用于轻量排序。拟合入口的导入覆盖曾让旧冻结仅使用历史候选，现已修正，import_scope_correction.json记录修复；旧外部局部缓存已隔离，正式外部结果全部用修正后的验证冻结重跑。随后候选来源审计发现历史oracle_gt状态曾混入候选池，已显式剔除并重新冻结及重评；此前本轮排序中间数值作废，见oracle_candidate_correction.json和invalid_oracle_candidate_pool。','','## 系统结果','','表中为逐图实际字节上限匹配，Recall百分比。验证集线性结果为全验证拟合后的描述值，超参由相机五折OOF选取，泛化判断依据冻结后的历史与外部结果。','','|数据|包数|强全局|共享z累计全局|发送端线性|最高PSNR规则|有限候选GT诊断|','|---|---:|---:|---:|---:|---:|---:|']
    for split in ['val','test','external']:
        for cap in CAPS:
            def cell(m):
                r=next((r for r in summary if r['split']==split and r['match']=='matched' and r['cap']==cap and r['method']==m),None)
                return f"{100*r['recall']:.2f}" if r else '—'
            lines.append('|'+ '|'.join([split,str(cap),cell('strong_global'),cell('prefix_global'),cell('linear_sender'),cell('sender_psnr'),cell('diagnostic_recall')])+'|')
    lines+=['','## 固定重建与训练决定','','上一轮相同解码潜变量的紧凑+共享z载荷节省21.65%，整包计费节省16.97%。这两项是相对旧混合码流的无损重组织收益。新增累计批次会付出每批长度字段，其实际成本已包含在新路径。任务收益以本轮同报文上限和逐图实际字节约束评价。','','本轮不启动正式网络训练。外部CCT的检测器训练重叠风险尚未排除，严格独立外部验证仍缺失。HBID24K已取得人工框样本，但三份JSON只有数字图名，内嵌图片无EXIF，当前不能核查相机ID，未用于相机配对评估。','','## 时间、指标与复跑','','allocation_summary.csv提供Recall、Precision、缓存导出≥0.05截断AP50、小目标、自然漏检恢复、原已检保持、PSNR/SSIM、ROI内外、载荷/整包、服务率。码率bpp分母应取256编码尺寸宽×高，逐图尺寸在历史缓存及pixels字段。历史时间来自原缓存，新增路径encode_search_and_detection_s与new_candidate_pipeline_s含整图搜索、重建和检测总墙钟。全候选排序还依赖历史缓存，历史候选在新服务器端重新生成的统一成本未实测，因此本轮不声称全候选排序达到这些端到端部署时间。各并行图共享GPU。旧全局缓存缺少ROI分区图，相关字段留空。','','run.sh audit复核历史，smoke/val/test可按offset、limit断点重跑。expanded_pool.py freeze冻结扩展排序器；external_eval.py评估固定CCT图；final_report.py汇总。所有旧实验只读。']
    (HERE/'ADAPTIVE_ALLOCATION_RESULTS.md').write_text('\n'.join(lines)+'\n')
    (HERE/'status.json').write_text(json.dumps(dict(smoke_completed=20,val_new_paths=200,test_new_paths=600,external_images=len(list((HERE/'cache'/'external').glob('*.json'))),formal_training_started=False),indent=2))
    print('final report built',flush=True)
if __name__=='__main__':main()
