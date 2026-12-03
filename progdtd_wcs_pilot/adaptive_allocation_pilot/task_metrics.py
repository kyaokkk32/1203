from audit import *
import sys,time
sys.path.insert(0,str(ROOT/'hybrid_spatial_channel_pilot'))
from hybrid_io import average_precision

def run():
    chosen=list(csv.DictReader((HERE/'historical_selected.csv').open()))+list(csv.DictReader((HERE/'ranker_selected.csv').open()))
    grouped=defaultdict(list);original={}
    for r in chosen:
        key=r['split'],r['image_id']
        if key not in original:original[key]={v['candidate']:v for v in candidate_pool(*key)}
        cand=r.get('candidate')
        if cand:state=original[key][cand]
        else:
            state=next(v for v in original[key].values() if v['family']=='global' and str(v['cap'])==r['cap'] and str(v['model'])==r['model'])
        grouped[r['split'],r['match'],int(r['cap']),r['selector']].append((r,state))
    output=[];ci=[]
    for (split,match,cap,method),rows in grouped.items():
        def total(k):return sum(float(s.get(k) or 0) for _,s in rows)
        def ratio(a,b):return total(a)/max(1,total(b))
        scores=[o for _,s in rows for o in s.get('outcomes',[])]
        ps=[s['psnr'] for _,s in rows if s.get('psnr') is not None]
        output.append(dict(split=split,match=match,cap=cap,method=method,images=len(rows),gt=total('n_gt'),recall=ratio('tp','n_gt'),precision=total('tp')/max(1,total('tp')+total('fp')),small_recall=ratio('tp_small','n_small'),natural_recovery=ratio('natural_recovered','n_natural'),retention=ratio('original_retained','n_original'),ap50=average_precision([s for _,s in rows]),psnr=np.mean(ps),ssim=np.mean([s['ssim'] for _,s in rows if s.get('ssim') is not None]),payload_B=total('bytes')/len(rows),wire_B=total('wire_bytes')/len(rows),service=total('served')/len(rows),encode_cached_s=total('encode_s')/len(rows),decode_cached_s=total('decode_s')/len(rows),roi_psnr=np.mean([s['roi_psnr'] for _,s in rows if s.get('roi_psnr') is not None]) if any(s.get('roi_psnr') is not None for _,s in rows) else None))
        if method not in ['linear_sender','confidence_rule']:continue
        bases={r['image_id']:s for r,s in grouped[split,match,cap,'strong_global']};cams=defaultdict(lambda:np.zeros(2))
        for r,s in rows:cams[r['camera']]+=s['tp']-bases[r['image_id']]['tp'],s['n_gt']
        a=np.array(list(cams.values()));rng=np.random.default_rng(20261203)
        draws=[a[rng.integers(len(a),size=len(a))].sum(0) for _ in range(2500)]
        lo,hi=np.quantile([v[0]/max(1,v[1]) for v in draws],[.025,.975])
        ci.append(dict(split=split,match=match,cap=cap,method=method,delta_recall=a[:,0].sum()/a[:,1].sum(),low=lo,high=hi))
    save('task_metrics.csv',output);save('ranker_bootstrap.csv',ci)
if __name__=='__main__':run()
