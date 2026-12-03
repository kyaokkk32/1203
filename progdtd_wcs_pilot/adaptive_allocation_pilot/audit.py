"""Read-only historical candidate audit. GT selectors are diagnostic only."""
import csv,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CAPS=[2,4,6,8,12,16,24]
def save(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def load(p):return json.loads(p.read_text())
def candidate_pool(split,i):
    sources=[('global','spatial_channel_pilot_20261203/cache/prog/'+split),('hybrid','hybrid_spatial_channel_pilot/cache/'+split),('compact','adaptive_local_hyperprior_pilot/cache/system_'+split)]
    out=[]
    for family,d in sources:
        for n,r in enumerate(load(ROOT/d/(i+'.json'))['states']):
            if r.get('side')!=256:continue
            if 'oracle' in str(r.get('method','')).lower():continue
            assert r['n_gt']==r['tp']+r['fn']
            out.append({**r,'candidate':f'{family}:{n}','family':family})
    return out

def run():
    import sys
    sys.path.insert(0,str(ROOT/'hybrid_spatial_channel_pilot'))
    from hybrid_io import old_prog,cohort
    selected=[];pareto=[];util=[]
    for split in ['val','test']:
        rows=cohort(split)
        assert len(rows)==(200 if split=='val' else 600)
        if split=='test':assert sum(len(r['boxes']) for r in rows)==933
        for row in rows:
            i=str(row['image_id']); pool=candidate_pool(split,i); anchors=old_prog(split,i)
            for cap in CAPS:
                for match,limit in [('packet',392*cap),('matched',anchors[cap]['bytes'])]:
                    feasible=[r for r in pool if r['bytes']<=limit]
                    base=anchors[cap]
                    assert any(r['bytes']==base['bytes'] and r['tp']==base['tp'] for r in feasible)
                    choices={'strong_global':base,
                        'diagnostic_recall':max(feasible,key=lambda r:(r['tp'],-r['fp'],-r['bytes'])),
                        'sender_psnr':max(feasible,key=lambda r:(r.get('psnr') or -1,-r['bytes']))}
                    choices['diagnostic_psnr']=choices['sender_psnr']
                    for name,r in choices.items():
                        selected.append({**{k:v for k,v in r.items() if not isinstance(v,(dict,list))},'split':split,'image_id':i,'camera':row['location'],'cap':cap,'match':match,'budget_B':limit,'selector':name})
                    for r in feasible:
                        p=r.get('psnr') or -1
                        if not any(t['tp']>=r['tp'] and (t.get('psnr') or -1)>=p and (t['tp']>r['tp'] or (t.get('psnr') or -1)>p) for t in feasible):
                            pareto.append(dict(split=split,image_id=i,cap=cap,match=match,candidate=r['candidate'],tp=r['tp'],psnr=r.get('psnr'),bytes=r['bytes']))
                old=next(r for r in pool if r['family']=='compact' and r['method']=='compact_reuse' and r['cap']==cap and r['match']=='packet')
                util.append(dict(split=split,image_id=i,camera=row['location'],cap=cap,bytes=old['bytes'],remaining=392*cap-old['bytes'],utilization=old['bytes']/(392*cap),heads=old.get('head_B'),repeated_z=old.get('repeated_z_B'),records=old.get('physical_records'),reason='archived path, recompression savings not reinvested; terminal depth unavailable in cache'))
    save('historical_selected.csv',selected);save('historical_pareto.csv',pareto);save('budget_utilization.csv',util)
    grouped=defaultdict(list)
    for r in selected:grouped[r['split'],r['match'],r['cap'],r['selector']].append(r)
    summary=[];ci=[]
    for (split,match,cap,name),rs in grouped.items():
        n=sum(r['n_gt'] for r in rs);tp=sum(r['tp'] for r in rs);fp=sum(r['fp'] for r in rs)
        summary.append(dict(split=split,match=match,cap=cap,selector=name,images=len(rs),gt=n,recall=tp/n,precision=tp/(tp+fp) if tp+fp else 0,bytes=np.mean([r['bytes'] for r in rs]),psnr=np.mean([r['psnr'] for r in rs if r.get('psnr') is not None]),service=np.mean([r['served'] for r in rs])))
        if name not in ['diagnostic_recall','sender_psnr']:continue
        base=grouped[split,match,cap,'strong_global']; bs={r['image_id']:r for r in base};cams=defaultdict(lambda:np.zeros(2))
        for r in rs:cams[r['camera']]+=r['tp']-bs[r['image_id']]['tp'],r['n_gt']
        a=np.array(list(cams.values()));rng=np.random.default_rng(20261203);samples=[]
        for _ in range(2500):
            v=a[rng.integers(len(a),size=len(a))].sum(0);samples.append(v[0]/max(1,v[1]))
        lo,hi=np.quantile(samples,[.025,.975]);ci.append(dict(split=split,match=match,cap=cap,selector=name,delta_recall=sum(a[:,0])/sum(a[:,1]),low=lo,high=hi))
    save('historical_summary.csv',summary);save('historical_bootstrap.csv',ci)
    print('audited 200 val, 600 test, exact finite candidate recall and PSNR selection; no deployment GT use')
if __name__=='__main__':run()
