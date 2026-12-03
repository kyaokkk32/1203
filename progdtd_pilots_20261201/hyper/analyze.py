"""Compare policies with real encoded bytes on disjoint calibration/evaluation units."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from hyper_pilot import YS, ZS, HOME, BASE, center_image, samples, Codec, open_model
import torch

NET_PACKET_BYTES = 400
BUDGETS = [1, 2, 3, 4, 6, 8, 12, 16]

def load_run(variant,split):
    units = {}
    with (HOME/f'{variant}_{split}.csv').open() as stream:
        for row in csv.DictReader(stream):
            name = row['unit']
            point = (int(row['ky']),int(row['kz']))
            if name not in units:
                units[name] = {'source':row['source'],'w':int(row['w']),'h':int(row['h']),'data':{}}
            target=units[name]['data']
            assert point not in target
            target[point] = int(row['total']),float(row['psnr'])
    for obj in units.values():
        assert len(obj['data'])==len(YS)*len(ZS)
    return units

def build_features(sampleset,data):
    feats={}
    for key,src,label,im,x,y in samples(sampleset,data):
        lum=np.asarray(im.convert('L'),dtype=float)/255
        # Source texture and size are visible before bit allocation.
        gx=np.abs(np.diff(lum,axis=1)).mean() if lum.shape[1]>1 else 0.
        gy=np.abs(np.diff(lum,axis=0)).mean() if lum.shape[0]>1 else 0.
        feats[key]=np.array([math.log2(lum.size),math.log1p(64*(gx+gy)),lum.std()*4])
    return feats

def closest_equal(ky):
    return min(ZS,key=lambda kz:abs(kz-ky*128/192))

def fit(calibration):
    return {ky:min(ZS,key=lambda kz:sum(u['data'][ky,kz][0] for u in calibration))
            for ky in YS}

def selectors(obj,global_fit,local_fit):
    grid=obj['data']
    return {'equal':[(ky,closest_equal(ky)) for ky in YS],
            'fixed':[(ky,global_fit[ky]) for ky in YS],
            'texture':[(ky,local_fit[ky]) for ky in YS],
            'trial_encode':[(ky,min(ZS,key=lambda kz:grid[ky,kz][0])) for ky in YS]}

def summarize_ci(rows):
    groups=defaultdict(list)
    for src,v in rows: groups[src].append(v)
    vv=np.array([np.mean(g) for g in groups.values()])
    if not len(vv): return [None,None,None]
    rng=np.random.default_rng(111)
    bs=vv[rng.integers(0,len(vv),size=(1200,len(vv)))].mean(1)
    return [float(vv.mean()),*np.quantile(bs,[.025,.975]).tolist()]

def main():
    report={}; cost=[]; frontier=[]
    data=json.loads((HOME/'manifest.json').read_text())
    for variant in ['frozen','tuned']:
        cal=load_run(variant,'val')
        cfeat=build_features('val',data); keys=list(cal)
        xcal=np.stack([cfeat[k] for k in keys])
        sd=np.maximum(xcal.std(0),[1,.15,.15])
        global_fit=fit(list(cal.values()))
        report[variant]={'fixed_kz_by_ky':global_fit}
        for split in ['vtest','kodak','roi']:
            objs=load_run(variant,split); features=build_features(split,data)
            budget_data={p:[] for p in BUDGETS}; res={}
            for name,obj in objs.items():
                distance=(((features[name]-xcal)/sd)**2).sum(1)
                localfit=fit([cal[keys[i]] for i in np.argsort(distance)[:9]])
                grids=selectors(obj,global_fit,localfit)
                grid=obj['data']
                for ky in YS:
                    i=YS.index(ky); pts={k:v[i] for k,v in grids.items()}
                    for strategy,p in pts.items():
                        b=grid[p][0]; eb=grid[pts['equal']][0]; fb=grid[pts['fixed']][0]
                        cost.append({'variant':variant,'split':split,'source':obj['source'],'unit':name,
                              'ky':ky,'policy':strategy,'kz':p[1],'bytes':b,
                              'bytes_equal':eb,'bytes_fixed':fb})
                for packets in BUDGETS:
                    limit=packets*NET_PACKET_BYTES
                    selected={}
                    for method,pts in grids.items():
                        feasible=[p for p in pts if grid[p][0]<=limit]
                        selected[method]=max(feasible,key=lambda p:p[0]) if feasible else None
                    allfit=[p for p,(b,_) in grid.items() if b<=limit]
                    selected['oracle']=max(allfit,key=lambda p:(grid[p][1],-grid[p][0])) if allfit else None
                    row={'variant':variant,'split':split,'source':obj['source'],'unit':name,'packets':packets}
                    for strategy,p in selected.items():
                        row[strategy+'_psnr']=grid[p][1] if p else None
                        row[strategy+'_bytes']=grid[p][0] if p else None
                        row[strategy+'_ky']=p[0] if p else None
                        row[strategy+'_kz']=p[1] if p else None
                    frontier.append(row);budget_data[packets].append(row)
            for packets,rr in budget_data.items():
                support=[row for row in rr if all(row[s+'_psnr'] is not None for s in grids)]
                vals={}
                for strategy in ['equal','fixed','texture','trial_encode','oracle']:
                    vals[strategy]={'coverage':sum(r[strategy+'_psnr'] is not None for r in rr),
                        'mean_psnr':None if not support else float(np.mean([r[strategy+'_psnr'] for r in support])),
                        'd_vs_equal_db_src_ci':summarize_ci([(r['source'],r[strategy+'_psnr']-r['equal_psnr']) for r in support]),
                        'd_vs_fixed_db_src_ci':summarize_ci([(r['source'],r[strategy+'_psnr']-r['fixed_psnr']) for r in support])}
                res[packets]={'n':len(rr),'common_support':len(support),'policies':vals}
            cc=[r for r in cost if r['variant']==variant and r['split']==split]
            savings={}
            for ky in [8,16,32,64,96,192]:
                savings[ky]={}
                for method in grids:
                    rows=[c for c in cc if c['ky']==ky and c['policy']==method]
                    savings[ky][method]={
                        'pct_vs_equal':100*(1-sum(c['bytes'] for c in rows)/sum(c['bytes_equal'] for c in rows)),
                        'pct_vs_fixed':100*(1-sum(c['bytes'] for c in rows)/sum(c['bytes_fixed'] for c in rows)),
                        'mean_bytes':float(np.mean([c['bytes'] for c in rows]))}
            report[variant][split]={'units':len(objs),'curves':res,'same_reconstruction_savings':savings}
    for name,rows in [('policy_bytes.csv',cost),('policy_budget.csv',frontier)]:
        with (HOME/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader();writer.writerows(rows)
    (HOME/'metrics.json').write_text(json.dumps(report,indent=1))
    for variant in ['frozen','tuned']:
        with torch.inference_mode():
            codec=Codec(open_model(variant=='tuned'))
            ex=codec.unpack((HOME/(variant+'_example.bin')).read_bytes())
            pic=(ex[0].permute(1,2,0).clamp(0,1)*255).round().byte().cpu().numpy()
            Image.fromarray(pic).save(HOME/(variant+'_decoded.png'))
    print('RESULTS', HOME/'metrics.json',flush=True)
if __name__=='__main__': main()

