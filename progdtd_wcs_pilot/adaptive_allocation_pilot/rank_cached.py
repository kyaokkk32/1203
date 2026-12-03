"""Camera-held-out validation of a sender-only linear candidate scorer."""
from audit import *
import numpy as np

def features(r):
    # Discard TP/FP labels in outcomes. Only detector confidence scores enter features.
    scores=[x[0] for x in r.get('outcomes',[])]
    return np.array([1,(r.get('psnr') or 0)/40,r.get('ssim') or 0,r['bytes']/9408,
       sum(scores),max(scores,default=0),sum(s>=.2 for s in scores),sum(s>=.5 for s in scores),
       float(r['family']=='global'),float(r['family']=='compact')])

def run():
    import sys
    sys.path.insert(0,str(ROOT/'hybrid_spatial_channel_pilot'))
    from hybrid_io import cohort,old_prog
    datasets={}
    for split in ['val','test']:
        datasets[split]=[(row,candidate_pool(split,str(row['image_id']))) for row in cohort(split)]
    X=[];y=[];folds=[]
    import hashlib
    for row,pool in datasets['val']:
        fold=int(hashlib.sha256(str(row['location']).encode()).hexdigest()[:8],16)%5
        for r in pool:
            assert 'oracle' not in str(r.get('method','')).lower()
            X.append(features(r));y.append(r['tp']);folds.append(fold)
    X=np.array(X);y=np.array(y);folds=np.array(folds)
    scores={};models={}
    for alpha in [1,10,100,1000]:
        oof={}
        for f in range(5):
            keep=folds!=f
            w=np.linalg.solve(X[keep].T@X[keep]+alpha*np.eye(X.shape[1]),X[keep].T@y[keep])
            oof[f]=w
        total=0
        for row,pool in datasets['val']:
            f=int(hashlib.sha256(str(row['location']).encode()).hexdigest()[:8],16)%5
            anchors=old_prog('val',row['image_id'])
            for cap in [2,4,6,8]:
                feasible=[r for r in pool if r['bytes']<=anchors[cap]['bytes']]
                chosen=max(feasible,key=lambda r:float(features(r)@oof[f]));total+=chosen['tp']
        scores[alpha]=total
    alpha=max(scores,key=scores.get);w=np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@y)
    frozen=dict(alpha=alpha,weights=w.tolist(),validation_oof_tp=scores,features='bias, psnr/40,ssim,bytes/9408,sum_conf,max_conf,count_0.2,count_0.5,is_global,is_compact',training='validation cameras, fivefold OOF alpha selection; GT used for fitting only',candidate_set='historical measured 256px states; new compact paths excluded')
    p=HERE/'frozen_ranker.json'
    if p.exists():assert load(p)==json.loads(json.dumps(frozen))
    else:p.write_text(json.dumps(frozen,indent=2))
    out=[]
    for split,entries in datasets.items():
        for row,pool in entries:
            anchors=old_prog(split,row['image_id'])
            for cap in CAPS:
                for match,limit in [('packet',cap*392),('matched',anchors[cap]['bytes'])]:
                    feasible=[r for r in pool if r['bytes']<=limit]
                    for method,fn in [('linear_sender',lambda r:float(features(r)@w)),('confidence_rule',lambda r:sum(s for s,_ in r.get('outcomes',[])))]:
                        r=max(feasible,key=fn)
                        out.append({**{k:v for k,v in r.items() if not isinstance(v,(list,dict))},'split':split,'image_id':row['image_id'],'camera':row['location'],'cap':cap,'match':match,'selector':method,'budget_B':limit})
    save('ranker_selected.csv',out)
    print('ranker frozen alpha',alpha,'OOF scores',scores)
if __name__=='__main__':run()
