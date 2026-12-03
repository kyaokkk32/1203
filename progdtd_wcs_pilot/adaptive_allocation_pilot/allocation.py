"""Actual compact-cost path generation, shared context and fixed cumulative order."""
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'adaptive_local_hyperprior_pilot'
sys.path.insert(0,str(PREV))
from local_experiment import *
from hybrid_planner import rectangles
from hybrid_io import write_csv
HERE=Path(__file__).resolve().parent

def route(bank,rois,step,policy):
    base=(4,3);p=Planner(bank,dict(base=base,grid=4,step=step),rois)
    if not hasattr(bank,"allocation_context"):
        bank.allocation_context=ContextBank(bank,base)
    cb=bank.allocation_context
    cx,_=cb.context((0,0,cb.z.shape[-1],cb.z.shape[-2]),32)
    plan=Plan(bank.initial(*base)[0],[],[])
    depth=p.start.copy();snapshots=[];audit=[]
    raw=write_compact(plan);snapshots.append((raw,plan))
    while True:
        candidates=[];denied=0;terminal=0
        actions=[('G',-1)] if policy=='global' else [('L',i) for i in range(16)]
        if policy=='hybrid':actions=[('G',-1)]+actions
        for mode,tile in actions:
            for group in sorted(set([step,4])):
                target=min(p.cy,int(depth.min() if mode=='G' else depth[tile])+group)
                if mode=='G':
                    update=np.maximum(depth,target)
                    shapes=rectangles(depth.reshape(4,4),target,p.xs,p.ys)
                else:
                    update=depth.copy();update[tile]=target
                    shapes=[(int(depth[tile]),target,p.boxes[tile])]
                if not np.any(update>depth):terminal+=1;continue
                records=[]
                for a,b,box in shapes:
                    rec=Y(a,b,box,1,b'')
                    records.append(Y(a,b,box,1,cb.output(rec,cx)))
                trial=Plan(plan.base,[cx],plan.records+records)
                data=raw+write_batch([] if plan.records else [cx],records,*bank.sender.size,4)
                if len(data)>24*392:denied+=1;continue
                gain=p.utility_gain('hybrid_z' if policy=='hybrid' else 'spatial',depth,update)
                candidates.append((gain/(len(data)-len(raw)),data,trial,update))
        audit.append(dict(payload_B=len(raw),remaining_B=24*392-len(raw),feasible=len(candidates),denied=denied,terminal=terminal))
        if not candidates:break
        _,raw,plan,depth=max(candidates,key=lambda v:v[0]);snapshots.append((raw,plan))
    assert all(len(a[0])<len(b[0]) for a,b in zip(snapshots,snapshots[1:]))
    return snapshots,audit

@torch.inference_mode()
def main():
    args=argparse.ArgumentParser();args.add_argument('phase',choices=['smoke','val','test']);args.add_argument('--limit',type=int,default=600);args.add_argument('--offset',type=int,default=0);a=args.parse_args()
    setup();md=detector();codec=SpatialCodec(0)
    rows=cohort('smoke' if a.phase=='smoke' else a.phase)
    groups=[4,8,16,32] if a.phase=='smoke' else json.loads((HERE/'frozen.json').read_text())['groups']
    for j,row in enumerate(rows[a.offset:a.offset+a.limit]):
        dest=HERE/'cache'/a.phase/(str(row['image_id'])+'.json')
        if dest.exists():continue
        start=time.perf_counter();scene=Scene(row);source=fit(scene.original,256);rois,mask=roi_masks(scene,source);bank=Bank(codec,source)
        anchors=old_prog('val' if a.phase=='smoke' else a.phase,row['image_id'])
        states=[];audits=[];queries=[];images={};meta={}
        for group in groups:
            for policy in ['global','spatial','hybrid']:
                path,audit=route(bank,rois,group,policy)
                audits.append(dict(group=group,policy=policy,trace=audit))
                for cap in CAPS:
                    for match,limit in [('packet',cap*392),('matched',anchors[cap]['bytes'])]:
                        feasible=[q for q in path if len(q[0])<=limit]
                        if not feasible:continue
                        raw,plan=feasible[-1]
                        if raw not in images:
                            rx,dec=timed(parse_compact,codec,raw,bank.y)
                            im,syn=timed(lambda:to_image(codec.raw_reconstruct(rx.y,rx.rx.size)))
                            images[raw]=im;meta[raw]=(dec+syn,accounting(plan,raw,'compact'))
                        queries.append((raw,group,policy,cap,match,limit))
                if j==0:
                    d=HERE/'examples'/a.phase/str(row['image_id']);d.mkdir(parents=True,exist_ok=True)
                    (d/f'{policy}_{group}.payload').write_bytes(path[-1][0])
                    (d/f'{policy}_{group}.packets').write_bytes(packetize(path[-1][0]))
                    atomic(d/f'{policy}_{group}_prefix_lengths.json',[len(q[0]) for q in path])
        preds=detections(md,list(images.values()));measured={}
        for raw,pred in zip(images,preds):
            im=images[raw];measured[raw]={**digest_frame(scene,pred,source.size,im,source,0,meta[raw][0],len(raw)),**regional_quality(im,source,mask),**meta[raw][1]}
        elapsed=time.perf_counter()-start
        for raw,g,policy,cap,match,limit in queries:
            r={**measured[raw], 'group':g,'policy':policy,'cap':cap,'match':match,'budget_B':limit,'encode_search_and_detection_s':elapsed}
            assert r['bytes']<=limit and r['tp']+r['fn']==len(scene.boxes)
            states.append(r)
        atomic(dest,dict(id=str(row['image_id']),camera=row['location'],file=row['file_name'],states=states,audit=audits,total_s=elapsed))
        print(a.phase,j+1,'/',len(rows),'seconds',round(elapsed,2),flush=True)
if __name__=='__main__':main()
