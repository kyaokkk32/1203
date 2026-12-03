"""Locked WCS recipe evaluated on camera-isolated CCT validation locations."""
import argparse,sys,json,time
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from allocation import *
from rank_cached import features
from PIL import Image
import baseline
baseline.old_full_options=lambda *a:{}
from shared import PREFIXES
from hybrid_io import OLD

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=87);a=p.parse_args()
    assert (H/'frozen_expanded_ranker.json').exists(),'freeze on 200 WCS val before external evaluation'
    weights=np.array(json.loads((H/'frozen_expanded_ranker.json').read_text())['weights'])
    setup();md=detector();slots={OLD['prog'][f'256:{cap}'] for cap in CAPS};codecs={s:SpatialCodec(s) for s in slots|{0}}
    rows=json.loads((H/'external_cct'/'frozen_external_manifest.json').read_text())
    for row in rows[a.offset:a.offset+a.limit]:
        dest=H/'cache'/'external'/(row['id']+'.json')
        if dest.exists():continue
        clock=time.perf_counter();s=Scene.__new__(Scene);s.row=row;s.original=Image.open(H/'external_cct'/'images'/row['file_name']).convert('RGB');s.native=s.original.size
        assert s.native==(row['width'],row['height'])
        s.boxes=[(x,y,x+w,y+h) for x,y,w,h in row['boxes']]
        s.small={i for i,(_,_,w,h) in enumerate(row['boxes']) if w*h/(row['width']*row['height'])<=.01}
        s.ref=detections(md,[s.original])[0];s.orig_hits=s.hits(s.ref,s.native)[0];s.missed=set(range(len(s.boxes)))-s.orig_hits;s.quality_ref=fit(s.original,640)
        source=fit(s.original,256);rois,mask=roi_masks(s,source)
        batches=[]
        for slot in sorted(slots):
            caps=[c for c in CAPS if OLD['prog'][f'256:{c}']==slot]
            batches.append(baseline.prog_frame(s,row,source,codecs[slot],'external',caps,False))
        global_states=baseline.decode_prog_parts(batches,s,md);anchors={r['cap']:r for r in global_states}
        pool=[{**r,'family':'global','candidate':f'global:{n}'} for n,r in enumerate(global_states)]
        bank=Bank(codecs[0],source);frames={};metas={};queries=[]
        for group in json.loads((H/'frozen.json').read_text())['groups']:
            for policy in ['global','spatial','hybrid']:
                path,audit=route(bank,rois,group,policy)
                for cap in CAPS:
                    for match,limit in [('packet',cap*392),('matched',anchors[cap]['bytes'])]:
                        feasible=[q for q in path if len(q[0])<=limit]
                        if not feasible:continue
                        raw,plan=feasible[-1]
                        if raw not in frames:
                            rx,dec=timed(parse_compact,codecs[0],raw,bank.y)
                            im,syn=timed(lambda:to_image(codecs[0].raw_reconstruct(rx.y,rx.rx.size)))
                            frames[raw]=im;metas[raw]=(dec+syn,accounting(plan,raw,'compact'))
                        queries.append((raw,group,policy,cap,match))
        preds=detections(md,list(frames.values()));measured={}
        for raw,pred in zip(frames,preds):
            im=frames[raw];dec,meta=metas[raw]
            measured[raw]={**digest_frame(s,pred,source.size,im,source,0,dec,len(raw)),**regional_quality(im,source,mask),**meta}
        for n,(raw,group,policy,cap,match) in enumerate(queries):
            pool.append({**measured[raw],'family':'compact','candidate':f'new:{n}','group':group,'policy':policy,'cap':cap,'match':match})
        states=[]
        for cap in CAPS:
            for match,limit in [('packet',cap*392),('matched',anchors[cap]['bytes'])]:
                feasible=[r for r in pool if r['bytes']<=limit]
                for method,fn in [('linear_sender',lambda r:float(features(r)@weights)),('sender_psnr',lambda r:r.get('psnr') or -1),('diagnostic_recall',lambda r:r['tp'])]:
                    chosen=max(feasible,key=fn)
                    states.append({**chosen,'cap':cap,'match':match,'selector':method,'budget_B':limit})
                states.append({**anchors[cap],'cap':cap,'match':match,'selector':'strong_global','budget_B':limit})
        atomic(dest,dict(id=row['id'],camera=row['location'],states=states,total_s=time.perf_counter()-clock))
        print('external',row['id'],round(time.perf_counter()-clock,2),flush=True)
if __name__=='__main__':main()
