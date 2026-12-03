"""Physical-byte sweeps, checkpoint racing and cached reference baselines."""
from collections import defaultdict
import json
import math
import random
import time

import torch

from conventional import plan as plan_conventional, best as best_conv, decode as conv_decode, HEADER
from shared import (CFG, SIDES, CAPS, PREFIXES, BYTES, PRIOR, HERE, EMPTY, MODELS, cohort, collect,
                    detector, setup, timed, fit, detections, digest_frame, packetize, write_csv)
from spcodec import SpatialCodec, FRAME, REC, unpacketize


def scout_rows():
    val=cohort('val')
    check={r['file_name'] for r in cohort('smoke')}
    rng=random.Random(CFG['seed'])
    return [r for group in ('empty','small','multi','night','ordinary')
            for r in rng.sample([x for x in val if x['group']==group and x['file_name'] not in check],5)]


def read_old(stage,split,image_id):
    p=PRIOR/'cache'/stage/split/f'{image_id}.json'
    return json.loads(p.read_text())['states'] if p.exists() else []


def old_full_options(split,row,side):
    cached={}
    for r in read_old('base',split,row['image_id']):
        if r['method']!='progdtd' or r['side']!=side:
            continue
        expected=FRAME.size+REC.size+r['y_bytes']+r['z_bytes']
        assert r['bytes']-expected==11
        cached[r['y'],r['z']]={**r,'bytes':expected,'packets':math.ceil(expected/BYTES),
                              'wire_bytes':400*math.ceil(expected/BYTES),'reused':1}
    return cached


def unserved(scene,frame,meta,enc=0):
    return digest_frame(scene,EMPTY,frame.size,None,frame,enc,0.,0,**meta)


def prog_frame(scene,row,frame,codec,split,caps,example):
    old=old_full_options(split,row,max(frame.size)) if codec.slot==0 else {}
    sender=None
    analyze=0.
    states={}
    max_bytes=max(caps)*BYTES
    for ny,nz in PREFIXES:
        if (ny,nz) in old:
            st=old[ny,nz]
            states[ny,nz]=(st['bytes'],None,st['encode_s'],st)
        else:
            if sender is None:
                sender,analyze=timed(codec.prepare,frame)
            data,enc=sender.base(ny,nz)
            states[ny,nz]=(len(data),data,enc+analyze,None)
    selections={cap:max((k for k,x in states.items() if x[0]<=cap*BYTES),default=None) for cap in caps}
    todo=[k for k in dict.fromkeys(selections.values()) if k is not None and states[k][3] is None]
    return dict(frame=frame,sender=sender,codec=codec,states=states,selections=selections,todo=todo,
                split=split,example=example)


def decode_prog_parts(batch,scene,md):
    images=[]
    meta=[]
    for i,item in enumerate(batch):
        codec,sender=item['codec'],item['sender']
        assert all(item['states'][k][0] <= max(item['selections'])*BYTES for k in item['todo'])
        for key in item['todo']:
            n,data,enc,_=item['states'][key]
            result,dec=timed(codec.parse,data,sender.rounded)
            im,_,_=result
            images.append(im)
            meta.append((i,key,dec))
    preds=detections(md,images)
    evals={}
    for (i,key,dec),im,pred in zip(meta,images,preds):
        frame=batch[i]['frame']
        n,data,enc,_=batch[i]['states'][key]
        evals[i,key]=digest_frame(scene,pred,im.size,im,frame,enc,dec,n,reused=0)
        if batch[i]['example'] and batch[i]['split']=='test' and max(frame.size)==256:
            slot=batch[i]['codec'].slot
            options=HERE/'examples'
            stem=f'test_progdtd_m{slot}_{key[0]}y{key[1]}z'
            (options/f'{stem}.packets').write_bytes(packetize(data))
    results=[]
    for i,item in enumerate(batch):
        frame=item['frame']
        for cap,key in item['selections'].items():
            attrs=dict(method='progdtd',model=int(item['codec'].slot),cap=cap,budget_B=cap*BYTES,
                       match='packets',side=max(frame.size),y=0 if key is None else key[0],
                       z=0 if key is None else key[1],pixels=frame.width*frame.height)
            search_s=sum(st[2] for st in item['states'].values())
            if key is None:
                r=unserved(scene,frame,{k:v for k,v in attrs.items() if k!='pixels'},search_s)
            else:
                a,b,c,old=item['states'][key]
                chosen=evals[i,key] if old is None else old
                r={**chosen,**attrs,'selected_encode_s':chosen['encode_s'],'encode_s':search_s}
            results.append(r)
    return results


def assignments(split,freeze=None):
    if split=='scout':
        return {s:{i:CAPS for i in range(len(MODELS))} for s in SIDES}
    spec=freeze['model_shortlist'] if split=='val' else freeze['prog']
    out=defaultdict(lambda:defaultdict(list))
    for s in SIDES:
        for cap in CAPS:
            items=spec[f'{s}:{cap}']
            slots=items if isinstance(items,list) else [items]
            for m in slots:
                out[s][m].append(cap)
    return out


def prog_worker(split,freeze=None):
    # Only the candidate model/size combinations frozen for this stage are loaded.
    plan=assignments(split,freeze)
    slots={slot for side in plan.values() for slot in side}
    codecs={slot:SpatialCodec(slot) for slot in slots}
    md=detector()
    def work(scene,row,example):
        batch=[]
        for side,candidates in plan.items():
            frame=fit(scene.original,side)
            for model,caps in candidates.items():
                batch.append(prog_frame(scene,row,frame,codecs[model],'val' if split=='scout' else split,caps,example))
        return decode_prog_parts(batch,scene,md)
    return work


def conventional_worker(split,freeze):
    md=detector()
    def work(scene,row,example):
        img_id=row['image_id']
        input_path=HERE/'cache'/'prog'/split/f'{img_id}.json'
        if split=='test':
            deadline=time.monotonic()+480
            while not input_path.exists() and time.monotonic()<deadline:
                time.sleep(2)
        prog=json.loads(input_path.read_text())['states']
        anchors={(r['side'],r['cap']):r['bytes'] for r in prog
                 if r['model']==freeze['prog'][f'{r["side"]}:{r["cap"]}']}
        routes={}
        variants={'jpeg':('jpeg',),'webp':('webp',),'hevc':('hevc_q','hevc_c')}
        for side in SIDES:
            for method,variants_ in variants.items():
                linked=[]
                for variant in variants_:
                    for cap in CAPS:
                        if split=='test':
                            selected=freeze['classical'][f'{method}:{cap}']
                            pside=freeze['prog_sides'][str(cap)]
                            if selected['variant']!=variant or side not in (256,pside,selected['side']):
                                continue
                        linked.append((variant,cap))
                if linked:
                    routes[method,side]=linked
        tasks={}
        queries=[]
        for (method,side),linked in routes.items():
            frame=fit(scene.original,side)
            options,_=plan_conventional(frame,method,[])
            for variant,cap in linked:
                subset=[o for o in options if o[0].startswith(variant[-1])] if method=='hevc' else options
                for match,budget in [('packets',cap*BYTES),('matched',anchors[side,cap])]:
                    best=best_conv(subset,budget,method)
                    search_s=sum(o[2] for o in subset)
                    key=None
                    if best:
                        key=method,side,best[0]
                        if key not in tasks:
                            im,dec=timed(conv_decode,best[1])
                            tasks[key]=(im,dec,frame,best[1],best[2])
                        if split=='test' and example and cap in (4,8) and match=='packets' and side==256:
                            tag=HERE/'examples'/f'test_{variant}_{cap}p'
                            (tag.with_suffix('.packets')).write_bytes(packetize(best[1]))
                            if method=='hevc':
                                tag.with_suffix('.hevc').write_bytes(best[1][HEADER.size:])
                            tasks[key][0].save(tag.with_suffix('.png'))
                    queries.append((method,variant,side,cap,match,budget,key,search_s,frame))
        preds=dict(zip(tasks,detections(md,[v[0] for v in tasks.values()])))
        results=[]
        computed={}
        for method,variant,side,cap,match,budget,key,enc,frame in queries:
            attrs=dict(method=method,variant=variant,side=side,cap=cap,match=match,budget_B=budget)
            if key is None:
                r=unserved(scene,frame,attrs,enc)
            else:
                im,dec,ref,data,individual=tasks[key]
                if key not in computed:
                    computed[key]=digest_frame(scene,preds[key],im.size,im,ref,individual,dec,len(data),level=key[2])
                r={**computed[key],**attrs,'encode_s':enc,'selected_encode_s':individual}
            results.append(r)
        return results
    return work


def legacy_roi(scene,row,split,freeze,prog_states):
    records=read_old('region',split,row['image_id'])
    assert records, row['file_name']
    ref=fit(scene.original,256)
    options=[r for r in records if r['method'] in ('base','roi') and r['served']]
    baseline={r['cap']:r for r in prog_states if r['side']==256 and r['model']==freeze['prog'][f'256:{r["cap"]}']}
    rows=[]
    for cap in CAPS:
        for match,budget in [('packets',cap*BYTES),('matched',baseline[cap]['bytes'])]:
            viable=[r for r in options if r['bytes']<=budget]
            # Approximate unsupported budget points by the best deployable archived action rank (no GT).
            pick=max(viable,key=lambda r:(r['region_records'],r['bytes'])) if viable else None
            attrs=dict(method='legacy_roi',cap=cap,match=match,budget_B=budget,side=256,pixels=ref.width*ref.height,reused=1)
            if pick is None:
                rows.append(unserved(scene,ref,{k:v for k,v in attrs.items() if k!='pixels'}))
            else:
                rows.append({**pick,**attrs,'quality_ref':'640px matched to legacy mosaic'})
    return rows


if __name__=='__main__':
    import sys
    with torch.inference_mode():
        setup()
        collect('model_scout','val',prog_worker('scout'),scout_rows())
