"""Cohort-fixed entropy ablations and byte-constrained progressive system runs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import struct
import time

import numpy as np
import torch

from compact_codec import *
from hybrid_io import (cohort,Scene,fit,roi_masks,regional_quality,detections,detector,setup,atomic,
                       digest_frame,EMPTY,old_prog,HC,packetize,unpacketize)

CFG=json.loads((HERE/'local_config.json').read_text())
FROZEN=json.loads((HYBRID/'frozen_hybrid.json').read_text())['by_cap']
CAPS=CFG['caps']
FOCUS=CFG['focus']
CAPACITY=CFG['packet_B']-CFG['application_header_B']
MODES=('fixed','global','independent','adjacent','cross_group')
BASELINE='old_header_old_z'


def rec_id(mode,n=0,h=0):
    return f'{mode}:{n}:{h}'


def scan():
    return [('fixed',0,0)]+[(m,d,h) for m in MODES[1:] for d in CFG['z_extra']
                             for h in ([0] if m=='global' else CFG['z_halo'])]


def read(name):
    return json.loads((HERE/name).read_text())


def freeze(path,value):
    p=HERE/path
    if p.exists():
        assert json.loads(p.read_text())==value
    else:
        atomic(p,value)


def archive_state(row,split,cap=8,mode='packets'):
    path=HYBRID/'cache'/split/f'{row["image_id"]}.json'
    return next(r for r in json.loads(path.read_text())['states']
                if (r['method'],r['cap'],r['match'])==('hybrid_z',cap,mode))


def streams(plan,old,optimized):
    return {
        BASELINE:(plan,old,'old'),
        'compact_header_old_z':(plan,write_compact(plan),'compact'),
        'old_header_reused_z':(optimized,write_old(optimized,True),'old_shared'),
        'compact_header_reused_z':(optimized,write_compact(optimized),'compact')}


def snapshot(scene,codec,source):
    rois,mask=roi_masks(scene,source)
    spec=FROZEN['8']
    b=Bank(codec,source)
    p=Planner(b,spec,rois)
    base=tuple(spec['base'])
    old,_,_,_=p.choose('hybrid_z',8*CAPACITY)
    assert old is not None
    return b,base,ContextBank(b,base),legacy_plan(b,base,old),old,mask


def compare_old(archive,counts):
    pairs={'bytes':'payload_B','base_y_B':'base_y_B','base_z_B':'base_z_B','add_y_B':'enh_y_B',
           'add_z_B':'enh_z_B','records':'physical_records','header_B':'head_B','wire_bytes':'wire_B'}
    return all(archive[a]==counts[b] for a,b in pairs.items())


def fixed_state(scene,row,split,codec,phase,example):
    source=fit(scene.original,256)
    bank,base,ctx,(original,old),keys,mask=snapshot(scene,codec,source)
    rx,rr=parse_stream(codec,old,bank.y)
    y,depth,_=rx.state(rr)
    basis=accounting(original,old,'old')
    matching=compare_old(archive_state(row,split),basis)
    result=[]
    levels=scan() if phase=='smoke' else [tuple(v) for v in read('scan_shortlist.json')]
    if phase=='fixed_test':
        levels=[tuple(read('frozen_local.json')['recipe'])]
    optimized={}
    for mode,n,h in levels:
        opts,seconds=timed(ctx.optimize,original,mode,n,h)
        data=write_compact(opts)
        decoded=parse_compact(codec,data,bank.y)
        assert torch.equal(decoded.y,y) and np.array_equal(decoded.depth,depth)
        key=rec_id(mode,n,h)
        optimized[key]=opts,seconds
        rs=accounting(opts,data,'compact')
        old_format=write_old(opts,True)
        legacy_metrics=accounting(opts,old_format,'old_shared')
        result.append(dict(group='scan',recipe=key,mode=mode,extra_z=n,halo=h,
                           **rs,encode_s=seconds,old_shared_payload_B=len(old_format),
                           old_shared_head_B=legacy_metrics['head_B'],
                           relative_saving=1-len(data)/len(old),same_final_y=1))
    # Factorial: same exact new CDF assignment with either real serialized header.
    if phase=='fixed_test':
        recipe=rec_id(*read('frozen_local.json')['recipe'])
    else:
        recipe=min(result,key=lambda r:r['payload_B'])['recipe']
    choice,enc=optimized[recipe]
    factorial=streams(original,old,choice)
    for name,(p,stream,encoding) in factorial.items():
        t=time.perf_counter()
        if encoding=='old':
            check_y,check_depth,_=rx.state(rr)
        else:
            replay=parse_compact(codec,stream,bank.y) if encoding=='compact' else parse_old_shared(codec,stream,bank.y)
            check_y,check_depth=replay.y,replay.depth
        assert torch.equal(check_y,y) and np.array_equal(check_depth,depth),name
        result.append(dict(group='factorial',recipe=recipe,mode=name,**accounting(p,stream,encoding),
                           same_final_y=1,decode_s=time.perf_counter()-t,
                           relative_saving=1-len(stream)/len(old)))
        if example:
            prefix=HERE/'examples'/f'{phase}_{name}'
            prefix.with_suffix('.packets').write_bytes(packetize(stream))
            prefix.with_suffix('.payload').write_bytes(stream)
            to_image(codec.raw_reconstruct(y,source.size)).save(prefix.with_suffix('.png'))
    if phase=='smoke':
        # Verify a real append, not a recode of all earlier records.
        cut=max(1,len(choice.records)//2)
        first=Plan(choice.base,choice.contexts,choice.records[:cut])
        prefix=write_compact(first)
        _,w,h,*_=decode_legacy_fields(first.base)
        rest=write_batch([],choice.records[cut:],w,h,4)
        left=parse_compact(codec,prefix,bank.y)
        combined=prefix+rest
        final=parse_compact(codec,combined,bank.y)
        assert torch.equal(final.y,y) and np.array_equal(final.depth,depth)
        active=torch.arange(y.shape[1])[None,:,None,None]<torch.from_numpy(left.depth[None,None].astype(np.int32))
        assert torch.equal(left.y[active],final.y[active])
        # Test duplicate y, missing context, and truncation rejection.
        duplicate=combined+write_batch([],choice.records[:1],w,h,4)
        wrong=Y(choice.records[0].first,choice.records[0].stop,choice.records[0].box,999,choice.records[0].raw)
        missing=prefix+write_batch([],[wrong],w,h,4)
        for invalid in (duplicate,missing,combined[:-1]):
            try:
                parse_compact(codec,invalid,bank.y)
            except (AssertionError,struct.error):
                pass
            else:
                raise AssertionError('invalid byte stream or dependency was accepted')
        if example:
            (HERE/'examples'/'smoke_append_prefix.packets').write_bytes(packetize(prefix))
            (HERE/'examples'/'smoke_append_complete.packets').write_bytes(packetize(combined))
            (HERE/'examples'/'smoke_append_prefix.payload').write_bytes(prefix)
            (HERE/'examples'/'smoke_append_complete.payload').write_bytes(combined)
    # Save the 8-packet archive replay for the candidate pool, with exact component checks.
    return dict(id=str(row['image_id']),file=row['file_name'],camera=row['location'],historical_exact=int(matching),
                historical=archive_state(row,split),old=old.hex(),original=basis,values=result)


def select_scan(phase):
    root=HERE/'cache'/phase
    files=sorted(root.glob('*.json'))
    expected=20 if phase=='smoke' else 200
    assert len(files)==expected
    grouped=defaultdict(list)
    for p in files:
        row=json.loads(p.read_text())
        for v in row['values']:
            if v['group']=='scan':
                grouped[v['recipe']].append(v['payload_B'])
    assert all(len(v)==expected for v in grouped.values())
    order=sorted(grouped,key=lambda k:sum(grouped[k]))
    convert=lambda k:(k.split(':')[0],*map(int,k.split(':')[1:]))
    if phase=='smoke':
        # Keep two candidates per structural mode and the unchanged fixed z control.
        finalists=[]
        for m in MODES:
            finalists.extend([convert(k) for k in order if k.startswith(m+':')][:2])
        freeze('scan_shortlist.json',[list(x) for x in finalists])
    else:
        shared=[k for k in order if k.split(':')[0]!='independent']
        recipe=convert(shared[0])
        freeze('frozen_local.json',dict(recipe=list(recipe),reference='original 8-packet mixed y states',
                                       validation_images=200,caps=CAPS,slack=CFG['candidate_slack_fraction']))
        print('validated recipe',recipe,'mean bytes',sum(grouped[shared[0]])/expected,flush=True)


def plan_from_raw(codec,raw):
    off=FRAME.size+REC.size+sum(REC.unpack_from(raw,FRAME.size)[-2:])
    base=raw[:off]
    _,_,_,_,_,_,_,bounds=decode_legacy_fields(base)
    zh,zw=bounds[3]//4,bounds[2]//4
    contexts=[]; records=[]
    while off<len(raw):
        k,dep,s,e,a,b,c,d,nz,zl,yl=REC.unpack_from(raw,off)
        off+=REC.size
        assert dep==0
        z,y=raw[off:off+zl],raw[off+zl:off+zl+yl]
        box=(a,b,c,d)
        if zl:
            contexts.append(Context(nz,spans(codec,k,box,zh,zw),z))
        records.append(Y(s,e,box,len(contexts) if zl else 0,y))
        off+=zl+yl
    assert off==len(raw)
    return Plan(base,contexts,records)


def route_weight(planner,records):
    depth=planner.start.copy()
    value=0.
    yield value
    for r in records:
        d=depth.copy()
        x0,y0,x1,y1=r.box
        for i,(a,b,c,e) in enumerate(planner.boxes):
            if x0<=a<c<=x1 and y0<=b<e<=y1:
                assert d[i]==r.first
                d[i]=r.stop
        assert np.any(d>depth)
        value+=planner.utility_gain('hybrid_z',depth,d)
        depth=d
        yield value


def rebind(bank,base,old):
    # Use the archived action roster; build the actual data from the current
    # integer y/z again so near-rounding GPU differences cannot mix two sources.
    ctx=ContextBank(bank,base)
    contexts=[ctx.context(c.box,c.stop-base[1])[0] for c in old.contexts]
    records=[]
    for r in old.records:
        cx=contexts[r.context-1] if r.context else None
        records.append(Y(r.first,r.stop,r.box,r.context,ctx.output(r,cx)))
    return Plan(bank.initial(*base)[0],contexts,records)


def pool_options(bank,planner,paths,recipe):
    contexts=ContextBank(bank,planner.base)
    cached={}
    options=defaultdict(list)
    for original in paths:
        identity=tuple((r.first,r.stop,r.box,r.context,r.raw) for r in original.records),tuple(original.contexts)
        if identity in cached:
            continue
        cached[identity]=True
        clock=time.perf_counter()
        adaptive=contexts.optimize(original,*recipe)
        trial_time=time.perf_counter()-clock
        weights=list(route_weight(planner,original.records))
        for method,plan in [('compact_legacy',original),('compact_reuse',adaptive)]:
            for n,value in enumerate(weights):
                candidate=trim(plan,n)
                data=write_compact(candidate)
                options[method].append((value,-len(data),data,candidate,trial_time))
    for rs in options.values():
        rs.sort(key=lambda x:x[:2],reverse=True)
    return options


def system(scene,row,split,codecs,md,example):
    source=fit(scene.original,256)
    rois,mask=roi_masks(scene,source)
    anchors=old_prog(split,row['image_id'])
    recipe=tuple(read('frozen_local.json')['recipe'])
    old_path=read(f'cache/fixed_{"val" if split=="val" else "test"}/{row["image_id"]}.json')['old']
    groups=defaultdict(list)
    for cap in CAPS:
        s=FROZEN[str(cap)]
        groups[(s['model'],tuple(s['base']))].append(cap)
    tasks={}; plan_info={}; queries=[]
    for (slot,base),caps in groups.items():
        clock=time.perf_counter()
        b=Bank(codecs[slot],source)
        p=Planner(b,FROZEN[str(caps[0])],rois)
        paths=[]
        encode_time=0.
        for cap in caps:
            limit=cap*CAPACITY
            for policy,budget in (('hybrid_z',int(limit*(1+CFG['candidate_slack_fraction']))),('global',int(limit*1.06))):
                keys,_,_,seconds=p.choose(policy,budget)
                encode_time+=seconds
                if keys is not None:
                    paths.append(legacy_plan(b,base,keys)[0])
        if slot==FROZEN['8']['model'] and base==tuple(FROZEN['8']['base']):
            archived=plan_from_raw(codecs[slot],bytes.fromhex(old_path))
            paths.append(rebind(b,base,archived))
        if not paths:
            initial,_=b.initial(*base)
            paths=[Plan(initial,[],[])]
        pool,opt_s=timed(pool_options,b,p,paths,recipe)
        encoder_wall=time.perf_counter()-clock
        for cap in caps:
            for track,limit in [('packet',cap*CAPACITY),('matched',anchors[cap]['bytes'])]:
                for method,candidates in pool.items():
                    choice=next((q for q in candidates if -q[1]<=limit),None)
                    key=None
                    if choice:
                        value,__,raw,plan,_=choice
                        key=slot,raw
                        if key not in plan_info:
                            rx,dec=timed(parse_compact,b.codec,raw,b.y)
                            signature=(slot,rx.depth.tobytes())
                            if signature not in tasks:
                                image,syn=timed(lambda:to_image(b.codec.raw_reconstruct(rx.y,rx.rx.size)))
                                tasks[signature]=image,syn
                            plan_info[key]=(signature,dec,accounting(plan,raw,'compact'))
                        if example and split=='test' and cap==8 and track=='packet':
                            dest=HERE/'examples'/f'test_8p_{method}'
                            dest.with_suffix('.payload').write_bytes(raw)
                            dest.with_suffix('.packets').write_bytes(packetize(raw))
                            tasks[plan_info[key][0]][0].save(dest.with_suffix('.png'))
                    queries.append((key,cap,track,limit,method,encoder_wall))
    preds=dict(zip(tasks,detections(md,[v[0] for v in tasks.values()])))
    measured={}
    states=[]
    for key,cap,track,limit,method,enc in queries:
        opts=dict(method=method,match=track,cap=cap,budget_B=limit,side=max(source.size))
        if key is None:
            r=digest_frame(scene,EMPTY,source.size,None,source,enc,0.,0,**opts)
        else:
            sig,dec,meta=plan_info[key]
            im,syn=tasks[sig]
            if sig not in measured:
                tmp=digest_frame(scene,preds[sig],source.size,im,source,0.,0.,1)
                measured[sig]={**tmp,**regional_quality(im,source,mask)}
            B=meta['payload_B']
            r={**measured[sig],**opts,**meta,'bytes':B,'wire_bytes':meta['wire_B'],
               'encode_s':enc,'decode_s':dec+syn}
        assert r['bytes']<=limit and r['tp']+r['fn']==len(scene.boxes)
        states.append(r)
    assert len(states)==4*len(CAPS),len(states)
    return dict(id=str(row['image_id']),file=row['file_name'],camera=row['location'],
                n_gt=len(scene.boxes),n_natural=len(scene.missed),states=states)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=600)
    a=p.parse_args()
    phase=a.phase
    setup()
    if phase=='explore':
        md=detector()
        codecs={slot:SpatialCodec(slot) for slot in {0,*(v['model'] for v in FROZEN.values())}}
        rows=cohort('test')
        example=next(r['image_id'] for r in rows if r['group']=='small')
        active=rows[a.offset:a.offset+a.limit]
        print('exploratory test shard',a.offset,len(active),flush=True)
        for j,row in enumerate(active,1):
            name=f'{row["image_id"]}.json'
            pf=HERE/'cache'/'fixed_test'/name
            ps=HERE/'cache'/'system_test'/name
            if pf.exists() and ps.exists():
                continue
            scene=Scene(row)
            visual=row['image_id']==example
            if not pf.exists():
                atomic(pf,fixed_state(scene,row,'test',codecs[0],'fixed_test',visual))
            if not ps.exists():
                atomic(ps,system(scene,row,'test',codecs,md,visual))
            if j%10==0 or j==len(active):
                print(j,'/',len(active),flush=True)
        return
    if phase in ('select-smoke','select-val'):
        return select_scan('smoke' if phase=='select-smoke' else 'fixed_val')
    split='test' if phase.endswith('test') else 'val'
    rows=cohort('smoke' if phase=='smoke' else split)
    example=next(r['image_id'] for r in rows if r['group']=='small')
    codes={0:SpatialCodec(0)}
    md=None
    if phase.startswith('system'):
        for s in set(v['model'] for v in FROZEN.values())-{0}:
            codes[s]=SpatialCodec(s)
        md=detector()
    root=HERE/'cache'/phase
    pending=[r for r in rows[a.offset:a.offset+a.limit] if not (root/f'{r["image_id"]}.json').exists()]
    print(phase,'pending',len(pending),flush=True)
    for i,r in enumerate(pending,1):
        s=Scene(r)
        if phase.startswith('system'):
            value=system(s,r,split,codes,md,r['image_id']==example)
        else:
            value=fixed_state(s,r,split,codes[0],phase,r['image_id']==example)
        atomic(root/f'{r["image_id"]}.json',value)
        if i%10==0 or i==len(pending):
            print(i,'/',len(pending),flush=True)

if __name__=='__main__':
    main()
