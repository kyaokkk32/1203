"""Twenty-image validation, balanced checkpoint racing, and frozen WCS inference."""
from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from hybrid_io import *
from hybrid_planner import Bank, Planner

POLICIES=('global','spatial','roi','hybrid','hybrid_z','oracle_gt')
SCOUT=HC['scout_caps']


def fractional():
    # Every slot sees all 2×4 grid/group pairs and each base twice. Base assignment
    # is rotated between checkpoints so grid, group and prefix are not aliased globally.
    out=[]
    for slot in HC['model_slots']:
        for gi,grid in enumerate(HC['grids']):
            for pi,step in enumerate(HC['groups']):
                base=HC['bases'][(pi+gi+slot)%len(HC['bases'])]
                out.append(dict(model=slot,side=HC['side'],grid=grid,step=step,base=base))
    return out


def spec_id(s):
    return f"{s['model']}:{s['grid']}:{s['step']}:{s['base'][0]}:{s['base'][1]}"


def scout_rows():
    check={x['image_id'] for x in cohort('smoke')}
    rng=random.Random(HC['seed'])
    val=[r for r in cohort('val') if r['image_id'] not in check]
    return [r for g in ('empty','small','multi','night','ordinary')
            for r in rng.sample([x for x in val if x['group']==g],4)]


def pick_tile(planner):
    return int(np.argmax(planner.roi)) if planner.roi.max()>0 else len(planner.boxes)//2+planner.n//2


def count_sizes(base,records):
    bz,by=REC.unpack_from(base,FRAME.size)[-2:]
    rz=ry=0
    for r in records:
        zz,yy=REC.unpack_from(r)[-2:]
        rz+=zz
        ry+=yy
    overhead=FRAME.size+REC.size*(1+len(records))
    assert len(base)+sum(map(len,records))==bz+by+rz+ry+overhead
    return dict(y_B=by+ry,z_B=bz+rz,header_B=overhead,base_y_B=by,base_z_B=bz,
                add_y_B=ry,add_z_B=rz,records=1+len(records))


def z_ablation(planner,example=False,label=''):
    bank,base=planner.bank,planner.base
    tile=pick_tile(planner)
    s=base[0]
    e=min(bank.y.size(1),s+planner.step)
    b=planner.boxes[tile]
    x0,y0,x1,y1=b
    target=bank.y[:,s:e,y0:y1,x0:x1].contiguous()
    raw_base,_=bank.initial(*base)
    target_hash=hashlib.sha256(target.numpy().tobytes()).hexdigest() if example else ''
    rx=Receiver(bank.codec,raw_base,bank.y)
    outputs=[]
    baseline=None
    values=[('fixed_base_z',1,0),('local_z8',2,8),('global_z8',3,8),
            ('global_full_z',3,bank.sender.z.shape[1]-base[1])]
    for name,kind,dz in values:
        record,_=bank.record(base[1],(s,e,b,kind,dz))
        _,actual,_=rx.decode(record)
        assert torch.equal(actual,target)
        _,_,_,_,_,_,_,_,nz,zz,yy=REC.unpack_from(record)
        if baseline is None:
            baseline=(yy,len(record))
        outputs.append(dict(mode=name,new_y_B=yy,new_z_B=zz,new_header_B=REC.size,
                            record_B=len(record),stream_B=len(raw_base)+len(record),
                            base_B=len(raw_base),delta_y_B=yy-baseline[0],delta_record_B=len(record)-baseline[1],
                            new_y_symbols=target.numel(),y_sha256=target_hash,
                            xyxy=list(b),first=s,stop=e,model=bank.codec.slot,z_stop=nz))
        if example:
            im,depth,_=rx.image([record])
            write_example(f'{label}_ablation_{name}',raw_base+record,im)
    return outputs


def check_mix(scene,codec,source,grid,step,example):
    rois,mask=roi_masks(scene,source)
    spec=dict(model=codec.slot,side=source.width,grid=grid,step=step,base=[4,3])
    bank=Bank(codec,source)
    p=Planner(bank,spec,rois)
    start=p.start.copy()
    a=p.action('L',start,pick_tile(p),2*step,False)
    b=p.action('G',a[3],-1,step,False)
    c=p.action('L',b[3],(pick_tile(p)+1)%len(start),step,True)
    sequence=a[0]+b[0]+c[0]
    raw,records=bank.stream(p.base,sequence)
    first_len=len(a[0])
    with_first=raw+b''.join(records[:first_len])
    full=raw+b''.join(records)
    assert full.startswith(with_first)
    rx,rr=parse_stream(codec,unpacketize(packetize(full)),bank.y)
    y,depth,_=rx.state(rr)
    _,before,_=rx.state(rr[:first_len])
    assert np.all(depth>=before)
    y0,_,_=rx.state(rr[:first_len])
    present=torch.tensor(before[None,None])>torch.arange(y.size(1))[None,:,None,None]
    assert torch.equal(y0[present],y[present])
    # A maliciously duplicated local record must be refused by the receiver.
    try:
        rx.state([*rr,rr[0]])
    except AssertionError as er:
        assert 'duplicate' in str(er)
    else:
        raise AssertionError('duplicate y record was accepted')
    frame,_,_=rx.image(rr)
    orig=source
    info=count_sizes(raw,records)
    info.update(grid=grid,group=step,actions='local>global>local',bytes=len(full),
                global_records_after_local=len(b[0]),**quality(frame,orig),**regional_quality(frame,orig,mask))
    if example and grid==4 and step==8:
        write_example('smoke_base',raw,Receiver(codec,raw).image([])[0])
        write_example('smoke_local',with_first,rx.image(rr[:first_len])[0])
        write_example('smoke_local_then_global',raw+b''.join(records[:first_len+len(b[0])]),
                      rx.image(rr[:first_len+len(b[0])])[0])
        write_example('smoke_local_global_local',full,frame)
        source.save(HERE/'examples/smoke_source.png')
        np.save(HERE/'examples/smoke_final_depth.npy',depth)
        np.save(HERE/'examples/smoke_first_depth.npy',before)
    return info,z_ablation(p,example and grid==4 and step==8,'smoke')


def predictions_group(md,tasks):
    # Depth and model fix every decoded y symbol after receiver verification.
    aliases={k:(k[0],v[1].tobytes()) for k,v in tasks.items()}
    unique={aliases[k]:v[0] for k,v in tasks.items()}
    pred=dict(zip(unique,detections(md,list(unique.values()))))
    return {k:pred[v] for k,v in aliases.items()}


def run_sample(row,phase,split,specs,codecs,md,visual=False,cap_to_id=None):
    scene=Scene(row)
    source=fit(scene.original,HC['side'])
    if phase=='smoke':
        rows=[]; ablation=[]
        for grid in HC['grids']:
            for group in HC['groups']:
                st,ab=check_mix(scene,codecs[0],source,grid,group,visual)
                rows.append(st)
                ablation.extend(dict(grid=grid,group=group,**r) for r in ab)
        return dict(file=row['file_name'],camera=row['location'],smoke=rows,ablation=ablation)
    rois,mask=roi_masks(scene,source)
    gt=[(2 if i in scene.missed else 1,
         tuple(v*(source.width/row['width'] if k%2==0 else source.height/row['height']) for k,v in enumerate(b)))
        for i,b in enumerate(scene.boxes)]
    anchors=old_prog(split,row['image_id'])
    if phase=='scout':
        budgets=SCOUT
        modes=('matched',)
        policies=('hybrid_z',)
    elif phase in ('race','race_extra'):
        budgets=FOCUS
        modes=('matched',)
        policies=('global','hybrid_z')
    else:
        budgets=CAPS
        modes=('packets','matched')
        policies=POLICIES
    tasks={}
    queries=[]
    banks={}
    ab=[]
    for spec in specs:
        slot=spec['model']
        if slot not in banks:
            banks[slot]=Bank(codecs[slot],source)
        bank=banks[slot]
        p=Planner(bank,spec,rois,gt)
        identity=spec_id(spec)
        active_caps=budgets if cap_to_id is None else [c for c in budgets if cap_to_id[str(c)]==identity]
        if phase in ('val','test') and 8 in active_caps:
            ab=z_ablation(p,visual and phase=='test','test')
        for cap in active_caps:
            for mode in modes:
                limit=cap*BYTES if mode=='packets' else anchors[cap]['bytes']
                for method in policies:
                    keys,actions,base_bytes,enc=p.choose(method,limit)
                    opts=dict(method=method,spec=identity,model=slot,grid=spec['grid'],step=spec['step'],
                              base_y=spec['base'][0],base_z=spec['base'][1],cap=cap,match=mode,
                              budget_B=limit,base_B=base_bytes,side=max(source.size),
                              global_actions=actions.count('G'),local_actions=actions.count('L'),
                              local_z_records=sum(k[3]==2 for k in keys) if keys else 0,
                              roi_pixel_fraction=float(mask.mean()))
                    candidate=None
                    if keys is not None:
                        candidate=slot,p.base,keys
                        if candidate not in tasks:
                            im,depth,dec,initial,recs=bank.image(p.base,keys)
                            tasks[candidate]=(im,depth,dec,initial,recs)
                        if visual and phase=='test' and cap==8 and mode=='packets':
                            im,depth,_,base_raw,recs=tasks[candidate]
                            write_example(f'test_8p_{method}',base_raw+b''.join(recs),im)
                            np.save(HERE/'examples'/f'test_8p_{method}_depth.npy',depth)
                    queries.append((candidate,enc,opts))
    preds=predictions_group(md,tasks)
    measured={}
    states=[]
    for k,enc,metadata in queries:
        if k is None:
            r=digest_frame(scene,EMPTY,source.size,None,source,enc,0.,0,**metadata)
        else:
            if k not in measured:
                im,depth,dec,raw,recs=tasks[k]
                size=len(raw)+sum(map(len,recs))
                stats=count_sizes(raw,recs)
                base=digest_frame(scene,preds[k],source.size,im,source,0.,dec,size,mean_y_depth=float(depth.mean()))
                if phase in ('val','test'):
                    base.update(regional_quality(im,source,mask))
                measured[k]={**base,**stats}
            r={**measured[k],**metadata,'encode_s':enc}
        assert r['bytes']<=r['budget_B'] and r['tp']+r['fn']==len(scene.boxes)
        assert r['tp']==r['natural_recovered']+r['original_retained']
        states.append(r)
    if visual and phase=='test':
        source.save(HERE/'examples/test_source_256.png')
    return dict(file=row['file_name'],camera=row['location'],group=row['group'],
                n_gt=len(scene.boxes),n_natural=len(scene.missed),states=states,ablation=ab)


def read_json(name):
    return json.loads((HERE/name).read_text())


def save_once(name,x):
    dst=HERE/name
    if dst.exists():
        assert json.loads(dst.read_text())==x
    else:
        atomic(dst,x)


def run_phase(phase,offset=0,limit=1000):
    split='test' if phase=='test' else 'val'
    cap_to_id=None
    if phase=='smoke':
        rows=cohort('smoke')
        specs=[dict(model=0)]
    elif phase=='scout':
        rows=scout_rows()
        specs=fractional()
    elif phase in ('race','race_extra'):
        rows=cohort('val')
        specs=read_json('shortlist_extra.json' if phase=='race_extra' else 'shortlist.json')
        if not specs:
            return
    else:
        rows=cohort(split)
        freeze=read_json('frozen_hybrid.json')
        by_cap=freeze['by_cap']
        cap_to_id={c:spec_id(v) for c,v in by_cap.items()}
        specs=list({spec_id(x):x for x in by_cap.values()}.values())
    active=rows[offset:offset+limit]
    codecs={}
    setup()
    md=None if phase=='smoke' else detector()
    for s in specs:
        if s['model'] not in codecs:
            codecs[s['model']]=SpatialCodec(s['model'])
    root=HERE/'cache'/phase
    pending=[r for r in active if not (root/f'{r["image_id"]}.json').is_file()]
    print(phase,'read',len(active),'pending',len(pending),'specs',len(specs),flush=True)
    first_visual=next(r['image_id'] for r in rows if r['group']=='small')
    for i,r in enumerate(pending,1):
        out=run_sample(r,phase,split,specs,codecs,md,r['image_id']==first_visual,cap_to_id)
        atomic(root/f'{r["image_id"]}.json',out)
        if i%10==0 or i==len(pending):
            print(phase,i,'/',len(pending),flush=True)


def selection(phase):
    dataset=scout_rows() if phase=='scout' else cohort('val')
    root=HERE/'cache'/phase
    grouped=defaultdict(list)
    extra=phase=='race' and bool(read_json('shortlist_extra.json'))
    if extra:
        expected=[HERE/'cache'/'race_extra'/f'{r["image_id"]}.json' for r in dataset]
        deadline=time.monotonic()+360
        while not all(p.exists() for p in expected) and time.monotonic()<deadline:
            time.sleep(3)
        assert all(p.exists() for p in expected),'incomplete validation finalists'
    for r in dataset:
        paths=[root/f'{r["image_id"]}.json']
        if extra:
            paths.append(HERE/'cache'/'race_extra'/f'{r["image_id"]}.json')
        for path in paths:
            for st in json.loads(path.read_text())['states']:
                if st['method']=='hybrid_z':
                    grouped[st['spec']].append(st)
    target=SCOUT if phase=='scout' else FOCUS
    by_id={spec_id(x):x for x in fractional()}
    def score(rows):
        assert len(rows) in (len(dataset),len(dataset)*len(target))
        tp=sum(r['tp'] for r in rows)
        return (tp/sum(r['n_gt'] for r in rows),tp/max(1,tp+sum(r['fp'] for r in rows)),
                sum(r['served'] for r in rows),-sum(r['bytes'] for r in rows))
    ordered=sorted(grouped,key=lambda k:score(grouped[k]),reverse=True)
    write_csv(f'{phase}_scores.csv',[dict(spec=k,**by_id[k],recall=score(grouped[k])[0],precision=score(grouped[k])[1],
                                          served_states=score(grouped[k])[2],mean_B=-score(grouped[k])[3]/len(grouped[k]),
                                          images=len(dataset)) for k in ordered])
    def per_cap(k,c):
        return score([r for r in grouped[k] if r['cap']==c])
    if phase=='scout':
        main=ordered[:HC['screening_finalists']]
        save_once('shortlist.json',[by_id[k] for k in main])
        extra=[max(ordered,key=lambda k:per_cap(k,c)) for c in SCOUT]
        extra.append(max((k for k in ordered if by_id[k]['base'][0]==4),key=lambda k:per_cap(k,4)))
        save_once('shortlist_extra.json',[by_id[k] for k in dict.fromkeys(extra) if k not in main])
    else:
        choices={str(c):by_id[max(ordered,key=lambda k:per_cap(k,c))] for c in FOCUS}
        for c in CAPS:
            choices.setdefault(str(c),choices['8'])
        save_once('frozen_hybrid.json',dict(spec=choices['8'],by_cap=choices,
                                           criterion='matched cached strong ProgDTD recall per validation budget',
                                           scout_images=20,validation_images=200,test_images=600))
        print('selected', {c:spec_id(v) for c,v in choices.items()},flush=True)


@torch.inference_mode()
def main():
    phase=sys.argv[1]
    if phase in ('select-scout','select-race'):
        selection(phase.split('-')[1])
    else:
        run_phase(phase,*map(int,sys.argv[2:]))
if __name__=='__main__':
    main()
