"""Explicit validation checkpoints and resumable, frozen test shards."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from shared import CFG, CAPS, SIDES, HERE, MODELS, Scene, atomic, collect, cohort, detector, load, setup
from spcodec import SpatialCodec
from baseline import scout_rows, prog_worker, conventional_worker, legacy_roi
from spatial import run_spatial

FOCUS=[2,4,6,8]

def staged(name):
    return json.loads((HERE/name).read_text())


def immutable(name,value):
    path=HERE/name
    if path.exists():
        assert json.loads(path.read_text())==value, name
    else:
        atomic(path,value)


def avg_score(rows):
    tp=sum(r['tp'] for r in rows)
    ng=sum(r['n_gt'] for r in rows)
    fp=sum(r['fp'] for r in rows)
    return (tp/max(1,ng),tp/max(1,tp+fp),sum(r['served'] for r in rows),
            -sum(r['bytes'] for r in rows))


def model_shortlist():
    paths=list((HERE/'cache/model_scout/val').glob('*.json'))
    assert len(paths)==len(scout_rows())
    data=defaultdict(list)
    for path in paths:
        for r in json.loads(path.read_text())['states']:
            data[r['side'],r['cap'],r['model']].append(r)
    spec={}
    for side in SIDES:
        for cap in CAPS:
            top=sorted(range(len(MODELS)),key=lambda k:avg_score(data[side,cap,k]),reverse=True)
            spec[f'{side}:{cap}']=top[:2]
    immutable('freeze_scout.json',dict(model_shortlist=spec))


def choose_prog():
    scout=staged('freeze_scout.json')
    data=defaultdict(list)
    for img in load('prog','val').values():
        for r in img['states']:
            data[r['side'],r['cap'],r['model']].append(r)
    prog={f'{s}:{c}':max(scout['model_shortlist'][f'{s}:{c}'],key=lambda m:avg_score(data[s,c,m]))
          for s in SIDES for c in CAPS}
    side_by={str(c):max(SIDES,key=lambda s:avg_score(data[s,c,prog[f'{s}:{c}']])) for c in CAPS}
    immutable('freeze_prog.json',dict(prog=prog,prog_sides=side_by))


def space_configs():
    return [dict(side=256,model=0,base=[4,3],grid=n,step=16) for n in (2,4)]


def space_worker(split,specs,scout=False):
    codecs={s['model']:SpatialCodec(s['model']) for s in specs}
    md=detector()
    def work(scene,row,example):
        return [r for s in specs for r in
                run_spatial(scene,codecs[s['model']],md,s,split,example,FOCUS if scout else CAPS)]
    return work


def choose_spatial():
    paths=list((HERE/'cache/space_scout/val').glob('*.json'))
    assert len(paths)==len(scout_rows())
    data=defaultdict(list)
    for path in paths:
        for r in json.loads(path.read_text())['states']:
            if r['method']=='spatial_joint' and r['match']=='matched':
                data[r['grid']].append(r)
    spec=max(space_configs(),key=lambda c:avg_score(data[c['grid']]))
    immutable('freeze_space.json',spec)


def choose_final():
    classical=defaultdict(list)
    for img in load('conventional','val').values():
        for r in img['states']:
            if r['match']=='packets':
                classical[r['method'],r['cap'],r['side'],r['variant']].append(r)
    selections={}
    for method in ('jpeg','webp','hevc'):
        for cap in CAPS:
            keys=[k for k in classical if k[:2]==(method,cap)]
            best=max(keys,key=lambda k:avg_score(classical[k]))
            selections[f'{method}:{cap}']={'side':best[2],'variant':best[3]}
    prog=staged('freeze_prog.json')
    immutable('frozen.json',{**prog,'classical':selections,'spatial':staged('freeze_space.json'),
                             'test_images':600,'test_gt_boxes':933})


def legacy_stage(split,rows):
    freeze=staged('freeze_prog.json')
    def work(scene,row,example):
        item=json.loads((HERE/'cache'/'prog'/split/f'{row["image_id"]}.json').read_text())
        return legacy_roi(scene,row,split,freeze,item['states'])
    collect('legacy',split,work,rows)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=600)
    args=p.parse_args()
    a=args.action
    setup()
    if a=='model-scout':
        collect('model_scout','val',prog_worker('scout'),scout_rows())
        model_shortlist()
    elif a=='prog-val':
        model_shortlist()
        collect('prog','val',prog_worker('val',staged('freeze_scout.json')))
        choose_prog()
    elif a=='space-scout':
        collect('space_scout','val',space_worker('val',space_configs(),True),scout_rows())
        choose_spatial()
    elif a=='space-val':
        choose_spatial()
        collect('space','val',space_worker('val',[staged('freeze_space.json')]))
    elif a=='conventional-val':
        rows=cohort('val')[args.offset:args.offset+args.limit]
        collect('conventional','val',conventional_worker('val',staged('freeze_prog.json')),rows)
        legacy_stage('val',rows)
    elif a=='freeze':
        choose_final()
    elif a.endswith('-test'):
        freeze=staged('frozen.json')
        rows=cohort('test')[args.offset:args.offset+args.limit]
        if a=='prog-test':
            collect('prog','test',prog_worker('test',freeze),rows)
            legacy_stage('test',rows)
        elif a=='conventional-test':
            collect('conventional','test',conventional_worker('test',freeze),rows)
        elif a=='space-test':
            collect('space','test',space_worker('test',[freeze['spatial']]),rows)
        else:
            p.error(a)
    else:
        p.error(a)


if __name__=='__main__':
    main()
