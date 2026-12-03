"""Common frozen WCS sources, detector calls and checkpoint format."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from spcodec import PRIOR, MODELS, timed, packetize

HERE=Path(__file__).resolve().parent
ROOT=PRIOR.parent
CFG=json.loads((HERE/'config.json').read_text())
BYTES=CFG['packet_bytes']-CFG['packet_header_bytes']
CAPS=CFG['caps']
SIDES=CFG['sides']
PREFIXES=[tuple(p) for p in CFG['prefix_grid']]
current=Path.cwd()
try:
    os.chdir(PRIOR)
    from experiment import Scene, detections, quality, fit, paste, expanded_box, intersection, EMPTY, predictions
    from experiment import candidates as old_candidates, greedy as old_greedy
    from experiment import C as LEGACY_CONFIG
    from codec import Codec as OldCodec
finally:
    os.chdir(current)
from evaluate_detection import average_precision

MANIFEST=json.loads((ROOT/'manifest.json').read_text())['rows']


def cohort(split):
    val=[r for r in MANIFEST if r['split']=='val']
    if split=='smoke':
        return [r for group in ('empty','small','multi','night','ordinary') for r in
                [x for x in val if x['group']==group][:4]]
    rows=[r for r in MANIFEST if r['split']==split]
    expected={'val':200,'test':600}[split]
    assert len(rows)==len({r['file_name'] for r in rows})==expected
    if split=='test':
        assert sum(len(r['boxes']) for r in rows)==933
    return rows


def detector():
    return YOLO(str(ROOT/'models/MDV6-yolov9-c.pt'))


def atomic(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    temp.replace(path)


def digest_frame(scene,pred,size,frame,reference,enc,dec,packet_bytes,**meta):
    result=scene.metrics(pred,size,bytes=packet_bytes,served=int(packet_bytes>0),encode_s=enc,decode_s=dec,**meta)
    if frame is not None:
        result.update(quality(frame,reference))
    result['pixels']=reference.width*reference.height
    return result


def assert_image_rows(results,split):
    expected={str(x['image_id']):x for x in cohort(split)}
    assert len(results)==len(expected)
    assert set(results)==set(expected)
    for image,value in results.items():
        gt=expected[image]
        assert value['file']==gt['file_name'] and value['location']==gt['location']
        for r in value['states']:
            assert r['n_gt']==len(gt['boxes']) and r['n_gt']==r['tp']+r['fn']
            assert r['tp']==r['original_retained']+r['natural_recovered']
            if 'bytes' in r:
                assert r['packets']==math.ceil(r['bytes']/BYTES)
                assert r['wire_bytes']==400*r['packets']
                if r.get('budget_B') is not None:
                    assert r['bytes']<=r['budget_B']


def load(stage,split):
    paths=(HERE/'cache'/stage/split).glob('*.json')
    images={p.stem:json.loads(p.read_text()) for p in sorted(paths)}
    assert_image_rows(images,split)
    return images


def write_csv(path,rows):
    assert rows,path
    keys=list(dict.fromkeys(k for row in rows for k in row if k!='outcomes'))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def setup():
    torch.set_num_threads(2)
    import cv2
    cv2.setNumThreads(2)


def documents(scene,row,states):
    return {'file':row['file_name'],'location':row['location'],'group':row['group'],
            'width':scene.native[0],'height':scene.native[1],'states':states}


def collect(stage,split,worker,subset=None):
    rows=cohort(split) if subset is None else subset
    dest=HERE/'cache'/stage/split
    pending=[r for r in rows if not (dest/f'{r["image_id"]}.json').is_file()]
    print(stage,split,'assigned',len(rows),'pending',len(pending),flush=True)
    sample=next((r['image_id'] for r in rows if r['group']=='small'),None)
    for j,row in enumerate(pending,1):
        scene=Scene(row)
        states=worker(scene,row,row['image_id']==sample)
        assert all(r['n_gt']==len(row['boxes']) and r['tp']+r['fn']==len(row['boxes']) for r in states)
        atomic(dest/f'{row["image_id"]}.json',documents(scene,row,states))
        if j%10==0 or j==len(pending):
            print(stage,split,j,'/',len(pending),flush=True)
