"""Reference-independent stream parser and shared WCS cache adapters."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'spatial_channel_pilot_20261203'
sys.path.insert(0,str(PREVIOUS))
from shared import (Scene, cohort, setup, detector, detections, digest_frame, fit, predictions,
                    EMPTY, atomic, write_csv, average_precision, quality)
from spcodec import MODELS, SpatialCodec, FRAME, REC, make_record, packetize, unpacketize, timed, to_image

HC=json.loads((HERE/'hybrid_config.json').read_text())
OLD=json.loads((PREVIOUS/'frozen.json').read_text())
CAPS=HC['caps']
FOCUS=HC['focus']
BYTES=HC['packet_B']-HC['packet_header_B']


def spans(codec,kind,bounds,zh,zw):
    return codec.local_box(bounds,zh,zw) if kind==2 else (0,0,zw,zh)


class Receiver:
    """An independently decodable base followed by disjoint spatial/channel records.

    Kinds 1/2/3 use the same y header with fixed, local or whole-hyper-grid z additions.
    Overlap dependencies are the preceding per-cell channel depths. Parent 0 references
    the base; all z additions are temporary indexing side information for this record.
    """
    def __init__(self,codec,base,target=None):
        t=time.perf_counter()
        m,slot,w,h=FRAME.unpack_from(base)
        assert (m,slot)==(b'WSC1',codec.slot)
        self.codec,self.size,self.target=codec,(w,h),target
        header=REC.unpack_from(base,FRAME.size)
        kind,dep,first,stop,x0,y0,x1,y1,nz,nzb,nyb=header
        assert (kind,dep,first,x0,y0)==(0,255,0,0,0)
        assert x1==4*((w+63)//64) and y1==4*((h+63)//64)
        cy=codec.net.image_synthesis.model[0].in_channels
        assert 0<stop<=cy and 0<nz<=codec.med_cpu.shape[1] and min(nzb,nyb)>0
        self.zh,self.zw=y1//4,x1//4
        self.nz,self.ny=nz,stop
        self.z=codec.empty_z((1,codec.med_cpu.shape[1],self.zh,self.zw))
        offset=FRAME.size+REC.size
        assert len(base)==offset+nzb+nyb
        self.z[:,:nz]=codec.z_decode(base[offset:offset+nzb],0,nz,self.zh,self.zw)
        self.idx=codec.indices(self.z)
        self.y=torch.zeros((1,cy,y1,x1),dtype=torch.int32)
        prefix=codec.y_tables.decode(base[offset+nzb:],self.idx[:,:stop].contiguous())
        self.y[:,:stop]=prefix
        if target is not None:
            assert torch.equal(prefix,target[:,:stop])
        self.blocks={}
        self.base_s=time.perf_counter()-t

    def decode(self,raw):
        if raw not in self.blocks:
            t=time.perf_counter()
            k,dep,s,e,x0,y0,x1,y1,nz,nzb,nyb=REC.unpack_from(raw)
            assert dep==0 and k in (1,2,3) and self.ny<=s<e<=self.y.size(1)
            assert 0<=x0<x1<=self.y.size(-1) and 0<=y0<y1<=self.y.size(-2)
            assert len(raw)==REC.size+nzb+nyb and nyb
            idx=self.idx
            if k==1:
                assert nz==0 and not nzb
            else:
                assert self.nz<nz<=self.z.size(1) and nzb
                a,b,c,d=spans(self.codec,k,(x0,y0,x1,y1),self.zh,self.zw)
                local=self.z.clone()
                local[:,self.nz:nz,b:d,a:c]=self.codec.z_decode(raw[REC.size:REC.size+nzb],self.nz,nz,d-b,c-a)
                idx=self.codec.indices(local)
            coords=(slice(None),slice(s,e),slice(y0,y1),slice(x0,x1))
            vals=self.codec.y_tables.decode(raw[REC.size+nzb:],idx[coords].contiguous())
            if self.target is not None:
                assert torch.equal(vals,self.target[coords]), (k,s,e,x0,y0,x1,y1)
            self.blocks[raw]=coords,vals,time.perf_counter()-t
        return self.blocks[raw]

    def state(self,records):
        t=time.perf_counter()
        blocks=[self.decode(raw) for raw in records]
        y=self.y.clone()
        d=np.full(y.shape[-2:],self.ny,dtype=np.uint8)
        total=0
        for coords,vals,_ in blocks:
            s,e=coords[1].start,coords[1].stop
            current=d[coords[2:]]
            assert np.all(current==s),'gap or duplicate y range'
            current[:]=e
            y[coords]=vals
            total+=vals.numel()
        assert int(np.sum(d.astype(np.int32)-self.ny))==total
        return y,d,time.perf_counter()-t

    def image(self,records):
        y,d,t=self.state(records)
        image,dt=timed(lambda:to_image(self.codec.raw_reconstruct(y,self.size)))
        return image,d,t+dt+self.base_s


def parse_stream(codec,data,target=None):
    boundary=FRAME.size+REC.size+sum(REC.unpack_from(data,FRAME.size)[-2:])
    rx=Receiver(codec,data[:boundary],target)
    records=[]
    pos=boundary
    while pos<len(data):
        end=pos+REC.size+sum(REC.unpack_from(data,pos)[-2:])
        assert pos<end<=len(data)
        records.append(data[pos:end])
        pos=end
    return rx,records


def old_states(stage,split,image_id):
    p=PREVIOUS/'cache'/stage/split/f'{image_id}.json'
    return json.loads(p.read_text())['states']


def old_prog(split,image_id,side=256):
    return {r['cap']:r for r in old_states('prog',split,image_id)
            if r['side']==side and r['model']==OLD['prog'][f'{side}:{r["cap"]}'] and r['cap'] in CAPS}


def roi_masks(scene,image):
    boxes=[(s,tuple(v*(image.width/scene.native[0] if k%2==0 else image.height/scene.native[1])
                    for k,v in enumerate(b)))
           for s,b in predictions(scene.ref,1,1,HC['roi_confidence'])]
    mask=np.zeros((image.height,image.width),dtype=bool)
    for _,b in boxes:
        a,c=max(0,int(np.floor(b[0]))),min(image.width,int(np.ceil(b[2])))
        d,e=max(0,int(np.floor(b[1]))),min(image.height,int(np.ceil(b[3])))
        if a<c and d<e:
            mask[d:e,a:c]=True
    return boxes,mask


def regional_quality(im,source,mask):
    err=np.square(np.asarray(im,dtype=np.float32)-np.asarray(source,dtype=np.float32)).mean(axis=-1)
    def stat(m):
        if not m.any():
            return None,None
        mse=float(err[m].mean())
        return mse,float(10*np.log10(65025/mse)) if mse else None
    rm,rp=stat(mask)
    om,op=stat(~mask)
    return dict(roi_mse=rm,roi_psnr=rp,outside_mse=om,outside_psnr=op,roi_pixel_fraction=float(mask.mean()))


def write_example(name,data,im=None):
    path=HERE/'examples'/name
    pack=packetize(data)
    assert unpacketize(pack)==data
    path.with_suffix('.packets').write_bytes(pack)
    path.with_suffix('.payload').write_bytes(data)
    if im is not None:
        im.save(path.with_suffix('.png'))
