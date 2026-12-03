"""Whole-frame latent masks and budgeted independent enhancement records."""
from collections import defaultdict
import math
import time

import numpy as np
import torch

from shared import (CFG, BYTES, CAPS, PREFIXES, HERE, Scene, fit, quality, predictions, detections,
                    expanded_box, intersection, digest_frame, EMPTY, packetize, timed)
from spcodec import SpatialCodec, to_image, unpacketize, FRAME, REC

METHODS=('uniform','spatial_balanced','spatial_roi','spatial_joint','spatial_joint_z','oracle_gt')


def footprint(box,size):
    w,h=size
    a,b,c,d=box
    return min(w,16*a), min(h,16*b), min(w,16*c), min(h,16*d)


def choose_spot(scene,sender,grid):
    boxes=sender.grid(grid)
    rois=[(s,b) for s,b in predictions(scene.ref,sender.size[0]/scene.native[0],sender.size[1]/scene.native[1],.1)]
    local=[sum(s*intersection(footprint(b,sender.size),r) for s,r in rois) for b in boxes]
    if max(local)>0:
        return boxes[local.index(max(local))]
    return boxes[(grid*grid)//2+grid//2]


def diagnostic_quality(base,next_frame,original,box):
    a=np.asarray(base,dtype=np.float32)
    b=np.asarray(next_frame,dtype=np.float32)
    c=np.asarray(original,dtype=np.float32)
    x0,y0,x1,y1=box
    inside=np.zeros(a.shape[:2],dtype=bool)
    inside[y0:y1,x0:x1]=True
    edges=np.zeros_like(inside)
    for offset in (-2,-1,0,1,2):
        edges[max(0,y0+offset):min(a.shape[0],y0+offset+1),x0:x1]=True
        edges[max(0,y1+offset):min(a.shape[0],y1+offset+1),x0:x1]=True
        edges[y0:y1,max(0,x0+offset):min(a.shape[1],x0+offset+1)]=True
        edges[y0:y1,max(0,x1+offset):min(a.shape[1],x1+offset+1)]=True
    mse=lambda im,sel: float(np.square(im[sel]-c[sel]).mean()) if sel.any() else None
    return dict(inside_mse_base=mse(a,inside),inside_mse=mse(b,inside),
                outside_mse_base=mse(a,~inside),outside_mse=mse(b,~inside),
                border_mse_base=mse(a,edges),border_mse=mse(b,edges),
                outside_change_mae=float(np.abs(a[~inside]-b[~inside]).mean()) if (~inside).any() else None)


def smoke_spatial(codec,detector,scene,row,example):
    ref=fit(scene.original,256)
    sender=codec.prepare(ref)
    ny,nz=4,3
    base,_=sender.base(ny,nz)
    base_im,base_y,_=codec.parse(base,sender.y)
    pending=[]
    frames=[base_im]
    for grid in CFG['spatial_grids']:
        box=choose_spot(scene,sender,grid)
        x0,y0,x1,y1=box
        for group in CFG['group_sizes']:
            first,stop=ny,ny+group
            delta=sender.rounded[:,first:stop,y0:y1,x0:x1]
            target=base_y.clone()
            target[:,first:stop,y0:y1,x0:x1]=delta
            masked=to_image(codec.raw_reconstruct(target,ref.size))
            pending.append((dict(method='mask_only',grid=grid,group=group,bytes=0,real_stream=0,
                                 **diagnostic_quality(base_im,masked,ref,footprint(box,ref.size))),masked))
            for dz in (0,8):
                extra=sender.enhancement(first,stop,box,nz,dz)
                stream=base+extra
                decoded,y,_=codec.parse(unpacketize(packetize(stream)),sender.y)
                assert torch.equal(y,target)
                assert torch.equal(y[:,:ny],base_y[:,:ny])
                extra2=sender.enhancement(stop,stop+group,box,nz,dz)
                accumulated,y2,_=codec.parse(stream+extra2,sender.y)
                assert torch.equal(y2[:,:stop],y[:,:stop])
                assert (stream+extra2).startswith(stream)
                metadata=dict(method='local_z' if dz else 'fixed_z',grid=grid,group=group,
                              bytes=len(stream),base_bytes=len(base),extra_bytes=len(extra),
                              two_group_bytes=len(stream+extra2),real_stream=1)
                pending.append(({**metadata,**diagnostic_quality(base_im,decoded,ref,footprint(box,ref.size))},decoded))
                if example and grid==4 and group==16:
                    proc=HERE/'examples'
                    stem=f'smoke_grid4_group16_{dz}z'
                    (proc/f'{stem}.packets').write_bytes(packetize(stream+extra2))
                    (proc/f'{stem}.payload').write_bytes(stream+extra2)
                    decoded.save(proc/f'{stem}.png')
                    accumulated.save(proc/f'{stem}_accumulated.png')
                    from PIL import Image
                    change=np.abs(np.asarray(base_im,dtype=np.int16)-np.asarray(decoded,dtype=np.int16)).max(axis=-1)
                    Image.fromarray(np.clip(change*4,0,255).astype(np.uint8)).save(proc/f'{stem}_absolute_change.png')
    frames.extend(im for _,im in pending)
    preds=detections(detector,frames)
    base_hit=scene.metrics(preds[0],ref.size)['tp']
    states=[]
    for pred,(meta,im) in zip(preds[1:],pending):
        count=meta.pop('bytes')
        states.append(digest_frame(scene,pred,ref.size,im,ref,None,None,count,
                                    **meta,base_tp=base_hit,side=256))
    if example:
        ref.save(HERE/'examples/smoke_original_256.png')
        base_im.save(HERE/'examples/smoke_base.png')
    return states


class ProgressiveReceiver:
    """Decode each actual record once, then reuse verified symbols across comparisons."""
    def __init__(self,codec,base,target,size):
        self.codec,self.target,self.size=codec,target,size
        self.blocks={}
        start=time.perf_counter()
        head=REC.unpack_from(base,FRAME.size)
        kind,dep,first,self.depth,x0,y0,x1,y1,self.nz,zbytes,ybytes=head
        assert (kind,dep,first,x0,y0)==(0,255,0,0,0)
        zh,zw=y1//4,x1//4
        self.z=codec.empty_z((1,codec.med_cpu.shape[1],zh,zw))
        offset=FRAME.size+REC.size
        self.z[:,:self.nz]=codec.z_decode(base[offset:offset+zbytes],0,self.nz,zh,zw)
        self.idx=codec.indices(self.z)
        self.state=torch.zeros_like(target)
        prefix=codec.y_tables.decode(base[offset+zbytes:],self.idx[:,:self.depth].contiguous())
        assert torch.equal(prefix,target[:,:self.depth]) and len(base)==offset+zbytes+ybytes
        self.state[:,:self.depth]=prefix
        self.base_dec=time.perf_counter()-start

    def block(self,key,raw):
        if key not in self.blocks:
            start=time.perf_counter()
            kind,dep,first,stop,x0,y0,x1,y1,nz,zlen,ylen=REC.unpack_from(raw)
            assert len(raw)==REC.size+zlen+ylen and dep==0
            idx=self.idx
            if kind==2:
                local=self.z.clone()
                a,b,c,d=self.codec.local_box((x0,y0,x1,y1),*self.z.shape[-2:])
                local[:,self.nz:nz,b:d,a:c]=self.codec.z_decode(raw[REC.size:REC.size+zlen],
                                                               self.nz,nz,d-b,c-a)
                idx=self.codec.indices(local)
            else:
                assert kind==1 and nz==0 and zlen==0
            coords=(slice(None),slice(first,stop),slice(y0,y1),slice(x0,x1))
            symbols=self.codec.y_tables.decode(raw[REC.size+zlen:],idx[coords].contiguous())
            assert torch.equal(symbols,self.target[coords])
            self.blocks[key]=(coords,symbols,time.perf_counter()-start)
        return self.blocks[key]

    def render(self,keys,records):
        blocks=[self.block(key,raw) for key,raw in zip(keys,records)]
        start=time.perf_counter()
        latent=self.state.clone()
        depth={}
        for key,(where,symbols,_) in zip(keys,blocks):
            first,stop=where[1].start,where[1].stop
            i=key[0]
            assert depth.get(i,self.depth)==first
            depth[i]=stop
            latent[where]=symbols
        im=to_image(self.codec.raw_reconstruct(latent,self.size))
        extras=sum((where[1].stop-where[1].start)*(where[2].stop-where[2].start)*(where[3].stop-where[3].start)
                   for where,_,_ in blocks)
        average_depth=self.depth+extras/(latent.shape[-2]*latent.shape[-1])
        dec=self.base_dec+sum(b[2] for b in blocks)+time.perf_counter()-start
        return im,latent,dec,average_depth


class Profiles:
    def __init__(self,scene,codec,image,spec):
        self.scene,self.codec,self.image,self.spec=scene,codec,image,spec
        self.sender,self.analysis_s=timed(codec.prepare,image)
        ny,nz=spec['base']
        (self.base,enc),_=timed(self.sender.base,ny,nz)
        self.base_s=self.analysis_s+enc
        self.ny,self.nz=ny,nz
        self.grid=spec['grid']
        self.tiles=self.sender.grid(self.grid)
        # Coarse enhancements are accumulated as disjoint per-tile channel groups.
        self.groups=[]
        first=ny
        for step in (spec['step'],spec['step'],2*spec['step'],2*spec['step'],4*spec['step'],8*spec['step']):
            stop=min(first+step,self.sender.y.shape[1])
            if stop>first:
                self.groups.append((first,stop))
            first=stop
        if first<self.sender.y.shape[1]:
            self.groups.append((first,self.sender.y.shape[1]))
        self.cache={}
        sx,sy=image.width/scene.native[0],image.height/scene.native[1]
        self.rois=[(score,tuple(v*(sx if k%2==0 else sy) for k,v in enumerate(box)))
                   for score,box in predictions(scene.ref,1,1,.1)]
        # Project published coordinates onto the resized pixel plane for diagnostic Oracle only.
        self.oracle=[(2 if i in scene.missed else 1,
                      tuple(v*(image.width/scene.row['width'] if k%2==0 else image.height/scene.row['height'])
                            for k,v in enumerate(b))) for i,b in enumerate(scene.boxes)]
        self.overlap=[self.score_box(box,self.rois) for box in self.tiles]
        self.gt=[self.score_box(box,self.oracle) for box in self.tiles]
        self.energy=self.sender.rounded.abs().numpy()[0]
        self.signal={}
        for i,(x0,y0,x1,y1) in enumerate(self.tiles):
            for level,(first,stop) in enumerate(self.groups):
                e=self.energy[first:stop,y0:y1,x0:x1]
                self.signal[i,level]=float(e.mean())
        self.receiver=None

    def score_box(self,box,rois):
        region=footprint(box,self.image.size)
        return sum(s*intersection(region,b)/max(1,(b[2]-b[0])*(b[3]-b[1])) for s,b in rois)

    def record(self,key):
        if key not in self.cache:
            block,level,dz=key
            first,stop=self.groups[level]
            box=self.sender.full if block<0 else self.tiles[block]
            raw,seconds=timed(self.sender.enhancement,first,stop,box,self.nz,dz)
            self.cache[key]=(raw,seconds)
        return self.cache[key]

    def select(self,method,limit):
        if len(self.base)>limit:
            return (),0.,False
        left=limit-len(self.base)
        chosen=[]
        queried=set()
        def quote(key):
            queried.add(key)
            return len(self.record(key)[0])
        if method=='uniform':
            for level in range(len(self.groups)):
                key=(-1,level,0)
                cost=quote(key)
                if cost>left:
                    break
                left-=cost
                chosen.append(key)
        else:
            progress=[0]*len(self.tiles)
            while left>17:
                choices=[]
                lowest=min(progress)
                for i,depth in enumerate(progress):
                    if depth>=len(self.groups):
                        continue
                    if method=='spatial_balanced' and depth!=lowest:
                        continue
                    if method=='spatial_roi' and self.overlap[i]<=0:
                        continue
                    if method=='oracle_gt' and self.gt[i]<=0:
                        continue
                    fixed=(i,depth,0)
                    cost=quote(fixed)
                    key=fixed
                    if method=='spatial_joint_z':
                        local=(i,depth,8)
                        n=quote(local)
                        if n<cost:
                            cost,key=n,local
                    if cost>left:
                        continue
                    signal=self.signal[i,depth]
                    score={'spatial_balanced':1.,'spatial_roi':self.overlap[i],
                           'oracle_gt':self.gt[i], 'spatial_joint':(1+3*self.overlap[i])*(.05+signal),
                           'spatial_joint_z':(1+3*self.overlap[i])*(.05+signal)}[method]
                    choices.append((score/cost,-i,cost,key))
                if not choices:
                    break
                _,_,cost,key=max(choices)
                left-=cost
                chosen.append(key)
                progress[key[0]]+=1
        return tuple(chosen),self.base_s+sum(self.record(k)[1] for k in queried),True

    def payload(self,keys):
        return self.base+b''.join(self.record(k)[0] for k in keys)

    def extract(self,keys):
        records=[self.record(k)[0] for k in keys]
        data=self.base+b''.join(records)
        if self.receiver is None:
            self.receiver=ProgressiveReceiver(self.codec,self.base,self.sender.rounded,self.image.size)
        im,latent,dec,depth=self.receiver.render(keys,records)
        return im,data,dec,depth


def run_spatial(scene,codec,detector,spec,split,example,caps=CAPS):
    image=fit(scene.original,spec['side'])
    p=Profiles(scene,codec,image,spec)
    requests=[]
    tasks={}
    def add(cap,track,limit,method):
        key,enc,serv=p.select(method,limit)
        if serv and key not in tasks:
            tasks[key]=p.extract(key)
        requests.append((cap,track,limit,method,key,enc,serv))
        return len(tasks[key][1]) if serv else 0
    for cap in caps:
        limit=cap*BYTES
        anchor=add(cap,'packets',limit,'uniform')
        for m in METHODS[1:]:
            add(cap,'packets',limit,m)
        for m in METHODS:
            add(cap,'matched',anchor,m)
    preds=dict(zip(tasks,detections(detector,[x[0] for x in tasks.values()])))
    states=[]
    for cap,track,limit,method,key,enc,serve in requests:
        meta=dict(method=method,cap=cap,match=track,budget_B=limit,side=image.width if image.width>image.height else image.height,
                  grid=spec['grid'],step=spec['step'],model=codec.slot,base_bytes=len(p.base),
                  records=len(key)+1 if serve else 0,local_z_records=sum(dz>0 for _,_,dz in key))
        if serve:
            im,data,dec,depth=tasks[key]
            result=digest_frame(scene,preds[key],im.size,im,image,enc,dec,len(data),**meta,mean_y_depth=depth)
            if example and split=='test' and cap in (4,8) and track=='packets':
                tag=f'{split}_{method}_{cap}p'
                (HERE/'examples'/f'{tag}.packets').write_bytes(packetize(data))
                im.save(HERE/'examples'/f'{tag}.png')
                decoded,y,verified_depth=p.codec.parse(unpacketize(packetize(data)),p.sender.rounded)
                assert abs(float(verified_depth.float().mean())-depth)<1e-4
                assert int(np.abs(np.asarray(decoded,dtype=np.int16)-np.asarray(im,dtype=np.int16)).max())<=2
        else:
            result=digest_frame(scene,EMPTY,image.size,None,image,enc,0.,0,**meta)
        states.append(result)
    return states
