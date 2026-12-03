"""Reproduce the independent y/z prefix pilot on the existing ProgDTD server."""
import argparse
import csv
import hashlib
import json
import math
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

BASE = Path('/mnt/proj/progdtd')
sys.path.insert(0, str(BASE / 'source'))
from ProgDTD import ScaleHyperpriorLightning

HOME = Path(__file__).resolve().parent
PRETRAIN = BASE / 'models' / 'Lambda=0.01 - range=[0.0-1.0]'
VIMEO = BASE / 'data' / 'vimeo_triplet'
YS = [8, 16, 24, 32, 48, 64, 96, 144, 192]
ZS = [0, 3, 5, 8, 11, 16, 21, 32, 43, 64, 96, 128]
HEADER = struct.Struct('>4sHHHHBBII')
MAGIC = b'PZ01'
SEED = 2639

def open_model(tuned=False):
    wrap = torch.load(str(PRETRAIN), map_location='cpu')
    assert isinstance(wrap, ScaleHyperpriorLightning)
    model = wrap.model.cpu().eval()
    if tuned:
        state = torch.load(HOME / 'hyper_finetuned.pt', map_location='cpu')
        model.hyper_analysis.load_state_dict(state['analysis'])
        model.hyper_synthesis.load_state_dict(state['synthesis'])
    model.hyper_bottleneck.update(force=True)
    scales = torch.exp(torch.linspace(math.log(.11), math.log(256), 64))
    model.image_bottleneck.update_scale_table(scales, force=True)
    return model.cuda()

def make_manifest():
    rng = random.Random(SEED)
    picked = {}
    dirs = sorted(p.name for p in (VIMEO/'sequences').iterdir() if p.is_dir())
    rng.shuffle(dirs)
    train = [s for s in (VIMEO/'tri_trainlist.txt').read_text().splitlines() if '/' in s]
    test = [s for s in (VIMEO/'tri_testlist.txt').read_text().splitlines() if '/' in s]
    for split,groups,items,count in [('train',dirs[:44],train,768),('val',dirs[44:60],test,48),
                                       ('vtest',dirs[60:],test,48)]:
        pool = [s.strip() for s in items if s.split('/')[0] in groups]
        rng.shuffle(pool)
        picked[split] = [str(VIMEO/'sequences'/s/'im2.png') for s in pool[:count]]
        assert len(picked[split]) == count
    picked['kodak'] = [str(p) for p in sorted((BASE/'data/kodak').glob('kodim*.png'))]
    assert len(picked['kodak']) == 24
    (HOME/'manifest.json').write_text(json.dumps(picked,indent=1))
    return picked

def load_img(path):
    with Image.open(path) as im:
        return im.convert('RGB')

def finetune(steps):
    rng = random.Random(SEED)
    data=make_manifest()
    model=open_model()
    model.requires_grad_(False)
    for module in [model.hyper_analysis, model.hyper_synthesis]:
        module.requires_grad_(True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1.e-5)
    eb, gc = model.hyper_bottleneck, model.image_bottleneck
    med = eb._get_medians().reshape(1,-1,1,1)
    absent = torch.round(-med) + med
    with (HOME/'train.csv').open('w',newline='') as fp:
        log=csv.writer(fp); log.writerow(['step','ky','kz','bpp_proxy'])
        for step in range(steps):
            inputs=[]
            for _ in range(4):
                im=load_img(rng.choice(data['train']))
                left=rng.randint(0,im.width-128); top=rng.randint(0,im.height-128)
                inputs.append(to_tensor(im.crop((left,top,left+128,top+128))))
            x=torch.stack(inputs).cuda()
            with torch.no_grad():
                y=model.image_analysis(x)
            ky=rng.choice(YS); kz=rng.choice(ZS)
            z=model.hyper_analysis(y)
            # Train scale prediction at realistic missing-z values. Approximate the retained
            # quantizer by uniform noise, as in hyperprior training.
            zhat,zlik=eb(z,training=True)
            zfull=torch.cat([zhat[:,:kz],absent[:,kz:].expand(x.size(0),-1,z.size(2),z.size(3))],1)
            scales=model.hyper_synthesis(zfull)
            _,ylik=gc(y[:,:ky],scales[:,:ky],training=True)
            loss=(-torch.log2(ylik).sum()-torch.log2(zlik[:,:kz]).sum())/(x.size(0)*128**2)
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],1.)
            optimizer.step()
            log.writerow([step+1,ky,kz,float(loss)])
            if step%40==0: print('tune',step+1,round(float(loss),4),flush=True)
    torch.save({'analysis':model.hyper_analysis.cpu().state_dict(),
                'synthesis':model.hyper_synthesis.cpu().state_dict(),'steps':steps}, HOME/'hyper_finetuned.pt')

class ANS:
    def __init__(self,module):
        self.coder=module.entropy_coder
        self.cdf=module._quantized_cdf.int().cpu().tolist()
        self.length=module._cdf_length.int().cpu().reshape(-1).tolist()
        self.offset=module._offset.int().cpu().reshape(-1).tolist()

    def enc(self,symbols,indexes):
        return self.coder.encode_with_indexes(symbols,indexes,self.cdf,self.length,self.offset)
    def dec(self,blob,indexes):
        return self.coder.decode_with_indexes(blob,indexes,self.cdf,self.length,self.offset)

def flatten(t):
    return t.int().detach().cpu().reshape(-1).tolist()

def center_image(path,size=256):
    im=load_img(path)
    size=min(size,im.width,im.height)
    x=(im.width-size)//2; y=(im.height-size)//2
    return im.crop((x,y,x+size,y+size)),x,y

def samples(mode,data):
    if mode=='roi':
        raw=json.loads((HOME.parent/'visual_boxes.json').read_text())
        for name,boxes in sorted(raw['images'].items()):
            im=load_img(BASE/'data/kodak'/name)
            for j,ann in enumerate(boxes):
                a,b,c,d=ann['xyxy']
                left,top=max(0,int(a*im.width)),max(0,int(b*im.height))
                right,bottom=min(im.width,math.ceil(c*im.width)),min(im.height,math.ceil(d*im.height))
                if right<=left or bottom<=top: continue
                # Retain native resolution, pad only for analysis transform.
                yield name+'#'+str(j),name,ann.get('label',''),im.crop((left,top,right,bottom)),left,top
    else:
        for p in data[mode]:
            path=Path(p); key=path.name if mode=='kodak' else '/'.join(path.parts[-3:])
            im,x,y=center_image(path)
            yield key,key,'center_crop',im,x,y

def pad(x):
    return F.pad(x,(0,(-x.size(-1))%64,0,(-x.size(-2))%64),mode='replicate')

def header(x,y,w,h,ky,kz,zblob,yblob):
    return HEADER.pack(MAGIC,x,y,w,h,ky,kz,len(zblob),len(yblob))+zblob+yblob

class Codec:
    def __init__(self,m):
        self.m=m
        self.ez=ANS(m.hyper_bottleneck); self.ey=ANS(m.image_bottleneck)
        self.med=m.hyper_bottleneck._get_medians().detach().view(1,-1,1,1)
        self.absent=self.med+torch.round(-self.med)
        self.gc=m.image_bottleneck

    def zindices(self,k,h,w):
        return np.repeat(np.arange(k),h*w).tolist()

    def decode_z(self,blob,k,h,w):
        full=self.absent.expand(1,-1,h,w).clone()
        if k:
            vals=self.ez.dec(blob,self.zindices(k,h,w))
            full[:,:k]=torch.as_tensor(vals,device=self.med.device).reshape(1,k,h,w)+self.med[:,:k]
        return full

    def unpack(self,packet):
        magic,x,y,w,h,ky,kz,nz,ny=HEADER.unpack_from(packet)
        assert magic==MAGIC and len(packet)==HEADER.size+nz+ny
        zh,zw=math.ceil(h/64),math.ceil(w/64)
        z=self.decode_z(packet[HEADER.size:HEADER.size+nz],kz,zh,zw)
        scales=self.m.hyper_synthesis(z)[:,:ky]
        idx=flatten(self.gc.build_indexes(scales))
        yy=self.ey.dec(packet[HEADER.size+nz:],idx)
        full=scales.new_zeros(1,192,zh*4,zw*4)
        full[:,:ky]=torch.as_tensor(yy,device=full.device).reshape_as(full[:,:ky])
        return self.m.image_synthesis(full)[:,:,:h,:w]

    def sweep(self,im,x0,y0,example):
        x=to_tensor(im).cuda().unsqueeze(0)
        h,w=x.shape[-2:]
        y=self.m.image_analysis(pad(x)); z=self.m.hyper_analysis(y)
        yh,yw=y.shape[-2:]; zh,zw=z.shape[-2:]
        ys=flatten(y.round()); zs=flatten((z-self.med).round())
        allzi=self.zindices(128,zh,zw)
        psnrs={}
        refs={}
        for ky in YS:
            yhat=torch.zeros_like(y); yhat[:,:ky]=y[:,:ky].round()
            rec=self.m.image_synthesis(yhat)[:,:,:h,:w]
            psnrs[ky]=-10*math.log10(max(float((rec-x).square().mean()),1e-12))
            refs[ky]=rec
        for kz in ZS:
            zsym=zs[:kz*zh*zw]; zi=allzi[:len(zsym)]
            zb=self.ez.enc(zsym,zi) if kz else b''
            zhat=self.decode_z(zb,kz,zh,zw)
            if kz: assert flatten((zhat[:,:kz]-self.med[:,:kz]).round()) == zsym
            scales=self.m.hyper_synthesis(zhat)
            indexes=flatten(self.gc.build_indexes(scales))
            for ky in YS:
                stop=ky*yh*yw; yi=indexes[:stop]; sy=ys[:stop]
                yb=self.ey.enc(sy,yi)
                packet=header(x0,y0,w,h,ky,kz,zb,yb)
                assert self.ey.dec(yb,yi)==sy
                if ky==32 and kz==8:
                    independently=self.unpack(packet)
                    max_error = float((independently - refs[ky]).abs().max())
                    print('roundtrip_max_error', max_error, flush=True)
                    assert max_error < 1e-5, 'independent decode differs'
                    if example and not example.exists(): example.write_bytes(packet)
                yield ky,kz,len(zb),len(yb),len(packet),psnrs[ky]

@torch.inference_mode()
def evaluate(tuned,splits):
    model=open_model(tuned); codec=Codec(model)
    data=json.loads((HOME/'manifest.json').read_text())
    variant='tuned' if tuned else 'frozen'
    for mode in splits:
        name=HOME/(variant+'_'+mode+'.csv')
        count=0
        with name.open('w',newline='') as fp:
            log=csv.writer(fp); log.writerow(['unit','source','label','w','h','ky','kz','zbytes','ybytes','total','psnr'])
            for key,source,label,im,x,y in samples(mode,data):
                for row in codec.sweep(im,x,y,HOME/(variant+'_example.bin')):
                    log.writerow([key,source,label,im.width,im.height,*row])
                count+=1
                if count%8==0: print(variant,mode,count,flush=True)
                fp.flush()
        print('done',name,count,flush=True)

if __name__=='__main__':
    pars=argparse.ArgumentParser()
    pars.add_argument('action',choices=['train','eval','init'])
    pars.add_argument('--steps',type=int,default=240)
    pars.add_argument('--tuned',action='store_true')
    pars.add_argument('--splits',nargs='+',default=['val','vtest','kodak'])
    args=pars.parse_args()
    torch.set_num_threads(2); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if args.action=='train': finetune(args.steps)
    elif args.action=='eval': evaluate(args.tuned,args.splits)
    else: make_manifest()

