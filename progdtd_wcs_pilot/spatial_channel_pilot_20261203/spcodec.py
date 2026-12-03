"""Independent rANS records on a single full-frame ProgDTD latent grid."""
import copy
import math
import struct
import sys
import time
from pathlib import Path

import torch

PRIOR = Path('/mnt/proj/progdtd_wcs_pilot/bottleneck_20261203')
sys.path.insert(0, str(PRIOR))
from codec import Codec, PROG, EntropyModel, to_image, packetize, unpacketize

MODELS = sorted((PROG/'models').glob('Lambda=*'))
FRAME = struct.Struct('>4sBHH')
REC = struct.Struct('>9BII')
# Record fields: type, parent, y channel start/end, y spatial x0/y0/x1/y1, z end, z/y bytes.


def make_record(kind, parent, start, stop, box, nz, z, y):
    return REC.pack(kind, parent, start, stop, *box, nz, len(z), len(y))+z+y


def timed(function,*args,**kwargs):
    start=time.perf_counter()
    result=function(*args,**kwargs)
    return result,time.perf_counter()-start


class Tables:
    """Cached CompressAI rANS CDF inputs with the same quantized symbol order."""
    def __init__(self, model):
        self.coder = model.entropy_coder
        self.cdf = model._quantized_cdf.tolist()
        self.lengths = model._cdf_length.tolist()
        self.offsets = model._offset.tolist()

    def encode(self, symbols, indexes):
        assert symbols.shape == indexes.shape
        return self.coder.encode_with_indexes(symbols.flatten().tolist(), indexes.flatten().tolist(),
                                              self.cdf, self.lengths, self.offsets)

    def decode(self, raw, indexes):
        symbols = self.coder.decode_with_indexes(raw, indexes.flatten().tolist(),
                                                  self.cdf, self.lengths, self.offsets)
        return torch.tensor(symbols, dtype=torch.int32).reshape(indexes.shape)


class SpatialCodec(Codec):
    def __init__(self,index):
        self.slot=index
        self.net=torch.load(MODELS[index],map_location='cpu').model.cuda().eval()
        self.hyper_cpu=copy.deepcopy(self.net.hyper_synthesis).cpu().eval()
        self.eb=self.net.hyper_bottleneck
        self.gc=self.net.image_bottleneck
        self.eb.update(force=True)
        self.gc.update_scale_table(torch.exp(torch.linspace(math.log(.11),math.log(256),64,device='cuda')),force=True)
        self.med=self.eb._get_medians().reshape(1,-1,1,1)
        self.med_cpu=self.med.cpu()
        self.scale_cpu=self.gc.scale_table.cpu().contiguous()
        self.bound_cpu=self.gc.lower_bound_scale.bound.cpu()
        self.y_tables=Tables(self.gc)
        self.z_tables=Tables(self.eb)

    def indices(self,z):
        scales=self.hyper_cpu(z.cpu())
        # CompressAI subtracts one for each threshold >= scale, except for the last
        # table entry. Left search on the same clamped scales is exactly that index.
        return torch.searchsorted(self.scale_cpu[:-1].contiguous(), torch.maximum(scales,self.bound_cpu),
                                  out_int32=True)

    def empty_z(self, shape):
        return (torch.round(-self.med_cpu)+self.med_cpu).expand(shape).clone()

    def z_encode(self,z,first,stop):
        idx=torch.arange(first,stop,dtype=torch.int32)[None,:,None,None].expand_as(z).contiguous()
        med=self.med_cpu[:,first:stop]
        return self.z_tables.encode((z-med).round().to(torch.int32),idx)

    def z_decode(self,raw,first,stop,h,w):
        shape=(1,stop-first,h,w)
        idx=torch.arange(first,stop,dtype=torch.int32)[None,:,None,None].expand(shape).contiguous()
        med=self.med_cpu[:,first:stop]
        return self.z_tables.decode(raw,idx)+med

    @staticmethod
    def local_box(box, zh, zw):
        x0,y0,x1,y1=box
        return max(0,x0//4-1),max(0,y0//4-1),min(zw,(x1+3)//4+1),min(zh,(y1+3)//4+1)

    def prepare(self,image,latent=None):
        y,z=self.analyze(image) if latent is None else latent
        return Sender(self,image.size,y,z)

    def parse(self,data, target=None):
        magic,slot,w,h=FRAME.unpack_from(data)
        assert (magic,slot)==(b'WSC1',self.slot)
        zh,zw=math.ceil(h/64),math.ceil(w/64)
        cy=self.net.image_synthesis.model[0].in_channels
        cz=self.med.shape[1]
        state=torch.zeros((1,cy,zh*4,zw*4),dtype=torch.int32)
        depth=torch.zeros((zh*4,zw*4),dtype=torch.int32)
        if target is not None and target.dtype != torch.int32:
            target=target.round().to(dtype=torch.int32,device='cpu')
        base_z=self.empty_z((1,cz,zh,zw))
        off,index,base_depth,base_nz=FRAME.size,0,0,0
        while off<len(data):
            kind,parent,first,stop,x0,y0,x1,y1,nz,nzb,nyb=REC.unpack_from(data,off)
            off+=REC.size
            zraw,yraw=data[off:off+nzb],data[off+nzb:off+nzb+nyb]
            off+=nzb+nyb
            assert off<=len(data) and 0<=first<stop<=cy and 0<=x0<x1<=zw*4 and 0<=y0<y1<=zh*4
            if index==0:
                assert kind==0 and parent==255 and first==0 and (x0,y0,x1,y1)==(0,0,zw*4,zh*4)
                assert 1<=nz<=cz and zraw
                base_z[:,:nz]=self.z_decode(zraw,0,nz,zh,zw)
                base_idx=self.indices(base_z)
                base_depth,base_nz=stop,nz
                scales=base_idx
            elif kind==2:
                assert parent==0 and base_nz<nz<=cz and zraw
                a,b,c,d=self.local_box((x0,y0,x1,y1),zh,zw)
                local=base_z.clone()
                local[:,base_nz:nz,b:d,a:c]=self.z_decode(zraw,base_nz,nz,d-b,c-a)
                scales=self.indices(local)
            else:
                assert kind==1 and parent==0 and not zraw and nz==0
                scales=base_idx
            block=scales[:,first:stop,y0:y1,x0:x1].contiguous()
            decoded=self.y_tables.decode(yraw,block)
            assert bool((depth[y0:y1,x0:x1]==first).all())
            depth[y0:y1,x0:x1]=stop
            if target is not None:
                assert torch.equal(decoded,target[:,first:stop,y0:y1,x0:x1]), (index,kind)
            state[:,first:stop,y0:y1,x0:x1]=decoded
            index+=1
        assert off==len(data) and index
        return to_image(self.raw_reconstruct(state,(w,h))),state,depth

    def raw_reconstruct(self,y,size):
        w,h=size
        return self.net.image_synthesis(y.to(device="cuda",dtype=torch.float32))[...,:h,:w].clamp(0,1)


class Sender:
    def __init__(self,codec,size,y,z):
        self.codec,self.size,self.y,self.z=codec,size,y,z.cpu()
        self.rounded=y.round().to(dtype=torch.int32,device='cpu')
        self.header=FRAME.pack(b'WSC1',codec.slot,*size)
        self.full=(0,0,y.shape[-1],y.shape[-2])
        self.hyper={}

    def y_record(self,first,stop,box,idx):
        x0,y0,x1,y1=box
        y=self.rounded[:,first:stop,y0:y1,x0:x1].contiguous()
        scales=idx[:,first:stop,y0:y1,x0:x1].contiguous()
        return self.codec.y_tables.encode(y,scales)

    def hyper_base(self,nz):
        if nz not in self.hyper:
            t=time.perf_counter()
            zraw=self.codec.z_encode(self.z[:,:nz].contiguous(),0,nz)
            zh,zw=self.z.shape[-2:]
            decoded=self.codec.z_decode(zraw,0,nz,zh,zw)
            med=self.codec.med_cpu[:,:nz]
            assert torch.equal(decoded,(self.z[:,:nz]-med).round()+med)
            zhat=self.codec.empty_z(self.z.shape)
            zhat[:,:nz]=decoded
            self.hyper[nz]=(zraw,zhat,self.codec.indices(zhat),time.perf_counter()-t)
        return self.hyper[nz]

    def base(self,ny,nz):
        zraw,_,idx,hyper_s=self.hyper_base(nz)
        yraw,enc=timed(self.y_record,0,ny,self.full,idx)
        return self.header+make_record(0,255,0,ny,self.full,nz,zraw,yraw),enc+hyper_s

    def enhancement(self,first,stop,box,base_nz,more_z=0):
        codec=self.codec
        _,zhat,idx,_=self.hyper_base(base_nz)
        if not more_z:
            y=self.y_record(first,stop,box,idx)
            return make_record(1,0,first,stop,box,0,b'',y)
        nz=min(self.z.shape[1], base_nz+more_z)
        a,b,c,d=codec.local_box(box,*self.z.shape[-2:])
        local_source=self.z[:,base_nz:nz,b:d,a:c].contiguous()
        compressed=codec.z_encode(local_source,base_nz,nz)
        decoded=codec.z_decode(compressed,base_nz,nz,d-b,c-a)
        med=codec.med_cpu[:,base_nz:nz]
        assert torch.equal(decoded,(local_source-med).round()+med)
        local=zhat.clone()
        local[:,base_nz:nz,b:d,a:c]=decoded
        y=self.y_record(first,stop,box,codec.indices(local))
        return make_record(2,0,first,stop,box,nz,compressed,y)

    def grid(self,n):
        w,h=self.full[2:]
        return [(i*w//n,j*h//n,(i+1)*w//n,(j+1)*h//n) for j in range(n) for i in range(n)]
