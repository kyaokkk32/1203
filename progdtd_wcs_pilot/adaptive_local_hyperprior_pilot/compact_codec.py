"""Real adaptive rANS records with shared hyper-contexts and compact batched y descriptions."""
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
HYBRID=HERE.parent/'hybrid_spatial_channel_pilot'
sys.path.insert(0,str(HYBRID))
from hybrid_io import (SpatialCodec, FRAME, REC, Receiver, parse_stream, packetize, unpacketize,
                       make_record, spans, to_image, timed)
from hybrid_planner import Bank, Planner

CFRAME=struct.Struct('>4sBHHBBB')
U16=struct.Struct('>H')
DELTAS=(0,2,4,8,16,32,64,128)
CODE={v:k for k,v in enumerate(DELTAS) if v}


def vint(n):
    assert 0<=n<2**28
    out=bytearray()
    while n>=128:
        out.append((n&127)|128)
        n>>=7
    out.append(n)
    return bytes(out)


class Cursor:
    def __init__(self,data):
        self.data=data
        self.off=0

    def take(self,n):
        assert 0<=n<=len(self.data)-self.off,'truncated record'
        self.off+=n
        return self.data[self.off-n:self.off]

    def varint(self):
        n=0
        for j in range(4):
            b=self.take(1)[0]
            n|=(b&127)<<(j*7)
            if b<128:
                assert j==0 or b,'non-canonical varint'
                return n
        raise AssertionError('overlong varint')


@dataclass(frozen=True)
class Context:
    stop: int
    box: tuple
    raw: bytes


@dataclass(frozen=True)
class Y:
    first: int
    stop: int
    box: tuple
    context: int
    raw: bytes


@dataclass
class Plan:
    base: bytes
    contexts: list
    records: list
    grid: int = 4


def decode_legacy_fields(base):
    magic,slot,w,h=FRAME.unpack_from(base)
    assert magic==b'WSC1'
    k,d,f,ny,a,b,c,e,nz,zl,yl=REC.unpack_from(base,FRAME.size)
    assert (k,d,f,a,b)==(0,255,0,0,0)
    off=FRAME.size+REC.size
    assert len(base)==off+zl+yl
    return slot,w,h,ny,nz,base[off:off+zl],base[off+zl:],(0,0,c,e)


def legacy_plan(bank,base,keys):
    initial,raws=bank.stream(base,keys)
    _,_,_,_,nz,_,_,_=decode_legacy_fields(initial)
    zh,zw=bank.sender.z.shape[-2:]
    contexts=[]
    records=[]
    for raw in raws:
        kind,_,s,e,x0,y0,x1,y1,stop,zlen,_=REC.unpack_from(raw)
        box=x0,y0,x1,y1
        z=raw[REC.size:REC.size+zlen]
        if zlen:
            assert kind in (2,3) and stop>nz
            contexts.append(Context(stop,spans(bank.codec,kind,box,zh,zw),z))
        records.append(Y(s,e,box,len(contexts) if zlen else 0,raw[REC.size+zlen:]))
    return Plan(initial,contexts,records),initial+b''.join(raws)


def write_old(plan,reused):
    if not reused:
        # Legacy syntax embeds standalone z in each y record.
        _,_,_,_,_,_,_,box=decode_legacy_fields(plan.base)
        full=(0,0,box[2]//4,box[3]//4)
        blocks=[]
        for rec in plan.records:
            cx=plan.contexts[rec.context-1] if rec.context else None
            kind=1 if cx is None else (3 if cx.box==full else 2)
            blocks.append(make_record(kind,0,rec.first,rec.stop,rec.box,cx.stop if cx else 0,cx.raw if cx else b'',rec.raw))
        return plan.base+b''.join(blocks)
    # Real extension to the old 17-byte header: type 4 defines a context, type 5
    # uses a context ID in the dependency field. The per-cell y guard is unchanged.
    out=[plan.base]
    emitted=set()
    for rec in plan.records:
        j=rec.context
        if j and j not in emitted:
            cx=plan.contexts[j-1]
            assert 0<j<255
            out.append(make_record(4,j,0,0,cx.box,cx.stop,cx.raw,b''))
            emitted.add(j)
        out.append(make_record(5 if j else 1,j,rec.first,rec.stop,rec.box,0,b'',rec.raw))
    return b''.join(out)


def axes(w,h,grid):
    yw,yh=4*math.ceil(w/64),4*math.ceil(h/64)
    return ([i*yw//grid for i in range(grid+1)],[i*yh//grid for i in range(grid+1)])


def write_compact(plan):
    slot,w,h,ny,nz,z,y,_=decode_legacy_fields(plan.base)
    return (CFRAME.pack(b'LHY1',slot,w,h,plan.grid,ny,nz)+vint(len(z))+vint(len(y))+z+y
            +write_batch(plan.contexts,plan.records,w,h,plan.grid))


def write_batch(contexts,records,w,h,grid):
    if not records:
        assert not contexts
        return b''
    xs,ys=axes(w,h,grid)
    out=[vint(len(contexts)),vint(len(records))]
    for cx in contexts:
        a,b,c,d=cx.box
        assert 0<=a<c<=15 and 0<=b<d<=15
        out.extend((U16.pack(a|(b<<4)|(c<<8)|(d<<12)),bytes([cx.stop]),vint(len(cx.raw)),cx.raw))
    for r in records:
        a,b,c,d=r.box
        assert 0<=r.first<r.stop<=255
        assert 0<=r.context<=len(contexts) or not contexts
        delta=r.stop-r.first
        dc=CODE.get(delta,0)
        rect=xs.index(a)|(ys.index(b)<<3)|(xs.index(c)<<6)|(ys.index(d)<<9)
        out.append(U16.pack(rect|(dc<<12)))
        if not dc:
            out.append(vint(delta))
        # No record identifier or parent identifier. First encodes the expected
        # current channel depth, so duplicates and gaps cannot silently shift y.
        out.extend((vint((r.context<<8)|r.first),vint(len(r.raw)),r.raw))
    return b''.join(out)


class AdaptiveDecoder:
    def __init__(self,codec,base,target=None):
        self.rx=Receiver(codec,base,target)
        self.codec=codec
        self.target=target
        self.base=base
        self.y=self.rx.y.clone()
        self.depth=np.full(self.y.shape[-2:],self.rx.ny,dtype=np.uint16)
        self.contexts={}
        self.idx={0:self.rx.idx}

    def context(self,i,cx):
        a,b,c,d=cx.box
        assert i not in self.contexts and i>0,'duplicate context'
        assert 0<=a<c<=self.rx.zw and 0<=b<d<=self.rx.zh
        assert self.rx.nz<cx.stop<=self.rx.z.shape[1] and cx.raw
        self.contexts[i]=cx

    def output(self,r):
        a,b,c,d=r.box
        assert 0<=a<c<=self.y.size(-1) and 0<=b<d<=self.y.size(-2)
        assert self.rx.ny<=r.first<r.stop<=self.y.shape[1] and r.raw
        assert np.all(self.depth[b:d,a:c]==r.first),'invalid y dependency (gap or repeated y)'
        j=r.context
        if j not in self.idx:
            assert j in self.contexts,'undefined z dependency'
            cx=self.contexts[j]
            x0,y0,x1,y1=cx.box
            z=self.rx.z.clone()
            z[:,self.rx.nz:cx.stop,y0:y1,x0:x1]=self.codec.z_decode(cx.raw,self.rx.nz,cx.stop,y1-y0,x1-x0)
            self.idx[j]=self.codec.indices(z)
        where=(slice(None),slice(r.first,r.stop),slice(b,d),slice(a,c))
        decoded=self.codec.y_tables.decode(r.raw,self.idx[j][where].contiguous())
        if self.target is not None:
            assert torch.equal(decoded,self.target[where]),'unexpected quantized y'
        self.y[where]=decoded
        self.depth[b:d,a:c]=r.stop


def parse_compact(codec,data,target=None):
    s=Cursor(data)
    assert len(data)>=CFRAME.size
    m,slot,w,h,g,ny,nz=CFRAME.unpack(s.take(CFRAME.size))
    assert m==b'LHY1' and slot==codec.slot and g in (2,4)
    zl=s.varint(); yl=s.varint()
    z=s.take(zl); y=s.take(yl)
    xs,ys=axes(w,h,g)
    frame=FRAME.pack(b'WSC1',slot,w,h)+make_record(0,255,0,ny,(0,0,xs[-1],ys[-1]),nz,z,y)
    rx=AdaptiveDecoder(codec,frame,target)
    prev=0
    while s.off<len(data):
        nc,nr=s.varint(),s.varint()
        assert 0<=nc<=512 and 0<nr<=2048
        for i in range(1,nc+1):
            p=U16.unpack(s.take(2))[0]
            bounds=tuple((p>>j)&15 for j in (0,4,8,12))
            stop=s.take(1)[0]
            raw=s.take(s.varint())
            rx.context(i+prev,Context(stop,bounds,raw))
        prev+=nc
        for _ in range(nr):
            p=U16.unpack(s.take(2))[0]
            a,b,c,d=((p>>i)&7 for i in (0,3,6,9))
            assert 0<=a<c<=g and 0<=b<d<=g,'invalid grid rectangle'
            dc=p>>12
            assert dc<len(DELTAS)
            inc=DELTAS[dc] if dc else s.varint()
            hint=s.varint()
            ident,start=hint>>8,hint&255
            assert ident<=prev,'invalid context ID'
            y=s.take(s.varint())
            rx.output(Y(start,start+inc,(xs[a],ys[b],xs[c],ys[d]),ident,y))
    return rx


def parse_old_shared(codec,data,target=None):
    off=FRAME.size+REC.size+sum(REC.unpack_from(data,FRAME.size)[-2:])
    rx=AdaptiveDecoder(codec,data[:off],target)
    while off<len(data):
        kind,dep,first,stop,a,b,c,d,nz,zl,yl=REC.unpack_from(data,off)
        off+=REC.size
        assert off+zl+yl<=len(data)
        z,y=data[off:off+zl],data[off+zl:off+zl+yl]
        off+=zl+yl
        box=a,b,c,d
        if kind==4:
            assert not yl and first==stop==0
            rx.context(dep,Context(nz,box,z))
        elif kind in (1,5):
            assert not zl and nz==0
            assert (dep==0)==(kind==1)
            rx.output(Y(first,stop,box,dep,y))
        else:
            raise AssertionError('unexpected fixed-header record kind')
    return rx


def accounting(plan,stream,encoding):
    _,_,_,_,nz,z,y,box=decode_legacy_fields(plan.base)
    enh_z=sum(len(c.raw) for c in plan.contexts)
    enh_y=sum(len(r.raw) for r in plan.records)
    unique=set()
    repeat=0
    total_symbols=0
    overlap_symbols=0
    coverage=np.zeros((256,box[3]//4,box[2]//4),dtype=bool)
    for cx in plan.contexts:
        if cx in unique:
            repeat+=len(cx.raw)
        unique.add(cx)
        a,b,c,d=cx.box
        cells=coverage[nz:cx.stop,b:d,a:c]
        total_symbols+=cells.size
        overlap_symbols+=int(cells.sum())
        cells[:]=True
    payload=len(stream)
    packets=(payload+391)//392
    head=payload-len(z)-len(y)-enh_z-enh_y
    assert head>0
    return dict(base_y_B=len(y),base_z_B=len(z),enh_y_B=enh_y,enh_z_B=enh_z,repeated_z_B=repeat,
                overlapping_z_symbols=overlap_symbols,transmitted_z_symbols=total_symbols,
                y_records=len(plan.records),context_records=len(plan.contexts),
                physical_records=1+len(plan.records)+(len(plan.contexts) if encoding=='old_shared' else 0),
                head_B=head,packet_headers_B=8*packets,padding_B=392*packets-payload,
                payload_B=payload,packets=packets,wire_B=400*packets)


class ContextBank:
    """Caches symbol and exact CDF computations within an analyzed image."""
    def __init__(self,bank,base):
        self.bank,self.base=bank,base
        self.codec=bank.codec
        self.cells={}
        self.y_cache={}
        self.z_cache={}
        self.nz=base[1]
        _,self.z,self.idx,_=bank.sender.hyper_base(self.nz)
        self.w,self.h=bank.sender.size
        self.xs,self.ys=axes(self.w,self.h,4)

    def context(self,box,extra):
        nz=min(self.z.shape[1],self.nz+extra)
        key=box,nz
        if key not in self.z_cache:
            a,b,c,d=box
            v=self.bank.sender.z[:,self.nz:nz,b:d,a:c].contiguous()
            raw=self.codec.z_encode(v,self.nz,nz)
            decoded=self.codec.z_decode(raw,self.nz,nz,d-b,c-a)
            med=self.codec.med_cpu[:,self.nz:nz]
            assert torch.equal(decoded,(v-med).round()+med)
            z=self.z.clone()
            z[:,self.nz:nz,b:d,a:c]=decoded
            self.z_cache[key]=Context(nz,box,raw),self.codec.indices(z)
        return self.z_cache[key]

    def output(self,rec,cx=None):
        r=rec.first,rec.stop,rec.box
        k=r+(None if cx is None else cx,)
        if k not in self.y_cache:
            idx=self.idx if cx is None else self.z_cache[cx.box,cx.stop][1]
            self.y_cache[k]=self.bank.sender.y_record(*r,idx)
        return self.y_cache[k]

    def support(self,box,halo):
        a,b,c,d=box
        zh,zw=self.z.shape[-2:]
        return max(0,a//4-halo),max(0,b//4-halo),min(zw,(c+3)//4+halo),min(zh,(d+3)//4+halo)

    def groups(self,records,mode,halo):
        groups=defaultdict(list)
        for i,r in enumerate(records):
            a,b,c,d=r.box
            if mode=='global':
                support=(0,0,self.z.shape[-1],self.z.shape[-2])
            elif mode=='adjacent':
                xi=self.xs.index(a)//2; yi=self.ys.index(b)//2
                if self.xs.index(c)>2*(xi+1) or self.ys.index(d)>2*(yi+1):
                    continue
                support=self.support((self.xs[2*xi],self.ys[2*yi],self.xs[2*xi+2],self.ys[2*yi+2]),halo)
            else:
                support=self.support(r.box,halo)
            groups[(support, i if mode=='independent' else None)].append(i)
        return groups

    def optimize(self,original,mode,extra=8,halo=1):
        base=[Y(r.first,r.stop,r.box,0,self.output(r)) for r in original.records]
        if mode=='fixed':
            return Plan(original.base,[],base)
        contexts=[]
        intern={}
        for (box,_),ids in self.groups(original.records,mode,halo).items():
            cx,_=self.context(box,extra)
            trials=[]
            for i in ids:
                r=base[i]
                coded=self.output(r,cx)
                reduction=len(r.raw)-len(coded)
                if reduction>1:
                    trials.append((i,coded,reduction))
            # The context descriptor and ID varint are charged; only consider
            # reuse when the symbol savings exceed this syntax plus true z bytes.
            definition=3+len(vint(len(cx.raw)))+len(cx.raw)
            already=intern.get(cx)
            if mode=='independent':
                already=None
            if not trials or sum(t[2]-1 for t in trials)<=(definition if already is None else 0):
                continue
            j=already
            if j is None:
                contexts.append(cx)
                j=len(contexts)
                if mode!='independent':
                    intern[cx]=j
            for i,coded,_ in trials:
                r=base[i]
                base[i]=Y(r.first,r.stop,r.box,j,coded)
        return Plan(original.base,contexts,base)


def trim(plan,length):
    rec=plan.records[:length]
    old_to_new={k:i+1 for i,k in enumerate(dict.fromkeys(r.context for r in rec if r.context))}
    return Plan(plan.base,[plan.contexts[k-1] for k in old_to_new],
                [Y(r.first,r.stop,r.box,old_to_new.get(r.context,0),r.raw) for r in rec],plan.grid)
