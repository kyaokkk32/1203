"""Exact-byte action prices and non-overlapping global and local y progressions."""
import time

import numpy as np
import torch

from hybrid_io import HC, REC, FRAME, make_record, Receiver, spans, timed, to_image


def rectangles(depth,target,xs,ys):
    """Coalesce cells of equal prior depth in the region raised by a global action."""
    pending={(j,i) for j in range(depth.shape[0]) for i in range(depth.shape[1]) if depth[j,i]<target}
    result=[]
    while pending:
        j,i=min(pending)
        first=int(depth[j,i])
        k=i+1
        while (j,k) in pending and depth[j,k]==first:
            k+=1
        l=j+1
        while all((l,n) in pending and depth[l,n]==first for n in range(i,k)):
            l+=1
        pending.difference_update((r,c) for r in range(j,l) for c in range(i,k))
        result.append((first,target,(xs[i],ys[j],xs[k],ys[l])))
    return result


class Bank:
    """Memoize actual encodings and receiver states within each analyzed image/model."""
    def __init__(self,codec,source):
        t=time.perf_counter()
        self.sender=codec.prepare(source)
        self.analyze_s=time.perf_counter()-t
        self.codec=codec
        self.encoded={}
        self.base={}
        self.rx={}
        self.rendered={}
        self.reconstructed={}
        self.z_context={}
        self.y=self.sender.rounded
        self.data=self.y.numpy()[0]

    def initial(self,ny,nz):
        if (ny,nz) not in self.base:
            data,dt=self.sender.base(ny,nz)
            self.base[ny,nz]=(data,self.analyze_s+dt)
        return self.base[ny,nz]

    def record(self,base_nz,key):
        # (first, stop, rectangle, kind, extra hyper channels)
        if (base_nz,key) not in self.encoded:
            start=time.perf_counter()
            first,stop,box,kind,dz=key
            codec=self.codec
            _,zhat,idx,_=self.sender.hyper_base(base_nz)
            z=b''
            nz=0
            if kind!=1:
                nz=min(int(zhat.shape[1]),base_nz+dz)
                assert nz>base_nz
                a,b,c,d=spans(codec,kind,box,*zhat.shape[-2:])
                context=(base_nz,nz,a,b,c,d)
                if context not in self.z_context:
                    q=self.sender.z[:,base_nz:nz,b:d,a:c].contiguous()
                    raw=codec.z_encode(q,base_nz,nz)
                    v=codec.z_decode(raw,base_nz,nz,d-b,c-a)
                    med=codec.med_cpu[:,base_nz:nz]
                    assert torch.equal(v,(q-med).round()+med)
                    merged=zhat.clone()
                    merged[:,base_nz:nz,b:d,a:c]=v
                    self.z_context[context]=raw,codec.indices(merged)
                z,idx=self.z_context[context]
            y=self.sender.y_record(first,stop,box,idx)
            self.encoded[base_nz,key]=(make_record(kind,0,first,stop,box,nz,z,y),time.perf_counter()-start)
        return self.encoded[base_nz,key]

    def stream(self,base,keys):
        initial,_=self.initial(*base)
        raws=[self.record(base[1],k)[0] for k in keys]
        return initial,raws

    def image(self,base,keys):
        initial,raws=self.stream(base,keys)
        key=(base,keys)
        if key not in self.rendered:
            if base not in self.rx:
                self.rx[base]=Receiver(self.codec,initial,self.y)
            rx=self.rx[base]
            y,depth,dec=rx.state(raws)
            signature=depth.tobytes()
            if signature not in self.reconstructed:
                self.reconstructed[signature]=timed(lambda:to_image(self.codec.raw_reconstruct(y,rx.size)))
            im,reconstruct_s=self.reconstructed[signature]
            self.rendered[key]=im,depth,dec+rx.base_s+reconstruct_s
        image,depth,dec=self.rendered[key]
        # Search time shared across alternatives. These are costs of records actually decoded,
        # so a final stream does not pay for other policies' trials at the receiver.
        return image,depth,dec,initial,raws


class Planner:
    def __init__(self,bank,spec,rois,gt=()):
        self.bank,self.spec=bank,spec
        self.base=tuple(spec['base'])
        self.n=spec['grid']
        self.step=spec['step']
        w,h=bank.sender.full[2:]
        self.xs=[i*w//self.n for i in range(self.n+1)]
        self.ys=[j*h//self.n for j in range(self.n+1)]
        self.boxes=[(self.xs[i],self.ys[j],self.xs[i+1],self.ys[j+1]) for j in range(self.n) for i in range(self.n)]
        self.cy=bank.y.size(1)
        self.energy={}
        self.utility={}
        self.roi=np.array([self.overlap(b,rois) for b in self.boxes])
        self.gt=np.array([self.overlap(b,gt) for b in self.boxes])
        self.results={}
        self.action_cache={}
        self.global_cache={}
        d=bank.data.astype(np.float32)
        for i,(a,b,c,e) in enumerate(self.boxes):
            tensor=d[:,b:e,a:c]
            score=np.minimum(np.abs(tensor),12)
            # A small occupancy term avoids zero-valued tie artifacts for very shallow groups.
            raw=np.sum(score+.02,axis=(1,2))
            self.energy[i]=np.r_[0.,np.cumsum(raw,dtype=np.float64)]
        self.area=np.asarray([(c-a)*(e-b) for a,b,c,e in self.boxes],dtype=np.float64)
        self.start=np.full(self.n*self.n,self.base[0],dtype=np.uint16)

    def overlap(self,box,roi):
        a,b,c,d=(v*16 for v in box)
        return sum(score*max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))/
                   max(1,(x1-x0)*(y1-y0)) for score,(x0,y0,x1,y1) in roi)

    def utility_gain(self,policy,depth,update):
        ids=np.flatnonzero(update>depth)
        total=0.
        for i in ids:
            e=self.energy[i][update[i]]-self.energy[i][depth[i]]
            bonus=self.roi[i]
            if policy=='oracle_gt':
                factor=.01+4*self.gt[i]
            elif policy=='roi':
                factor=.01+5*bonus
            elif policy=='spatial':
                factor=1.
            else:
                factor=1+2*bonus
            total+=float(e)*factor
        return total

    def encode_action(self,shapes,local_z):
        cache_key=shapes,local_z
        if cache_key in self.action_cache:
            return self.action_cache[cache_key]
        keys=[]
        cost=0
        search=0.
        for s,e,box in shapes:
            fixed=(s,e,box,1,0)
            raw,enc=self.bank.record(self.base[1],fixed)
            size=len(raw)
            key=fixed
            search+=enc
            if local_z and self.base[1]<self.bank.sender.z.shape[1]:
                alt=(s,e,box,2,HC['local_z_channels'])
                zraw,zenc=self.bank.record(self.base[1],alt)
                search+=zenc
                if len(zraw)<size:
                    key,size=alt,len(zraw)
            keys.append(key)
            cost+=size
        result=tuple(keys),cost,search
        self.action_cache[cache_key]=result
        return result

    def action(self,mode,depth,tile,step,local_z):
        if mode=='G':
            target=min(self.cy,int(depth.min())+step)
            update=np.maximum(depth,target)
            if not np.any(update>depth):
                return None
            shapes=tuple(rectangles(depth.reshape(self.n,self.n),target,self.xs,self.ys))
        else:
            s=int(depth[tile])
            e=min(self.cy,s+step)
            if e==s:
                return None
            update=depth.copy()
            update[tile]=e
            shapes=((s,e,self.boxes[tile]),)
        keys,cost,t=self.encode_action(shapes,local_z and mode=='L')
        return keys,cost,t,update

    def choose(self,policy,budget):
        cached=self.results.get((policy,budget))
        if cached is not None:
            return cached
        data,base_s=self.bank.initial(*self.base)
        if len(data)>budget:
            result=None,(),len(data),base_s
        else:
            free=budget-len(data)
            if policy=='global':
                raw_path,depth,counts,t=self.global_best(free)
            else:
                raw_path,depth,counts,t,_=self.greedy(policy,free)
            if policy in ('hybrid','hybrid_z'):
                g,gd,gc,gt=self.global_best(free)
                if self.utility_gain(policy,self.start,gd)>self.utility_gain(policy,self.start,depth):
                    raw_path,depth,counts=g,gd,gc
                t+=gt
            result=raw_path,counts,len(data),base_s+t
        self.results[policy,budget]=result
        return result

    def global_best(self,left):
        if left not in self.global_cache:
            first=self.base[0]
            # Aggregate contiguous ranges into one rANS record when no cell was locally advanced.
            ladder=sorted({*range(first+4,self.cy,4),min(first+2,self.cy),self.cy})
            chosen=None
            t=0.
            # Entropy cost is normally monotone over prefix lengths. Confirm the adjacent
            # bracket by measuring the selected stream rather than relying on theoretical bpp.
            low,high=0,len(ladder)-1
            while low<=high:
                mid=(low+high)//2
                e=ladder[mid]
                r=(first,e,self.bank.sender.full,1,0)
                raw,enc=self.bank.record(self.base[1],r)
                t+=enc
                if len(raw)<=left:
                    chosen=r
                    low=mid+1
                else:
                    high=mid-1
            if chosen:
                answer=(chosen,),np.full_like(self.start,chosen[1]),('G',),t
            else:
                answer=(),self.start.copy(),(),t
            self.global_cache[left]=answer
        return self.global_cache[left]

    def greedy(self,policy,left):
        depth=self.start.copy()
        keys=[]
        actions=[]
        tested={}
        allow_global=policy in ('global','hybrid','hybrid_z')
        allow_local=policy!='global'
        local_z=policy=='hybrid_z'
        while left>REC.size+3:
            candidates=[]
            if allow_global:
                # Test the configured group first and a shorter global tail if it is denied.
                gs=tuple(dict.fromkeys((self.step,max(2,self.step//2),4)))
                for step in gs:
                    a=self.action('G',depth,-1,step,False)
                    if a is None:
                        continue
                    k,c,t,d=a
                    tested[k]=t
                    if c<=left:
                        value=self.utility_gain(policy,depth,d)
                        candidates.append((value/c,value,-c,1,k,d))
                        if policy=='global':
                            break
            if allow_local:
                for i in range(len(depth)):
                    if policy=='roi' and self.roi[i]<=0:
                        continue
                    if policy=='oracle_gt' and self.gt[i]<=0:
                        continue
                    a=self.action('L',depth,i,self.step,local_z)
                    if a is None:
                        continue
                    k,c,t,d=a
                    tested[k]=t
                    if c<=left:
                        value=self.utility_gain(policy,depth,d)
                        candidates.append((value/c,value,-c,0,k,d))
            if not candidates:
                break
            _,_,nc,ismacro,k,d=max(candidates,key=lambda a:a[:4])
            assert nc<0 and np.any(d>depth)
            keys.extend(k)
            left+=nc
            depth=d
            actions.append('G' if ismacro else 'L')
        return tuple(keys),depth,tuple(actions),sum(tested.values()),left
