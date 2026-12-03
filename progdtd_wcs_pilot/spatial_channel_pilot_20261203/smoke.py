import numpy as np
import torch
from PIL import Image
from ultralytics.data.loaders import LoadPilAndNumpy

from conventional import encode,decode,nal_types,HEADER
from shared import (cohort,setup,collect,detector,fit,detections,digest_frame,HERE,packetize)
from spatial import smoke_spatial
from spcodec import SpatialCodec,unpacketize


@torch.inference_mode()
def main():
    setup()
    model=SpatialCodec(0)
    md=detector()
    test=Image.new('RGB',(256,193),(250,32,10))
    pil=LoadPilAndNumpy._single_check(test)
    assert tuple(pil[0,0])==(10,32,250)
    detections(md,[test])
    prepared=md.predictor.preprocess([pil])
    assert torch.allclose(prepared[0,:,320,320].float().cpu(),torch.tensor([250,32,10])/255,atol=1e-5)
    def work(scene,row,example):
        states=smoke_spatial(model,md,scene,row,example)
        ref=fit(scene.original,256)
        frames=[]
        metadata=[]
        for method,level in [('jpeg',14),('webp',18),('hevc','q48'),('hevc','c48')]:
            raw,enc=encode(ref,method,level)
            assert unpacketize(packetize(raw))==raw
            from shared import timed
            im,dec=timed(decode,raw)
            assert im.size==ref.size
            frames.append(im)
            metadata.append((method,enc,dec,len(raw)))
            if example:
                (HERE/'examples'/f'smoke_{method}_{level}.packets').write_bytes(packetize(raw))
                if method=='hevc':
                    (HERE/'examples'/f'smoke_hevc_{level}.hevc').write_bytes(raw[HEADER.size:])
        for p,im,(m,enc,dec,n) in zip(detections(md,frames),frames,metadata):
            states.append(digest_frame(scene,p,im.size,im,ref,enc,dec,n,method=m,real_stream=1,side=256))
        return states
    collect('smoke','smoke',work)
    print('Verified RGB->BGR loader, normalized RGB tensor, packets and accumulated latent integers.',flush=True)


if __name__=='__main__':
    main()
