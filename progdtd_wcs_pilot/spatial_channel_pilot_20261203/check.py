"""Audit the released forward pass, actual entropy strings and historical Kodak metrics."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms.functional import to_tensor

from spcodec import MODELS, PROG, PRIOR, SpatialCodec, packetize, unpacketize, to_image

ROOT=PRIOR.parent


def main():
    torch.set_num_threads(2)
    paths=sorted((PROG/'data/kodak').glob('kodim*.png'))
    assert len(paths)==24
    checks={}
    expected={path:digest for digest,path in (line.split(maxsplit=1) for line in (PROG/'assets.sha256').read_text().splitlines())}
    out=Path('cache/kodak')
    out.mkdir(parents=True,exist_ok=True)
    for slot,path in enumerate(MODELS):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==expected['models/'+path.name]
        codec=SpatialCodec(slot)
        net=codec.net
        net.p_latent=net.p_hyper_latent=1.
        stats=list(csv.DictReader((PROG/'results'/f'{path.name}.csv').open()))
        historical={r['image']:r for r in stats if float(r['latent_fraction'])==1}
        assert set(historical)=={p.name for p in paths}
        for p in paths:
            dst=out/f'{slot}-{p.stem}.json'
            if dst.exists():
                continue
            with Image.open(p) as im:
                resized=im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
            x=to_tensor(resized).unsqueeze(0).cuda()
            assert x.shape==(1,3,512,512) and float(x.min())>=0 and float(x.max())<=1
            patches=torch.cat([x[...,i:i+256,j:j+256] for i,j in ((0,0),(0,256),(256,0),(256,256))])
            reconstructed,yl,zl=net(patches)
            official_y=net.noisy_latent
            y,z=net.image_analysis(patches),net.hyper_latent
            assert torch.equal(official_y,net.latent.round())
            assert torch.allclose(net.noisy_hyper_latent,(z-codec.med).round()+codec.med)
            psnr=-10*math.log10(float((patches-reconstructed).square().mean()))
            mss=float(ms_ssim(patches,reconstructed,data_range=1))
            assembled=torch.cat([torch.cat([reconstructed[0],reconstructed[1]],-1),
                                 torch.cat([reconstructed[2],reconstructed[3]],-1)],-2).unsqueeze(0)
            mss_full=float(ms_ssim(x,assembled,data_range=1))
            estimated=(-yl.log2().sum()-zl.log2().sum()).item()/(512*512)
            estimated_last=(-yl[-1].log2().sum()-zl[-1].log2().sum()).item()/(256*256)
            streams=0
            max_diff=0
            for i in range(4):
                image=resized.crop(((i%2)*256,(i//2)*256,(i%2+1)*256,(i//2+1)*256))
                sender=codec.prepare(image,(net.latent[i:i+1],z[i:i+1]))
                payload,_=sender.base(y.shape[1],z.shape[1])
                assert unpacketize(packetize(payload))==payload
                rec,latent,_=codec.parse(payload,net.latent[i:i+1])
                assert torch.equal(latent,official_y[i:i+1].cpu())
                ref=to_image(reconstructed[i:i+1].clamp(0,1))
                max_diff=max(max_diff,int(np.abs(np.asarray(rec,dtype=np.int16)-np.asarray(ref,dtype=np.int16)).max()))
                streams+=len(payload)
                if i==0 and p==paths[0]:
                    (Path('examples')/f'kodak_full_m{slot}.packets').write_bytes(packetize(payload))
            record=dict(model=path.name,slot=slot,image=p.name,official_psnr=psnr,
                        official_ms_ssim=mss_full,patch_average_ms_ssim=mss,
                        estimated_bpp_all=estimated,estimated_bpp_last=estimated_last,
                        payload_bytes=streams,actual_bpp=8*streams/(512*512),
                        previous_psnr=float(historical[p.name]['psnr_db']),
                        previous_ms_ssim=float(historical[p.name]['ms_ssim']),
                        pixel_rounding_max=max_diff,y=int(y.shape[1]),z=int(z.shape[1]))
            assert abs(psnr-record['previous_psnr'])<.03, record
            assert max_diff<=2, record
            dst.write_text(json.dumps(record))
        checks[path.name]=digest
        del codec,net
        print('verified model',slot,'24 Kodak frames',flush=True)
    results=[json.loads(p.read_text()) for p in sorted(out.glob('*.json'))]
    assert len(results)==144
    csv_out=Path('kodak_audit.csv')
    with csv_out.open('w',newline='') as f:
        w=csv.DictWriter(f,results[0].keys())
        w.writeheader()
        w.writerows(results)
    Path('weight_audit.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    with torch.inference_mode():
        main()
