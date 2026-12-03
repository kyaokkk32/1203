"""Inspect the transmitted packets, decode examples and render the latent footprint."""
from collections import defaultdict
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from conventional import decode
from shared import HERE, setup
from spcodec import FRAME, REC, SpatialCodec, unpacketize


def render():
    folder=HERE/'examples'
    sample=unpacketize((folder/'smoke_grid4_group16_0z.packets').read_bytes())
    base=REC.unpack_from(sample,FRAME.size)
    record=REC.unpack_from(sample,FRAME.size+REC.size+base[-2]+base[-1])
    _,_,first,stop,a,b,c,d,_,_,_=record
    views=['smoke_original_256.png','smoke_base.png','smoke_grid4_group16_0z.png',
           'smoke_grid4_group16_0z_accumulated.png','smoke_grid4_group16_0z_absolute_change.png']
    titles=['Source pixels','Global base','First added y group','Second group appended','Absolute change ×4']
    fig,axs=plt.subplots(2,3,figsize=(11,6))
    for i,(name,title) in enumerate(zip(views,titles)):
        ax=axs.flat[i]
        im=Image.open(folder/name)
        ax.imshow(im,cmap='magma',vmin=0,vmax=255) if i==4 else ax.imshow(im)
        x0,y0=min(im.width,16*a),min(im.height,16*b)
        x1,y1=min(im.width,16*c),min(im.height,16*d)
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#42fed6',linewidth=1.8))
        ax.set_title(title)
        ax.axis('off')
    axs.flat[5].axis('off')
    axs.flat[5].text(.03,.85,f'Latent tile ({a}, {b}) to ({c}, {d})\n'
                     f'First channel group {first}–{stop-1}\n'
                     'Outline is the nominal footprint.\n'
                     'Decoder influence can cross it.',va='top',fontsize=11,linespacing=1.6)
    fig.tight_layout()
    fig.savefig(HERE/'figures'/'latent_spatial_example.png',dpi=160)
    plt.close(fig)


def check():
    setup()
    codecs={}
    results=[]
    for p in sorted((HERE/'examples').glob('*.packets')):
        packet=p.read_bytes()
        raw=unpacketize(packet)
        max_diff=None
        if raw[:4]==b'WSC1':
            slot=FRAME.unpack_from(raw)[1]
            if slot not in codecs:
                codecs[slot]=SpatialCodec(slot)
            image,_,_=codecs[slot].parse(raw)
        else:
            image=decode(raw)
        expected=p.with_suffix('.png')
        if ('smoke_grid4_group16_' in p.name):
            expected=p.with_name(p.stem+'_accumulated.png')
        if expected.exists():
            diff=np.abs(np.asarray(image,dtype=np.int16)-np.asarray(Image.open(expected).convert('RGB'),dtype=np.int16))
            max_diff=int(diff.max())
            assert max_diff<=2,(p,max_diff)
        results.append(dict(name=p.name,packets=len(packet)//400,effective_B=len(raw),max_raster_difference=max_diff))
    (HERE/'example_stream_verification.json').write_text(json.dumps(results,indent=2))
    render()


if __name__=='__main__':
    with torch.inference_mode():
        check()
