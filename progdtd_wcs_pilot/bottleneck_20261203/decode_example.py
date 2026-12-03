"""Decode an intact example using only the serialized packets and the shared model."""
import argparse
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from codec import Codec, FRAME, RECORD, unpacketize, read_record
from experiment import C, LANCZOS, paste


@torch.inference_mode()
def decode(payload, codec):
    magic, model, w, h = FRAME.unpack_from(payload)
    assert magic == b'WCB3' and model == 2 and w>0 and h>0
    offset = FRAME.size
    images = []
    latents = []
    canvas = None
    while offset < len(payload):
        header = RECORD.unpack_from(payload, offset)
        size = RECORD.size+header[-2]+header[-1]
        raw = payload[offset:offset+size]
        (kind, dep, x0,y0,x1,y1,cw,ch,y_start,y_stop), z, y = read_record(raw)
        assert 0<=x0<x1<=w and 0<=y0<y1<=h and cw>0 and ch>0
        assert dep==255 or dep<len(images)
        if kind in (0,1,2):
            assert 0<=y_start<y_stop<=codec.channels[0]
            image_list, y_latent = codec.decode_batch([raw], latents[dep] if kind==1 else None)
            image = image_list[0]
        elif kind in (3,4):
            image = Image.open(BytesIO(y)).convert('RGB')
            y_latent = None
            assert image.size==(cw,ch)
        else:
            raise ValueError(f'Unsupported record type {kind}')
        images.append(image)
        latents.append(y_latent)
        if kind in (0,1) or (kind in (3,4) and dep==255):
            canvas = image
        else:
            assert dep==0 and canvas is not None
            scale = max(C['sides'])/max(w,h)
            target_size = (round(w*scale),round(h*scale))
            if canvas.size != target_size:
                canvas = canvas.resize(target_size,LANCZOS)
            paste(canvas,image,(x0,y0,x1,y1),(w,h))
        offset += size
    assert offset == len(payload)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('paths',type=Path,nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        codec = Codec()
        for path in args.paths:
            payload = unpacketize(path.read_bytes())
            reconstructed = decode(payload,codec)
            expected = path.with_name(path.name.removesuffix('.400b-packets.bin')+'.png')
            delta = np.abs(np.asarray(reconstructed,dtype=np.int16)-np.asarray(Image.open(expected),dtype=np.int16))
            assert delta.max()<=3, (str(path),int(delta.max()))
            print(path.name,'max rounding difference', int(delta.max()), reconstructed.size)


if __name__=='__main__':
    main()
