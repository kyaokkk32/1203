"""Independent JPEG, WebP and Annex-B HEVC, including all parameter sets."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
import struct
import subprocess
import time

import numpy as np
from PIL import Image

from shared import CFG, HERE, BYTES, packetize

FFMPEG=next((HERE/'tools/imageio_ffmpeg/binaries').glob('ffmpeg-*'))
HEADER=struct.Struct('>4sBHH')
CTYPE={'jpeg':1,'webp':2,'hevc':3}
WORK=ThreadPoolExecutor(max_workers=5)


def ffmpeg(args,data):
    r=subprocess.run([str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin',*args],
                     input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False,timeout=40)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors='replace')[-1500:])
    return r.stdout


def nal_types(raw):
    return [(part[0]>>1)&63 for part in re.split(b'\x00\x00(?:\x00)?\x01',raw) if part]


def hevc_source(im):
    w,h=im.size
    pw,ph=w+w%2,h+h%2
    arr=np.asarray(im)
    if (pw,ph)!=(w,h):
        arr=np.pad(arr,((0,ph-h),(0,pw-w),(0,0)),mode='edge')
    return pw,ph,arr.tobytes()


def encode(im,method,level,prepared=None):
    start=time.perf_counter()
    if method=='hevc':
        pw,ph,rgb=prepared if prepared is not None else hevc_source(im)
        opt=['-qp',level[1:]] if level.startswith('q') else ['-crf',level[1:]]
        raw=ffmpeg(['-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{pw}x{ph}',
                    '-i','pipe:0','-frames:v','1','-c:v','libx265','-preset','ultrafast','-pix_fmt','yuv420p',
                    '-color_range','tv','-colorspace','smpte170m',*opt,'-x265-params',
                    'pools=none:frame-threads=1:keyint=1:min-keyint=1:scenecut=0:repeat-headers=1:info=0:log-level=error',
                    '-f','hevc','pipe:1'],rgb)
        types=set(nal_types(raw))
        assert {32,33,34}<=types and bool(types & set(range(16,24))),types
    else:
        buffer=BytesIO()
        im.save(buffer,method.upper(),quality=int(level))
        raw=buffer.getvalue()
    return HEADER.pack(b'WSCB',CTYPE[method],*im.size)+raw,time.perf_counter()-start


def decode(data):
    magic,kind,w,h=HEADER.unpack_from(data)
    assert magic==b'WSCB'
    raw=data[HEADER.size:]
    if kind==CTYPE['hevc']:
        buf=ffmpeg(['-threads','1','-filter_threads','1','-f','hevc','-i','pipe:0',
                    '-frames:v','1','-threads','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],raw)
        pw,ph=w+w%2,h+h%2
        arr=np.frombuffer(buf,dtype=np.uint8).reshape(ph,pw,3)[:h,:w]
        return Image.fromarray(np.ascontiguousarray(arr))
    result=Image.open(BytesIO(raw)).convert('RGB')
    assert result.size==(w,h)
    return result


def plan(im,method,limits):
    levels=CFG['traditional_grids'][method]
    prepared=hevc_source(im) if method=='hevc' else None
    futures=[WORK.submit(encode,im,method,level,prepared) for level in levels]
    options=[(level,*f.result()) for level,f in zip(levels,futures)]
    return options,{cap:best(options,cap,method) for cap in limits}


def best(options,limit,method):
    fitting=[o for o in options if len(o[1])<=limit]
    if not fitting:
        return None
    if method=='hevc':
        # For equal nominal numbers prefer QP; both ladders are evaluated independently on validation.
        return min(fitting,key=lambda o:(int(o[0][1:]),o[0].startswith('c'),-len(o[1])))
    return max(fitting,key=lambda o:o[0])
