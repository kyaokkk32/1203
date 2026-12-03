"""Independent packet reassembly, decoder replay, and output invariants."""
import json

import numpy as np
from PIL import Image
import torch

from hybrid_io import *


@torch.inference_mode()
def main():
    setup()
    codecs={}
    result=[]
    for p in sorted((HERE/'examples').glob('*.packets')):
        packed=p.read_bytes()
        data=unpacketize(packed)
        assert data==p.with_suffix('.payload').read_bytes()
        slot=FRAME.unpack_from(data)[1]
        if slot not in codecs:
            codecs[slot]=SpatialCodec(slot)
        rx,records=parse_stream(codecs[slot],data)
        im,depth,_=rx.image(records)
        expected=np.asarray(Image.open(p.with_suffix('.png')),dtype=np.int16)
        diff=int(np.abs(np.asarray(im,dtype=np.int16)-expected).max())
        assert diff<=2,(p.name,diff)
        depth_path=p.with_name(f'{p.stem}_depth.npy')
        if depth_path.exists():
            assert np.array_equal(depth,np.load(depth_path))
        if p.name.startswith('test_8p_'):
            assert len(packed)//HC['packet_B']<=8
        result.append(dict(example=p.name,payload_B=len(data),packets=len(packed)//HC['packet_B'],
                           extra_records=len(records),max_pixel_delta=diff))
    assert len(result)>=12
    assert len(list((HERE/'cache'/'val').glob('*.json')))==200
    assert len(list((HERE/'cache'/'test').glob('*.json')))==600
    paths=('HYBRID_RESULTS.md','rate_detection_quality.csv','camera_paired_ci.csv','subgroup_results.csv',
           'z_ablation_per_image.csv','z_ablation_summary.csv','near_equal_actual_bytes.csv',
           'figures/packet_recall.png','figures/hybrid_record_sequence.png','run.sh','frozen_hybrid.json')
    for p in paths:
        assert (HERE/p).stat().st_size>0,p
    atomic(HERE/'example_verification.json',result)
    print('verified',len(result),'packet streams and complete cohort files')

if __name__=='__main__':
    main()
