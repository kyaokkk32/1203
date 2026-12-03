import json
import torch
from PIL import Image
import numpy as np

from shared import HERE, MODELS, setup
from spcodec import SpatialCodec, unpacketize, REC, FRAME

def check():
    setup()
    samples=[HERE/'examples/smoke_grid4_group16_0z.packets',HERE/'examples/smoke_grid4_group16_8z.packets']
    report=[]
    for m in range(len(MODELS)):
        model=SpatialCodec(m)
        image=Image.open(HERE/'examples/smoke_original_256.png').convert('RGB')
        sender=model.prepare(image)
        zraw,zhat,idx,_=sender.hyper_base(3)
        official_idx=model.gc.build_indexes(model.hyper_cpu(zhat).cuda())
        assert torch.equal(idx,official_idx.cpu())
        old_y=model.gc.compress(sender.y[:,:4],official_idx[:,:4].contiguous())[0]
        assert old_y==sender.y_record(0,4,sender.full,idx)
        old_z_shape=sender.z[:,:3].cuda()
        k,med=model.hyper_index(3,old_z_shape.shape)
        entropy=model.eb
        from spcodec import EntropyModel
        assert zraw==EntropyModel.compress(entropy,old_z_shape,k,means=med)[0]
        data,_=sender.base(4,3)
        model.parse(data,sender.rounded)
        if m==0:
            for sample in samples:
                data=unpacketize(sample.read_bytes())
                decoded,latent,_=model.parse(data)
                expected=Image.open(sample.with_name(sample.stem+'_accumulated.png'))
                observed=np.abs(np.asarray(expected,dtype=np.int16)-np.asarray(decoded,dtype=np.int16))
                assert observed.max()<=2,(sample,observed.max())
        report.append(dict(model=m,identical_cdf_indexes=True,identical_yz_bytes=True))
    (HERE/'rans_equivalence.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    with torch.inference_mode():
        check()
