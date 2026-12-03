"""Byte-level ProgDTD records and 400-byte application packets."""
import copy
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from compressai.entropy_models import EntropyModel

PROG = Path('/mnt/proj/progdtd')
sys.path.insert(0, str(PROG / 'source'))
from ProgDTD import ScaleHyperpriorLightning

FRAME = struct.Struct('>4sBHH')
RECORD = struct.Struct('>BBHHHHHHHHII')
PACKET = struct.Struct('>HHHH')
PAYLOAD = 392
MODEL = PROG / 'models/Lambda=0.01 - range=[0.0-1.0]'


def packetize(data):
    count = math.ceil(len(data) / PAYLOAD)
    return b''.join(PACKET.pack(i, count, len(part), 0) + part.ljust(PAYLOAD, b'\0')
                    for i in range(count) if (part := data[i * PAYLOAD:(i + 1) * PAYLOAD]))


def unpacketize(data):
    assert len(data) % 400 == 0
    count = len(data) // 400
    parts = []
    for i in range(count):
        index, total, size, flags = PACKET.unpack_from(data, 400 * i)
        assert (index, total, flags) == (i, count, 0) and 0 < size <= PAYLOAD
        parts.append(data[400 * i + 8:400 * i + 8 + size])
    return b''.join(parts)


def record(kind, dep, box, size, start, stop, z, y):
    return RECORD.pack(kind, dep, *box, *size, start, stop, len(z), len(y)) + z + y


def read_record(data):
    header = RECORD.unpack_from(data)
    nz, ny = header[-2:]
    assert len(data) == RECORD.size + nz + ny
    return header[:-2], data[RECORD.size:RECORD.size+nz], data[RECORD.size+nz:]


def to_image(tensor):
    pixels = tensor[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
    return Image.fromarray(pixels)


class Codec:
    def __init__(self):
        self.net = torch.load(MODEL, map_location='cpu').model.cuda().eval()
        self.hyper_cpu = copy.deepcopy(self.net.hyper_synthesis).cpu().eval()
        self.eb = self.net.hyper_bottleneck
        self.gc = self.net.image_bottleneck
        self.eb.update(force=True)
        self.gc.update_scale_table(torch.exp(torch.linspace(math.log(.11), math.log(256), 64, device='cuda')), force=True)
        self.med = self.eb._get_medians().reshape(1, -1, 1, 1)
        y, z = self.analyze(Image.new('RGB', (64, 64)))
        self.channels = (y.shape[1], z.shape[1])
        assert y.shape[-2:] == (4, 4) and z.shape[-2:] == (1, 1)

    def analyze(self, image):
        return self.analyze_batch([image])

    def analyze_batch(self, images):
        x = torch.stack([to_tensor(image) for image in images]).cuda()
        h, w = x.shape[-2:]
        y = self.net.image_analysis(F.pad(x, (0, (-w) % 64, 0, (-h) % 64), mode='replicate'))
        return y, self.net.hyper_analysis(y)

    def counts(self, fractions):
        return tuple(min(n, int(n * f) + 1) for n, f in zip(self.channels, fractions))

    def hyper_index(self, nz, shape):
        i = torch.arange(nz, device='cuda', dtype=torch.int32)[None, :, None, None]
        return i.expand(shape[0], nz, *shape[-2:]).contiguous(), self.med[:, :nz].expand(shape[0], nz, *shape[-2:]).contiguous()

    def hyper_decode(self, zstrings, index, med):
        nz = index.shape[1]
        decoded = EntropyModel.decompress(self.eb, zstrings, index, means=med)
        z = (torch.round(-self.med) + self.med).expand(index.shape[0], -1, *index.shape[-2:]).clone()
        z[:, :nz] = decoded
        # Entropy indexes must match across receiver processes and across batch sizes.
        # Use a canonical per-record CPU hyper-synthesis path before quantizing scales.
        z_cpu = z.cpu()
        scales = torch.cat([self.hyper_cpu(item) for item in z_cpu.split(1)]).cuda()
        return self.gc.build_indexes(scales)

    def encode_batch(self, latent, ny, nz, start=0):
        y, z = latent
        index, med = self.hyper_index(nz, z.shape)
        zstrings = EntropyModel.compress(self.eb, z[:, :nz], index, means=med)
        scales = self.hyper_decode(zstrings, index, med)[:, start:ny].contiguous()
        prefix = y[:, start:ny].contiguous()
        ys = self.gc.compress(prefix, scales)
        assert torch.equal(self.gc.decompress(ys, scales), prefix.round())
        return list(zip(zstrings, ys))

    def decode_batch(self, data, prior=None):
        items = [read_record(d) for d in data]
        (kind, dep, x0, y0, x1, y1, w, h, start, stop) = items[0][0]
        assert all((hd[0], hd[1], *hd[6:]) == (kind, dep, w, h, start, stop) for hd, _, _ in items)
        zstrings = [z for _, z, _ in items]
        ys = [y for _, _, y in items]
        # The two-byte prefix count is serialized immediately before each z entropy string.
        nz = int.from_bytes(zstrings[0][:2], 'big')
        assert all(int.from_bytes(z[:2], 'big') == nz for z in zstrings)
        index, med = self.hyper_index(nz, (len(items), nz, math.ceil(h/64), math.ceil(w/64)))
        scales = self.hyper_decode([z[2:] for z in zstrings], index, med)
        decoded = self.gc.decompress(ys, scales[:, start:stop].contiguous())
        full = decoded.new_zeros((len(items), self.channels[0], math.ceil(h/64)*4, math.ceil(w/64)*4))
        full[:, start:stop] = decoded
        if prior is not None:
            full[:, :start] = prior[:, :start]
        images = self.net.image_synthesis(full)[..., :h, :w].clamp(0, 1)
        return [to_image(image[None]) for image in images], full

    def encode(self, image, fractions, box, kind=0, dep=255, latent=None, start=0):
        ny, nz = self.counts(fractions)
        z, y = self.encode_batch(self.analyze(image) if latent is None else latent, ny, nz, start)[0]
        return record(kind, dep, box, image.size, start, ny, nz.to_bytes(2, 'big') + z, y)
