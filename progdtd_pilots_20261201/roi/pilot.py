"""Encode fixed-grid upgrades with ProgDTD and measure all 16 decoded tile combinations."""
import argparse
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor
from compressai.entropy_models import EntropyModel

PROJ = Path('/mnt/proj/progdtd')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ / 'source'))
from ProgDTD import ScaleHyperpriorLightning

WEIGHTS = HERE / 'ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
WEIGHT_HASH = 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
CODEC = PROJ / 'models' / 'Lambda=0.01 - range=[0.0-1.0]'
BASE, UPGRADE = .04, .55


def load_models():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == WEIGHT_HASH
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=91)
    detector.load_state_dict(torch.load(WEIGHTS, map_location='cpu'))
    loaded = torch.load(CODEC, map_location='cpu')
    net = loaded.model.cuda().eval()
    net.hyper_bottleneck.update(force=True)
    table = torch.exp(torch.linspace(math.log(.11), math.log(256), 64, device='cuda'))
    net.image_bottleneck.update_scale_table(table, force=True)
    return net, detector.cuda().eval()


def pack(net, x, fraction):
    """Encode only retained channels; decode both entropy strings before reconstruction."""
    height, width = x.shape[-2:]
    padded = F.pad(x, (0, (-width) % 64, 0, (-height) % 64), mode='replicate')
    y = net.image_analysis(padded)
    z = net.hyper_analysis(y)
    ny = min(y.size(1), int(y.size(1) * fraction) + 1)
    nz = min(z.size(1), int(z.size(1) * fraction) + 1)
    eb, gc = net.hyper_bottleneck, net.image_bottleneck
    z_indexes = torch.arange(nz, device='cuda', dtype=torch.int32)[None, :, None, None].expand_as(z[:, :nz]).contiguous()
    med = eb._get_medians().reshape(1, -1, 1, 1)
    zmed = med[:, :nz].expand_as(z[:, :nz]).contiguous()
    zstrings = EntropyModel.compress(eb, z[:, :nz], z_indexes, means=zmed)
    zhat = EntropyModel.decompress(eb, zstrings, z_indexes, means=zmed)
    # The reference retains EB quantization of zeroed hyper tails, including their learned medians.
    padded_zhat = (torch.round(-med) + med).expand_as(z).clone()
    padded_zhat[:, :nz] = zhat
    scales = net.hyper_synthesis(padded_zhat)[:, :ny]
    yidx = gc.build_indexes(scales)
    ystr = gc.compress(y[:, :ny], yidx)
    yhat = gc.decompress(ystr, yidx)
    assert torch.equal(yhat, torch.round(y[:, :ny]))
    assert torch.allclose(zhat, (z[:, :nz] - zmed).round() + zmed)
    full = torch.zeros_like(y)
    full[:, :ny] = yhat
    rec = net.image_synthesis(full)[..., :height, :width].clamp(0, 1)
    # Independent records: 1B tile id, 1B level, 2B height, 2B width, 4B z length, 4B y length.
    return rec, [(zz, yy) for zz, yy in zip(zstrings, ystr)]


def record(tile_id, fraction, height, width, parts):
    zz, yy = parts
    return struct.pack('>BBHHII', tile_id, round(fraction * 100), height, width, len(zz), len(yy)) + zz + yy


def detections(detector, images):
    preds = detector(list(images))
    result = []
    for pred in preds:
        keep = pred['scores'] >= .18
        boxes = pred['boxes'][keep].cpu().tolist()
        scores = pred['scores'][keep].cpu().tolist()
        labels = pred['labels'][keep].cpu().tolist()
        result.append([[*[round(v, 3) for v in b], int(c), round(s, 5)] for b, c, s in zip(boxes, labels, scores)])
    return result


def vimeo_files(n):
    data = PROJ / 'data/vimeo_triplet'
    ids = sorted(set((data / 'tri_testlist.txt').read_text().split()))
    random.Random(12201).shuffle(ids)
    entries, seen = [], set()
    for seq in ids:
        if seq.split('/')[0] in seen:
            continue
        seen.add(seq.split('/')[0])
        p = data / 'sequences' / seq / 'im2.png'
        if p.is_file():
            entries.append((seq, p))
    if len(entries) < n:
        # Keep one frame per triplet, and identify source folder to permit grouped evaluation.
        used = {s for s, _ in entries}
        entries += [(s, data / 'sequences' / s / 'im2.png') for s in ids if s not in used]
    return entries[:n]


def prepare_image(path, kind):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    if kind == 'kodak':
        # Fixed aspect ratio preserved and shape divisible by two.
        target = (384, 256) if w > h else (256, 384)
        im = im.resize(target, Image.Resampling.LANCZOS)
    x = to_tensor(im).unsqueeze(0).cuda()
    return x, [w, h]


def process(net, detector, path, key, kind, save_records):
    x, orig_size = prepare_image(path, kind)
    h, w = x.shape[-2:]
    ymid, xmid = h // 2, w // 2
    regions = [(0, 0, xmid, ymid), (xmid, 0, w, ymid), (0, ymid, xmid, h), (xmid, ymid, w, h)]
    ref = detections(detector, x)[0]
    tiny = F.interpolate(x, size=(max(8, h // 6), max(8, w // 6)), mode='area')
    weak = detections(detector, F.interpolate(tiny, (h, w), mode='bilinear', align_corners=False))[0]
    base, base_raw = pack(net, x, BASE)
    batch = torch.cat([x[..., y0:y1, x0:x1] for x0, y0, x1, y1 in regions])
    enhanced, raw = pack(net, batch, UPGRADE)
    frame_header = struct.pack('>4sHH', b'ROI1', w, h)
    streams = [frame_header + record(255, BASE, h, w, base_raw[0])]
    streams.extend(record(i, UPGRADE, ymid, xmid, s) for i, s in enumerate(raw))
    if save_records:
        for i, data in enumerate(streams):
            (HERE / f'example-{kind}-{i}.bin').write_bytes(data)
    states, feats = [], []
    for j, (x0, y0, x1, y1) in enumerate(regions):
        raw_tile = x[..., y0:y1, x0:x1]
        base_tile = base[..., y0:y1, x0:x1]
        g = raw_tile.mean(1)
        edges = .5 * ((g[..., 1:] - g[..., :-1]).abs().mean() + (g[:, 1:] - g[:, :-1]).abs().mean())
        feats.append([float(raw_tile.std()), float((raw_tile-base_tile).square().mean()), float(edges)])
    for mask in range(16):
        v = base.clone()
        for j, (x0, y0, x1, y1) in enumerate(regions):
            if mask & 1 << j:
                v[..., y0:y1, x0:x1] = enhanced[j]
        states.append(v[0])
    groups = [detections(detector, states[i:i + 4]) for i in range(0, 16, 4)]
    return dict(id=key, path=str(path), native_size=orig_size, width=w, height=h,
                regions=regions, original=ref, weak=weak, states=sum(groups, []),
                record_bytes=list(map(len, streams)), tile_features=feats)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['vimeo','kodak'], default='vimeo')
    ap.add_argument('--n', type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    net, detector = load_models()
    files = vimeo_files(a.n) if a.kind == 'vimeo' else [(p.stem, p) for p in sorted((PROJ/'data/kodak').glob('kodim*.png'))][:a.n]
    out = HERE / (a.kind + '-decoded.jsonl')
    done = set()
    if out.exists():
        done = {json.loads(line)['id'] for line in out.read_text().splitlines() if line.strip()}
    print(a.kind, len(files), 'resume', len(done), flush=True)
    with out.open('a') as f:
        for k, (key, p) in enumerate(files):
            if key in done:
                continue
            row = process(net, detector, p, key, a.kind, k == 0)
            print(json.dumps(row, separators=(',', ':')), file=f, flush=True)
            if k % 8 == 0:
                print(k+1, key, row['record_bytes'], flush=True)


if __name__ == '__main__':
    main()
