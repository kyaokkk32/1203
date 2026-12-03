"""Run durable, camera-paired WCS experiments from the published pilot manifest."""
import json
import math
import sys
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from codec import Codec, FRAME, RECORD, PAYLOAD, packetize, unpacketize, read_record, record

ROOT = Path('/mnt/proj/progdtd_wcs_pilot')
sys.path.insert(0, str(ROOT))
from analyze_regions import boxes_for, matched, predictions

C = json.loads(Path('config.json').read_text())
CAPS = C['budgets_packets']
FRACTIONS = list(map(tuple, C['fractions_y_z']))
SIDES = C['sides']
ROWS = json.loads((ROOT/'manifest.json').read_text())['rows']
ORIGINAL = {r['file_name']: r['original'] for r in map(json.loads, (ROOT/'results/mdv6c_all.jsonl').read_text().splitlines())}
EMPTY = {'boxes': [], 'scores': [], 'classes': []}
LANCZOS = Image.Resampling.LANCZOS


def split_rows(split):
    if split == 'smoke':
        val = [r for r in ROWS if r['split'] == 'val']
        groups = list(dict.fromkeys(r['group'] for r in val))
        return [r for g in groups for r in [x for x in val if x['group'] == g][:4]]
    return [r for r in ROWS if r['split'] == split]


def fit(image, side):
    scale = side / max(image.size)
    return image.resize(tuple(max(1, round(v*scale)) for v in image.size), LANCZOS)


def timed(call, *args, **kwargs):
    start = time.perf_counter()
    result = call(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def quality(image, reference):
    # Gaussian-window RGB SSIM (11x11, sigma=1.5) and pixel RGB PSNR.
    assert image.size == reference.size
    a = np.asarray(image, dtype=np.float32)
    b = np.asarray(reference, dtype=np.float32)
    mse = np.mean(np.square(a-b), dtype=np.float64)
    if not mse:
        return {'psnr': None, 'ssim': 1.0, 'lossless_pixels': 1}
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb = blur(a*a)-ma*ma, blur(b*b)-mb*mb
    cov = blur(a*b)-ma*mb
    ssim = (2*ma*mb+6.5025)*(2*cov+58.5225) / ((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))
    return {'psnr': 10*math.log10(65025/mse), 'ssim': float(ssim.mean()), 'lossless_pixels': 0}


def detections(detector, images):
    result = []
    for j in range(0, len(images), 8):
        batch = images[j:j+8]
        for p in detector.predict(batch, imgsz=C['receiver_size'], rect=False,
                                  conf=C['ap_export_confidence'], device=0, verbose=False):
            result.append({'boxes': p.boxes.xyxy.cpu().tolist(), 'scores': p.boxes.conf.cpu().tolist(),
                           'classes': p.boxes.cls.int().cpu().tolist()})
    return result


class Scene:
    def __init__(self, row):
        self.row = row
        self.original = Image.open(ROOT/'images'/row['file_name']).convert('RGB')
        self.native = self.original.size
        self.boxes = boxes_for(row)
        self.small = {i for i, (_, _, w, h) in enumerate(row['boxes'])
                      if w*h/(row['width']*row['height']) <= C['small_max_area_fraction']}
        self.ref = ORIGINAL[row['file_name']]
        self.orig_hits = self.hits(self.ref, self.native)[0]
        self.missed = set(range(len(self.boxes))) - self.orig_hits
        self.quality_ref = fit(self.original, max(SIDES))

    def pred(self, p, size, threshold):
        return predictions(p, size[0]/self.row['width'], size[1]/self.row['height'], threshold)

    def hits(self, p, size, threshold=C['confidence']):
        return matched(self.boxes, self.pred(p, size, threshold))

    def metrics(self, p=EMPTY, size=None, base_hits=None, **fields):
        size = self.native if size is None else size
        hits, outcomes = self.hits(p, size)
        _, ap = self.hits(p, size, C['ap_export_confidence'])
        compressed_missed = self.orig_hits - base_hits if base_hits is not None else set()
        bytes_ = fields.get('bytes', 0)
        pkts = math.ceil(bytes_/PAYLOAD)
        return dict(n_gt=len(self.boxes), tp=len(hits), fp=len(outcomes)-len(hits), fn=len(self.boxes)-len(hits),
                    n_small=len(self.small), tp_small=len(hits & self.small), outcomes=ap,
                    n_natural=len(self.missed), natural_recovered=len(hits & self.missed),
                    n_original=len(self.orig_hits), original_retained=len(hits & self.orig_hits),
                    n_compression=len(compressed_missed), compression_recovered=len(hits & compressed_missed),
                    n_base_natural_missed=len(self.missed-base_hits) if base_hits is not None else 0,
                    newly_natural_recovered=len(hits & (self.missed-base_hits)) if base_hits is not None else 0,
                    packets=pkts, wire_bytes=pkts*400, **fields)

    def header(self):
        return FRAME.pack(b'WCB3', 2, *self.native)

    def canvas_quality(self, image):
        return quality(image.resize(self.quality_ref.size, LANCZOS), self.quality_ref)


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')))
    temp.replace(path)


def examples(scene, prefix, image, detection, data=None):
    out = Path('examples')
    out.mkdir(exist_ok=True)
    image.save(out/f'{prefix}.png')
    annotated = image.copy()
    pen = ImageDraw.Draw(annotated)
    for x0,y0,x1,y1 in scene.boxes:
        pen.rectangle((x0*image.width/scene.row['width'], y0*image.height/scene.row['height'],
                       x1*image.width/scene.row['width'], y1*image.height/scene.row['height']), outline='lime', width=2)
    for score, box in predictions(detection, 1, 1):
        pen.rectangle(box, outline='red', width=2)
        pen.text(tuple(box[:2]), f'{score:.2f}', fill='red')
    annotated.save(out/f'{prefix}_detection.png')
    if data:
        packets = packetize(data)
        assert unpacketize(packets) == data
        (out/f'{prefix}.payload.bin').write_bytes(data)
        (out/f'{prefix}.400b-packets.bin').write_bytes(packets)


def baseline(scene, codec, detector, example, wanted=None):
    native_receiver = detections(detector, [scene.original])[0]
    out = [scene.metrics(scene.ref, method='original', side=0, served=1),
           scene.metrics(native_receiver, method='original_receiver', side=0, served=1)]
    if example:
        examples(scene, 'original', scene.original, scene.ref)
    for side in SIDES:
        frame = fit(scene.original, side)
        box = (0, 0, *scene.native)
        latent, analyze_s = timed(codec.analyze, frame)
        frames, states = [frame], [{'method':'resize', 'served':1, 'ssim':1.0, 'lossless_pixels':1,
                                     **{f'native_{k}':v for k,v in scene.canvas_quality(frame).items()}}]
        for f in FRACTIONS:
            if wanted is not None and (side,f) not in wanted and f != (1,1):
                continue
            raw, enc = timed(codec.encode, frame, f, box, latent=latent)
            stream = scene.header()+raw
            if example:
                assert unpacketize(packetize(stream)) == stream
            (decoded, reconstructed), dec = timed(codec.decode_batch, [stream[FRAME.size:]])
            ny, nz = codec.counts(f)
            if example:
                assert torch.equal(reconstructed[:, :ny], latent[0][:, :ny].round())
            image = decoded[0]
            _, z, y = read_record(raw)
            frames.append(image)
            states.append(dict(method='progdtd', served=1, y=ny, z=nz, fractions=list(f), bytes=len(stream),
                               z_bytes=len(z)-2, y_bytes=len(y), metadata_bytes=FRAME.size+RECORD.size+2,
                               encode_s=enc+analyze_s, decode_s=dec, **quality(image, frame),
                               **{f'native_{k}':v for k,v in scene.canvas_quality(image).items()}))
            if example and f in [(1,1), (.04,.04)]:
                name = f'prog_{side}_{ny}y_{nz}z'
                examples(scene, name, image, detections(detector, [image])[0], stream)
        for p, state in zip(detections(detector, frames), states):
            out.append(scene.metrics(p, frame.size, side=side, **state))
    return out


def traditional_inputs(scene, base_image, method):
    # Search a fixed encoder-quality ladder from the top; encoder bit length can be nonmonotone.
    kind = {'jpeg':3, 'webp':4, 'jpeg_roi':3}[method]
    fmt = 'WEBP' if method == 'webp' else 'JPEG'
    full = (0,0,*scene.native)
    regions = []
    if method == 'jpeg_roi':
        for score, b in predictions(scene.ref, 1, 1, C['roi_confidence']):
            box = expanded_box(b, scene.native, 1.3)
            if box:
                regions.append((box, scene.original.crop(box)))
    else:
        regions = [(full, base_image)]
    return regions, kind, fmt


def expanded_box(box, size, factor):
    a,b,c,d = box
    x, y = (a+c)/2, (b+d)/2
    dx, dy = (c-a)*factor/2, (d-b)*factor/2
    box = (max(0,math.floor(x-dx)), max(0,math.floor(y-dy)),
           min(size[0],math.ceil(x+dx)), min(size[1],math.ceil(y+dy)))
    return box if box[2] > box[0] and box[3] > box[1] else None


def intersection(box, other):
    return max(0, min(box[2],other[2])-max(box[0],other[0])) * max(0,min(box[3],other[3])-max(box[1],other[1]))


def paste(image, patch, box, native):
    edges = tuple(round(v*image.size[i%2]/native[i%2]) for i,v in enumerate(box))
    w,h = edges[2]-edges[0],edges[3]-edges[1]
    if w and h:
        image.paste(patch.resize((w,h), LANCZOS), edges[:2])


def candidates(scene, codec, frame):
    w,h = scene.native
    boxes = [(x*w//4,y*h//4,(x+1)*w//4,(y+1)*h//4) for y in range(4) for x in range(4)]
    # Native crop bounds and dimensions are both sent. Batch only equal-shaped crops.
    crops = [scene.original.crop(box) for box in boxes]
    by_size = defaultdict(list)
    for i, crop in enumerate(crops):
        by_size[crop.size].append(i)
    ny,nz = codec.counts(C['region_fractions'])
    trials = {}
    for indices in by_size.values():
        def encode():
            return codec.encode_batch(codec.analyze_batch([crops[i] for i in indices]), ny, nz)
        parts, enc = timed(encode)
        for i, (z,y) in zip(indices, parts):
            raw = record(2, 0, boxes[i], crops[i].size, 0, ny, nz.to_bytes(2,'big')+z, y)
            trials[i] = {'raw':raw, 'enc':enc/len(indices), 'box':boxes[i]}
    rois = [(score, expanded_box(b, scene.native, 1.3)) for score,b in predictions(scene.ref, 1, 1, C['roi_confidence'])]
    for i,item in trials.items():
        box = boxes[i]
        area = crops[i].width*crops[i].height
        item['roi'] = sum(score*intersection(box,b)/area for score,b in rois if b)
        gray = np.asarray(crops[i].convert('L').resize((80,80),LANCZOS), dtype=np.float32)
        item['explore'] = float((np.abs(np.diff(gray,axis=0)).mean()+np.abs(np.diff(gray,axis=1)).mean())/2)
        item['oracle'] = sum((2 if j in scene.missed else 1) * intersection(box,b)/
                             max(1,(b[2]-b[0])*(b[3]-b[1])) for j,b in enumerate(scene.boxes))
    return trials


def greedy(trials, capacity, strategy, used=(), extra_limit=None):
    order = sorted((i for i,item in trials.items() if i not in used and
                    (strategy != 'explore' or not item['roi']) and item[strategy] > 0),
                   key=lambda i: (-trials[i][strategy]/len(trials[i]['raw']), i))
    selected = []
    limit = capacity if extra_limit is None else min(capacity, extra_limit)
    for i in order:
        cost = len(trials[i]['raw'])
        if cost <= limit:
            selected.append(i)
            limit -= cost
    return selected


def region(scene, codec, detector, selection, split, example):
    outputs = []
    for spec in selection:
        side, fractions = spec['side'], tuple(spec['fractions'])
        frame = fit(scene.original, side)
        full = (0,0,*scene.native)
        latent, analyze_s = timed(codec.analyze, frame)
        base_raw, base_enc = timed(codec.encode, frame, fractions, full, latent=latent)
        (base_images, base_latent), base_dec = timed(codec.decode_batch, [base_raw])
        base = base_images[0]
        if example:
            examples(scene, f'{split}_original', scene.original, scene.ref)
        base_len = FRAME.size+len(base_raw)
        ny,nz = codec.counts(fractions)
        max_left = max(CAPS)*PAYLOAD-base_len
        trials = candidates(scene,codec,frame) if max_left >= RECORD.size else {}
        trial_s = sum(t['enc'] for t in trials.values())
        increments = []
        increment_trial_s = 0.0
        for fy in sorted(set(f[0] for f in FRACTIONS if f[0]>fractions[0])):
            target = codec.counts((fy, fractions[1]))[0]
            raw, enc = timed(codec.encode, frame, (fy, fractions[1]), full,
                             kind=1, dep=0, latent=latent, start=ny)
            increment_trial_s += enc
            if len(raw)<=max_left:
                increments.append((target, raw, enc))
        images, states, keys = [], {}, {}
        def register(key, image, data, enc, dec, count=0):
            if key not in keys:
                keys[key] = len(images)
                images.append(image)
                states[key] = (data, enc, dec, count)
            return key
        base_key = register(('base',), base, scene.header()+base_raw, base_enc+analyze_s, base_dec)
        encoded_trad = {}
        plan = []
        for cap in CAPS:
            left = cap*PAYLOAD-base_len
            if left >= 0:
                plan.append((cap,'base',base_key,base_enc+analyze_s))
                fitting = [x for x in increments if len(x[1])<=left]
                uniform_enc = base_enc+analyze_s+increment_trial_s
                if fitting:
                    target, raw, enc = max(fitting)
                    key = ('uniform',target)
                    if key not in keys:
                        (rec, full_y), dec = timed(codec.decode_batch,[raw],base_latent)
                        if example:
                            assert torch.equal(full_y[:,:target], latent[0][:,:target].round())
                        register(key,rec[0],scene.header()+base_raw+raw,base_enc+analyze_s+enc,base_dec+dec)
                    plan.append((cap,'uniform',key,uniform_enc))
                else:
                    plan.append((cap,'uniform',base_key,uniform_enc))
                profiles = {'roi':greedy(trials,left,'roi'), 'explore':greedy(trials,left,'explore'),
                            'oracle_gt_greedy':greedy(trials,left,'oracle')}
                shares = C['mixed_roi_shares'] if split in ('val','smoke') else [spec['mixed_roi_share']]
                for share in shares:
                    roi = greedy(trials,left,'roi',extra_limit=int(left*share))
                    rest = left-sum(len(trials[i]['raw']) for i in roi)
                    explore = greedy(trials,rest,'explore')
                    rest -= sum(len(trials[i]['raw']) for i in explore)
                    profiles[f'mixed_{share:g}'] = roi+explore+greedy(trials,rest,'roi',used=roi)
                for method, selected in profiles.items():
                    if not selected:
                        plan.append((cap,method,base_key,base_enc+analyze_s+trial_s))
                        continue
                    key = ('tiles',*sorted(selected))
                    if key not in keys:
                        rec = base.resize(scene.quality_ref.size,LANCZOS)
                        dec = base_dec
                        raw_records = []
                        for i in key[1:]:
                            item = trials[i]
                            if 'decoded' not in item:
                                (parts,_), dt = timed(codec.decode_batch,[item['raw']])
                                item['decoded'],item['dec'] = parts[0], dt
                            begin = time.perf_counter()
                            paste(rec,item['decoded'],item['box'],scene.native)
                            dec += item['dec']+time.perf_counter()-begin
                            raw_records.append(item['raw'])
                        register(key,rec,scene.header()+base_raw+b''.join(raw_records),
                                 base_enc+analyze_s+sum(trials[i]['enc'] for i in selected),dec,len(selected))
                    plan.append((cap,method,key,base_enc+analyze_s+trial_s))
            else:
                shares = C['mixed_roi_shares'] if split in ('val','smoke') else [spec['mixed_roi_share']]
                for method in ['base','uniform','roi','explore','oracle_gt_greedy',*(f'mixed_{s:g}' for s in shares)]:
                    plan.append((cap,method,None,base_enc+analyze_s))
            for method in ('jpeg','webp','jpeg_roi'):
                regions, kind, fmt = traditional_inputs(scene,frame,method)
                if method=='jpeg_roi' and left<0:
                    plan.append((cap,method,None,base_enc+analyze_s))
                    continue
                prefix = scene.header()+ (base_raw if method=='jpeg_roi' else b'')
                room = cap*PAYLOAD-len(prefix)
                selected = []
                search_s = base_enc+analyze_s if method=='jpeg_roi' else 0
                for j,(box,source) in enumerate(regions or []):
                    for q in (95,85,75,65,55,45,35,25,18,12,8,4,1):
                        key = (method,j,q)
                        if key not in encoded_trad:
                            t = time.perf_counter()
                            stream = BytesIO()
                            source.save(stream,fmt,quality=q)
                            raw = record(kind,0 if method=='jpeg_roi' else 255,box,source.size,0,0,b'',stream.getvalue())
                            encoded_trad[key] = (raw,time.perf_counter()-t)
                        raw,enc = encoded_trad[key]
                        search_s += enc
                        if len(raw)<=room:
                            room -= len(raw)
                            selected.append((key,raw,box,enc))
                            break
                if not selected:
                    plan.append((cap,method,base_key if method=='jpeg_roi' else None,search_s))
                    continue
                key = (method,*(x[0] for x in selected))
                if key not in keys:
                    start = time.perf_counter()
                    image = base.resize(scene.quality_ref.size,LANCZOS) if method=='jpeg_roi' else None
                    for _,raw,box,_ in selected:
                        patch = Image.open(BytesIO(read_record(raw)[2])).convert('RGB')
                        if method=='jpeg_roi':
                            paste(image,patch,box,scene.native)
                        else:
                            image = patch
                    register(key,image,prefix+b''.join(x[1] for x in selected),
                             sum(x[3] for x in selected)+(base_enc+analyze_s if method=='jpeg_roi' else 0),
                             time.perf_counter()-start+(base_dec if method=='jpeg_roi' else 0),len(selected))
                plan.append((cap,method,key,search_s))
        # The transmit-time metrics use starting-frame analysis and candidate searches. Decoder only
        # entropy decodes selected records, with the base charged to every dependent reconstruction.
        preds = detections(detector, images)
        actual_base_hits = scene.hits(preds[keys[base_key]], base.size)[0]
        quality_cache = {k:scene.canvas_quality(images[i]) for k,i in keys.items()}
        for cap,method,key,search_s in plan:
            fields = dict(side=side, fractions=list(fractions), cap=cap, method=method, served=int(key is not None),
                          encode_s=search_s, base_fits=int(base_len<=cap*PAYLOAD), base_bytes=base_len)
            base_hits = actual_base_hits if base_len<=cap*PAYLOAD else None
            if key is None:
                outputs.append(scene.metrics(base_hits=base_hits, **fields))
                continue
            idx = keys[key]
            data, _, dec, count = states[key]
            assert len(data) <= cap*PAYLOAD
            outputs.append(scene.metrics(preds[idx],images[idx].size,base_hits=base_hits,bytes=len(data),
                                         decode_s=dec, region_records=count, **quality_cache[key], **fields))
            if example and cap==16:
                examples(scene,f'{split}_{side}_{method}',images[idx],preds[idx],data)
        # Empirical diagnostic over the actual same-budget slate, including the GT-greedy state.
        for cap in CAPS:
            slate = [r for r in outputs if r['side']==side and r['cap']==cap and
                     (r['method'].startswith('mixed_') or r['method'] in ('base','uniform','roi','explore','oracle_gt_greedy'))]
            if slate:
                best = max(slate,key=lambda r:(r['natural_recovered'],r['original_retained'],-r.get('bytes',0)))
                outputs.append({**best,'method':'oracle_observed_slate'})
    return outputs


def run_images(stage, split, codec, detector, selection=None, wanted=None, limit=None):
    rows = split_rows(split)
    assert len(rows) == C[f'{split if split!="val" else "validation"}_images']
    base = Path('cache')/stage/split
    base.mkdir(parents=True,exist_ok=True)
    missing = [r for r in rows if not (base/f'{r["image_id"]}.json').is_file()]
    print(stage, split, len(rows), 'resume', len(rows)-len(missing), flush=True)
    missing = missing[:limit]
    sample = next(r for r in rows if r["group"] == "small") if split == "test" else rows[0]
    for i,row in enumerate(missing):
        scene = Scene(row)
        example = row["image_id"] == sample["image_id"]
        states = baseline(scene,codec,detector,example and split=='smoke',wanted) if stage=='base' else region(scene,codec,detector,selection,split,example)
        atomic_json(base/f'{row["image_id"]}.json',{'file':row['file_name'],'location':row['location'],
                    'group':row['group'],'states':states})
        if (i+1)%10==0 or i+1==len(missing):
            print(stage, split, i+1, '/', len(missing), flush=True)


@torch.inference_mode()
def main():
    action = sys.argv[1]
    if action == 'report':
        from bottleneck_summary import finalize
        finalize(json.loads(Path('frozen_selection.json').read_text()))
        return
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    codec = Codec()
    detector = YOLO(str(ROOT/'models/MDV6-yolov9-c.pt'))
    print('actual latent dimensions:',codec.channels,flush=True)
    if action == 'frozen-region-shard':
        selection = json.loads(Path('frozen_selection.json').read_text())
        if selection:
            run_images('region','test',codec,detector,selection,limit=int(sys.argv[2]))
        return
    if action in ('all','smoke'):
        run_images('base','smoke',codec,detector)
        run_images('region','smoke',codec,detector,[{'side':256,'fractions':[.04,.04]}])
    if action == 'smoke':
        return
    from bottleneck_summary import select_base, select_region, finalize
    run_images('base','val',codec,detector)
    selection = select_base()
    if selection:
        run_images('region','val',codec,detector,selection)
    selection = select_region(selection)
    if action == 'val':
        return
    freeze = json.loads(Path('frozen_base.json').read_text())
    wanted = {(r['side'],tuple(r['fractions'])) for r in freeze['by_side_budget']}
    run_images('base','test',codec,detector,wanted=wanted)
    if selection:
        run_images('region','test',codec,detector,selection)
    finalize(selection)


if __name__ == '__main__':
    main()
