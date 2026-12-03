"""Encode WCS coarse frame and four independent ProgDTD enhancement records."""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
PROG = Path("/mnt/proj/progdtd")
sys.path.insert(0, str(PROG / "source"))
sys.path.insert(0, "/mnt/proj/progdtd_pilots_20261201/roi")
from pilot import pack, record


def tensor_to_image(x):
    return Image.fromarray((x.permute(1, 2, 0).clamp(0, 1).detach().cpu().numpy() * 255).round().astype(np.uint8))


def detect(model, images):
    start = time.perf_counter()
    predictions = model.predict(images, imgsz=640, conf=.05, device="cuda:0", verbose=False, batch=4)
    seconds = time.perf_counter() - start
    result = []
    for pred in predictions:
        result.append({
            "boxes": pred.boxes.xyxy.cpu().tolist(),
            "scores": pred.boxes.conf.cpu().tolist(),
            "classes": pred.boxes.cls.int().cpu().tolist(),
        })
    return result, seconds


@torch.no_grad()
def run(net, detector, row, save_binary, max_side):
    image = Image.open(ROOT / "images" / row["file_name"]).convert("RGB")
    native_size = image.size
    factor = min(1, max_side / max(image.size))
    w, h = [max(2, round(x * factor) // 2 * 2) for x in image.size]
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    source = to_tensor(image).unsqueeze(0).cuda()
    midx, midy = w // 2, h // 2
    regions = [(0, 0, midx, midy), (midx, 0, w, midy), (0, midy, midx, h), (midx, midy, w, h)]
    started = time.perf_counter()
    base, base_parts = pack(net, source, .04)
    tiles = torch.cat([source[..., y0:y1, x0:x1] for x0, y0, x1, y1 in regions])
    enhanced, parts = pack(net, tiles, .55)
    encode_seconds = time.perf_counter() - started
    header = struct.pack(">4sHH", b"WCS1", w, h)
    streams = [header + record(255, .04, h, w, base_parts[0])]
    streams += [record(i, .55, h // 2, w // 2, p) for i, p in enumerate(parts)]
    if save_binary:
        for i, stream in enumerate(streams):
            (ROOT / "results" / f"example_record_{i}.bin").write_bytes(stream)
    frames = []
    psnrs = []
    for mask in range(16):
        current = base.clone()
        for i, (x0, y0, x1, y1) in enumerate(regions):
            if mask & (1 << i):
                current[..., y0:y1, x0:x1] = enhanced[i]
        mse = float((current - source).square().mean())
        psnrs.append(-10 * math.log10(max(mse, 1e-12)))
        frames.append(np.asarray(tensor_to_image(current[0])))
    if save_binary:
        Image.fromarray(frames[0]).save(ROOT / "results/example_base.png")
        Image.fromarray(frames[15]).save(ROOT / "results/example_all_tiles.png")
    predictions, detect_seconds = detect(detector, frames)
    return {
        "file_name": row["file_name"],
        "split": row["split"],
        "native_size": native_size,
        "test_size": [w, h],
        "record_bytes": [len(s) for s in streams],
        "psnr": psnrs,
        "encode_seconds": encode_seconds,
        "detect_all_states_seconds": detect_seconds,
        "states": predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--max-side", type=int, default=256)
    options = parser.parse_args()
    torch.set_num_threads(2)
    model = YOLO(str(ROOT / "models/MDV6-yolov9-c.pt"))
    wrapper = torch.load(str(PROG / "models/Lambda=0.01 - range=[0.0-1.0]"), map_location="cpu")
    net = wrapper.model.cuda().eval()
    net.hyper_bottleneck.update(force=True)
    table = torch.exp(torch.linspace(math.log(.11), math.log(256), 64, device="cuda"))
    net.image_bottleneck.update_scale_table(table, force=True)
    rows = json.loads((ROOT / "smoke_manifest.json").read_text()) if options.smoke else [
        row for row in json.loads((ROOT / "manifest.json").read_text())["rows"] if row["split"] == options.split
    ][:options.n]
    output = ROOT / (f"results/region_smoke_{options.max_side}.jsonl" if options.smoke else f"results/region_{options.split}_{options.max_side}.jsonl")
    done = {json.loads(line)["file_name"] for line in output.read_text().splitlines()} if output.exists() else set()
    with output.open("a") as stream:
        for i, row in enumerate(rows):
            if row["file_name"] in done:
                continue
            result = run(net, model, row, not output.exists() or output.stat().st_size == 0, options.max_side)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(i + 1, row["file_name"], result["record_bytes"], flush=True)


if __name__ == "__main__":
    main()
