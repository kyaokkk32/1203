"""Independent whole-image ProgDTD coding rates, using real entropy strings."""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
PROG = Path("/mnt/proj/progdtd")
sys.path.insert(0, "/mnt/proj/progdtd_pilots_20261201/roi")
from pilot import pack, record

RATES = (.04, .1, .2, .4, .7, 1.0)


@torch.no_grad()
def run(net, detector, row, max_side):
    image = Image.open(ROOT / "images" / row["file_name"]).convert("RGB")
    factor = min(1, max_side / max(image.size))
    w, h = [max(2, round(x * factor) // 2 * 2) for x in image.size]
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    source = to_tensor(image).unsqueeze(0).cuda()
    states = []
    for fraction in RATES:
        start = time.perf_counter()
        decoded, parts = pack(net, source, fraction)
        encode_seconds = time.perf_counter() - start
        byte_count = 8 + len(record(255, fraction, h, w, parts[0]))
        mse = float((decoded - source).square().mean())
        psnr = -10 * math.log10(max(mse, 1e-12))
        frame = (decoded[0].permute(1, 2, 0).detach().cpu().numpy() * 255).round().clip(0, 255).astype("uint8")
        begin = time.perf_counter()
        p = detector.predict(frame, imgsz=640, conf=.05, device="cuda:0", verbose=False)[0]
        seconds = time.perf_counter() - begin
        states.append({"fraction": fraction, "bytes": byte_count, "psnr": psnr,
                       "encode_seconds": encode_seconds, "detect_seconds": seconds,
                       "boxes": p.boxes.xyxy.cpu().tolist(), "scores": p.boxes.conf.cpu().tolist(),
                       "classes": p.boxes.cls.int().cpu().tolist()})
    return {"file_name": row["file_name"], "test_size": [w, h], "states": states}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--max-side", type=int, default=256)
    a = p.parse_args()
    torch.set_num_threads(2)
    detector = YOLO(str(ROOT / "models/MDV6-yolov9-c.pt"))
    wrapper = torch.load(str(PROG / "models/Lambda=0.01 - range=[0.0-1.0]"), map_location="cpu")
    net = wrapper.model.cuda().eval()
    net.hyper_bottleneck.update(force=True)
    table = torch.exp(torch.linspace(math.log(.11), math.log(256), 64, device="cuda"))
    net.image_bottleneck.update_scale_table(table, force=True)
    rows = json.loads((ROOT / "smoke_manifest.json").read_text()) if a.smoke else [
        r for r in json.loads((ROOT / "manifest.json").read_text())["rows"] if r["split"] == a.split
    ][:a.n]
    out = ROOT / (f"results/full_smoke_{a.max_side}.jsonl" if a.smoke else f"results/full_{a.split}_{a.max_side}.jsonl")
    done = {json.loads(x)["file_name"] for x in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a") as stream:
        for i, row in enumerate(rows):
            if row["file_name"] in done:
                continue
            value = run(net, detector, row, a.max_side)
            stream.write(json.dumps(value) + "\n")
            stream.flush()
            print(i + 1, row["file_name"], [x["bytes"] for x in value["states"]], flush=True)


if __name__ == "__main__":
    main()
