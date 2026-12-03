"""Twenty-image WCS detection and ProgDTD reconstruction pipeline check."""
import json
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
PROG = Path("/mnt/proj/progdtd")
sys.path.insert(0, str(PROG / "source"))
from ProgDTD import ScaleHyperpriorLightning


def coarse(model, image):
    x = to_tensor(image).unsqueeze(0).cuda()
    h, w = x.shape[-2:]
    x = F.pad(x, (0, (-w) % 64, 0, (-h) % 64), mode="replicate")
    with torch.inference_mode():
        y = model.image_analysis(x)
        retained = max(1, int(y.shape[1] * .04) + 1)
        yy = torch.zeros_like(y)
        yy[:, :retained] = y[:, :retained].round()
        rec = model.image_synthesis(yy)[..., :h, :w].clamp(0, 1)
    return Image.fromarray((rec[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8"))


def det(model, image, size):
    start = time.perf_counter()
    result = model.predict(image, imgsz=size, conf=.05, device="cuda:0", verbose=False)[0]
    elapsed = time.perf_counter() - start
    return {
        "seconds": elapsed,
        "boxes": result.boxes.xyxy.cpu().tolist(),
        "scores": result.boxes.conf.cpu().tolist(),
        "classes": result.boxes.cls.int().cpu().tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    detector = YOLO(str(ROOT / "models/MDV6-yolov9-c.pt"))
    wrapper = torch.load(str(PROG / "models/Lambda=0.01 - range=[0.0-1.0]"), map_location="cpu")
    codec = wrapper.model.cuda().eval()
    rows = json.loads((ROOT / "manifest.json").read_text())["rows"] if args.all else json.loads((ROOT / "smoke_manifest.json").read_text())
    output = ROOT / ("results/mdv6c_all.jsonl" if args.all else "results/smoke.jsonl")
    done = {json.loads(line)["file_name"] for line in output.read_text().splitlines()} if output.exists() else set()
    with output.open("a") as stream:
        for index, row in enumerate(rows):
            if row["file_name"] in done:
                continue
            original = Image.open(ROOT / "images" / row["file_name"]).convert("RGB")
            ow, oh = original.size
            scale = min(1.0, 640 / max(ow, oh))
            frame = original.resize((round(ow * scale), round(oh * scale)), Image.Resampling.LANCZOS)
            low = frame.resize((max(1, frame.width // 4), max(1, frame.height // 4)), Image.Resampling.LANCZOS)
            low = low.resize(frame.size, Image.Resampling.BILINEAR)
            start = time.perf_counter()
            decoded = coarse(codec, frame)
            coding_seconds = time.perf_counter() - start
            result = {
                "file_name": row["file_name"],
                "group": row["group"],
                "split": row["split"],
                "native_size": [ow, oh],
                "test_size": list(frame.size),
                "annotation_count": len(row["boxes"]),
                "original": det(detector, original, 1280),
                "low": det(detector, low, 640),
                "coarse": det(detector, decoded, 640),
                "coarse_seconds": coding_seconds,
            }
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            if index < 3:
                decoded.save(ROOT / f"results/smoke-recon-{index}.png")
            print(index + 1, row["file_name"], [len(result[k]["boxes"]) for k in ["original", "low", "coarse"]], flush=True)


if __name__ == "__main__":
    main()
