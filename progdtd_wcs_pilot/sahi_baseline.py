"""SAHI tile-inference baseline using the same MD V6 Compact weights."""
import argparse
import json
import time
from pathlib import Path

from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n", type=int, default=600)
    args = p.parse_args()
    rows = json.loads((ROOT / "smoke_manifest.json").read_text()) if args.smoke else [
        x for x in json.loads((ROOT / "manifest.json").read_text())["rows"] if x["split"] == "test"
    ][:args.n]
    output = ROOT / ("results/sahi_smoke.jsonl" if args.smoke else "results/sahi_test.jsonl")
    done = {json.loads(x)["file_name"] for x in output.read_text().splitlines()} if output.exists() else set()
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(ROOT / "models/MDV6-yolov9-c.pt"),
        confidence_threshold=.05, device="cuda:0", image_size=640,
    )
    with output.open("a") as out:
        for i, row in enumerate(rows):
            if row["file_name"] in done:
                continue
            image = Image.open(ROOT / "images" / row["file_name"]).convert("RGB")
            started = time.perf_counter()
            result = get_sliced_prediction(
                image, model, slice_height=640, slice_width=640,
                overlap_height_ratio=.2, overlap_width_ratio=.2,
                perform_standard_pred=False, verbose=0,
            )
            seconds = time.perf_counter() - started
            pred = {"boxes": [], "scores": [], "classes": [], "seconds": seconds}
            for item in result.object_prediction_list:
                pred["boxes"].append(item.bbox.to_xyxy())
                pred["scores"].append(float(item.score.value))
                pred["classes"].append(int(item.category.id))
            out.write(json.dumps({"file_name": row["file_name"], "split": row["split"], "sahi": pred}) + "\n")
            out.flush()
            print(i + 1, row["file_name"], len(pred["boxes"]), round(seconds, 3), flush=True)


if __name__ == "__main__":
    main()
