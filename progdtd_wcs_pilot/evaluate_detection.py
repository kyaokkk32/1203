"""Evaluate WCS animal boxes against saved detector predictions at IoU 0.5."""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
THRESHOLDS = [.1, .2, .3, .5]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1e-9, area_a + area_b - intersection)


def union_area(rectangles, width, height):
    clipped = [(max(0, min(width, b[0])), max(0, min(height, b[1])),
                max(0, min(width, b[2])), max(0, min(height, b[3]))) for b in rectangles]
    xs = sorted({x for a, _, c, _ in clipped for x in (a, c)})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((b, d) for a, b, c, d in clipped if a < right and c > left and d > b)
        covered = 0.0
        top = bottom = 0.0
        for b, d in intervals:
            if b > bottom:
                covered += bottom - top
                top, bottom = b, d
            else:
                bottom = max(bottom, d)
        covered += bottom - top
        area += (right - left) * covered
    return area


def metrics(gt, pred, threshold, scale):
    predictions = [
        (score, [v / scale for v in box])
        for box, score, cls in zip(pred["boxes"], pred["scores"], pred["classes"])
        if cls == 0 and score >= threshold
    ]
    predictions.sort(reverse=True)
    boxes = [[x, y, x + w, y + h] for x, y, w, h in gt["boxes"]]
    used = set()
    outcomes = []
    for score, box in predictions:
        candidates = [(iou(box, target), index) for index, target in enumerate(boxes) if index not in used]
        best = max(candidates, default=(0, -1))
        hit = best[0] >= .5
        if hit:
            used.add(best[1])
        outcomes.append((score, int(hit)))
    roi_fraction = sum(
        max(0, box[2] - box[0]) * max(0, box[3] - box[1]) for _, box in predictions
    ) / (gt["width"] * gt["height"])
    roi_union = union_area([box for _, box in predictions], gt["width"], gt["height"]) / (gt["width"] * gt["height"])
    return {
        "n_gt": len(boxes),
        "tp": len(used),
        "fp": len(predictions) - len(used),
        "fn": len(boxes) - len(used),
        "roi_fraction_sum_clipped": min(1, roi_fraction),
        "roi_fraction_union": roi_union,
        "seconds": pred.get("seconds"),
        "outcomes": outcomes,
    }


def average_precision(rows):
    all_predictions = sorted(
        [entry for row in rows for entry in row["outcomes"]],
        reverse=True,
    )
    n_gt = sum(row["n_gt"] for row in rows)
    if not n_gt:
        return None
    tp = np.cumsum([hit for _, hit in all_predictions])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / n_gt
    mrec = np.r_[0, recall, 1]
    mpre = np.r_[0, precision, 0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--prefix", required=True)
    options = parser.parse_args()
    truth = {row["file_name"]: row for row in json.loads((ROOT / "manifest.json").read_text())["rows"]}
    predictions = [json.loads(line) for line in Path(options.predictions).read_text().splitlines() if line.strip()]
    per_image = []
    for result in predictions:
        gt = truth[result["file_name"]]
        for stage in ["original", "low", "coarse", "sahi", "v5_official"]:
            if stage not in result:
                continue
            scale = 1 if stage in ("original", "sahi", "v5_official") else result["test_size"][0] / result["native_size"][0]
            for threshold in THRESHOLDS:
                score = metrics(gt, result[stage], threshold, scale)
                per_image.append({
                    "file_name": gt["file_name"],
                    "location": gt["location"],
                    "split": gt["split"],
                    "group": gt["group"],
                    "small": gt["small"],
                    "night_by_clock": gt["night_by_clock"],
                    "stage": stage,
                    "threshold": threshold,
                    **score,
                })
    stem = ROOT / "results" / options.prefix
    with (stem.with_suffix(".csv")).open("w", newline="") as output:
        keys = [key for key in per_image[0] if key != "outcomes"]
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()
        writer.writerows({key: row[key] for key in keys} for row in per_image)
    summary = []
    for split in ["train", "val", "test"]:
        for stage in ["original", "low", "coarse", "sahi", "v5_official"]:
            for threshold in THRESHOLDS:
                rows = [row for row in per_image if row["split"] == split and row["stage"] == stage and row["threshold"] == threshold]
                if not rows:
                    continue
                tp = sum(row["tp"] for row in rows)
                fp = sum(row["fp"] for row in rows)
                fn = sum(row["fn"] for row in rows)
                summary.append({
                    "split": split,
                    "stage": stage,
                    "threshold": threshold,
                    "images": len(rows),
                    "gt": tp + fn,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn) if tp + fn else None,
                    "ap50": average_precision(rows),
                    "mean_roi_fraction_sum_clipped": float(np.mean([row["roi_fraction_sum_clipped"] for row in rows])),
                    "mean_roi_fraction_union": float(np.mean([row["roi_fraction_union"] for row in rows])),
                    "median_seconds": float(np.median([row["seconds"] for row in rows if row["seconds"] is not None])) if any(row["seconds"] is not None for row in rows) else None,
                })
    with (ROOT / "results" / (options.prefix + "_summary.csv")).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps([row for row in summary if row["split"] == "test" and row["threshold"] == .2]))


if __name__ == "__main__":
    main()
