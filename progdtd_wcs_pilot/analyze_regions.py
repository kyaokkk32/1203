"""Paired, packet-accurate evaluation of independent four-tile coding states."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
PAYLOAD = 392
EXTRAS = (0, 1, 2, 3, 4, 6, 8)
THRESHOLD = .2


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1e-9, aa + bb - intersection)


def boxes_for(gt):
    return [[x, y, x + w, y + h] for x, y, w, h in gt["boxes"]]


def predictions(p, sx, sy, threshold=THRESHOLD):
    result = [
        (float(score), [box[0]/sx, box[1]/sy, box[2]/sx, box[3]/sy])
        for box, score, cls in zip(p["boxes"], p["scores"], p["classes"])
        if cls == 0 and score >= threshold
    ]
    return sorted(result, reverse=True)


def matched(gtboxes, pred):
    used = set()
    outcomes = []
    for score, box in pred:
        overlap, index = max(((iou(box, target), j) for j, target in enumerate(gtboxes) if j not in used), default=(0, -1))
        hit = overlap >= .5
        if hit:
            used.add(index)
        outcomes.append((score, int(hit)))
    return used, outcomes


def subset_bytes(sizes, mask):
    return sizes[0] + sum(sizes[j+1] for j in range(4) if mask & (1 << j))


def packets(nbytes):
    return math.ceil(nbytes / PAYLOAD)


def tile_scores(gt, original, confidence, expansion=1):
    width, height = gt["width"], gt["height"]
    regions = [(0, 0, width/2, height/2), (width/2, 0, width, height/2),
               (0, height/2, width/2, height), (width/2, height/2, width, height)]
    values = [0.0] * 4
    for score, box in predictions(original, 1, 1, confidence):
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        bw, bh = (box[2]-box[0])*expansion, (box[3]-box[1])*expansion
        expanded = (cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2)
        for j, tile in enumerate(regions):
            x = max(0, min(tile[2], expanded[2])-max(tile[0], expanded[0]))
            y = max(0, min(tile[3], expanded[3])-max(tile[1], expanded[1]))
            values[j] += score * x*y / max(1, (tile[2]-tile[0])*(tile[3]-tile[1]))
    return values


def feasible(sizes, extra):
    allowance = packets(sizes[0]) + extra
    return [mask for mask in range(16) if packets(subset_bytes(sizes, mask)) <= allowance]


def select(method, masks, sizes, scores, gtsets, orig_hits):
    if method == "oracle":
        missed = set(range(len(orig_hits))) - orig_hits
        return max(masks, key=lambda m: (len(gtsets[m] & missed), len(gtsets[m] & orig_hits), -subset_bytes(sizes,m)))
    if method == "uniform":
        return max(masks, key=lambda m: (m.bit_count(), -subset_bytes(sizes,m)))
    if method == "all_tiles":
        return 15 if 15 in masks else 0
    if method == "fixed_bg":
        return max(masks, key=lambda m: (int(any((m & (1 << j)) and scores[j] == 0 for j in range(4))),
                                         sum(scores[j] for j in range(4) if m & (1 << j)),
                                         m.bit_count(), -subset_bytes(sizes,m)))
    return max(masks, key=lambda m: (sum(scores[j] for j in range(4) if m & (1 << j)),
                                     -subset_bytes(sizes,m)))


def ap(rows):
    n = sum(x["n_gt"] for x in rows)
    if not n:
        return None
    entries = sorted((p for x in rows for p in x["outcomes"]), reverse=True)
    if not entries:
        return 0.0
    tp = np.cumsum([hit for _, hit in entries])
    prec = tp / np.arange(1, len(tp)+1)
    recall = tp / n
    mr = np.r_[0, recall, 1]
    mp = np.r_[0, prec, 0]
    for i in range(len(mp)-2, -1, -1):
        mp[i] = max(mp[i], mp[i+1])
    return float(np.sum((mr[1:]-mr[:-1])*mp[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test", "smoke"], required=True)
    parser.add_argument("--max-side", type=int, default=256)
    args = parser.parse_args()
    truth = {r["file_name"]: r for r in json.loads((ROOT / "manifest.json").read_text())["rows"]}
    detector = {r["file_name"]: r for r in map(json.loads, (ROOT / "results/mdv6c_all.jsonl").read_text().splitlines())}
    path = ROOT / f"results/region_{args.split}_{args.max_side}.jsonl"
    coded = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    per = []
    methods = ["all_tiles", "uniform", "hard_roi", "fixed_bg", "low_threshold", "expanded_roi", "soft_confidence", "oracle"]
    for row in coded:
        gt = truth[row["file_name"]]
        original = detector[row["file_name"]]["original"]
        gtboxes = boxes_for(gt)
        orig_hits, _ = matched(gtboxes, predictions(original, 1, 1))
        sx, sy = row["test_size"][0]/gt["width"], row["test_size"][1]/gt["height"]
        states = [matched(gtboxes, predictions(p, sx, sy)) for p in row["states"]]
        scores = {
            "hard_roi": [float(x > 0) for x in tile_scores(gt, original, .3)],
            "fixed_bg": tile_scores(gt, original, .2),
            "low_threshold": tile_scores(gt, original, .1),
            "expanded_roi": tile_scores(gt, original, .2, 1.5),
            "soft_confidence": tile_scores(gt, original, .05),
        }
        for extra in EXTRAS:
            masks = feasible(row["record_bytes"], extra)
            for method in methods:
                mask = select(method, masks, row["record_bytes"], scores.get(method, [0]*4),
                              [s[0] for s in states], orig_hits)
                hits, outcomes = states[mask]
                nbytes = subset_bytes(row["record_bytes"], mask)
                per.append({
                    "file_name": row["file_name"], "location": gt["location"], "group": gt["group"],
                    "method": method, "extra_packets": extra, "mask": mask,
                    "n_gt": len(gtboxes), "original_missed": len(gtboxes)-len(orig_hits),
                    "missed_recovered": len(hits-orig_hits), "original_covered": len(orig_hits),
                    "covered_retained": len(hits & orig_hits), "tp": len(hits),
                    "fp": len(outcomes)-len(hits), "bytes": nbytes, "packets": packets(nbytes),
                    "psnr": row["psnr"][mask], "encode_seconds": row["encode_seconds"],
                    "detect_all_states_seconds": row["detect_all_states_seconds"],
                    "outcomes": outcomes,
                })
    stem = ROOT / f"results/region_analysis_{args.split}_{args.max_side}"
    with stem.with_suffix(".csv").open("w", newline="") as out:
        fields = [k for k in per[0] if k != "outcomes"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: x[k] for k in fields} for x in per)
    summary = []
    for extra in EXTRAS:
        for method in methods:
            rows = [r for r in per if r["extra_packets"] == extra and r["method"] == method]
            tp, fp, ngt = sum(r["tp"] for r in rows), sum(r["fp"] for r in rows), sum(r["n_gt"] for r in rows)
            missed, recovered = sum(r["original_missed"] for r in rows), sum(r["missed_recovered"] for r in rows)
            covered, retained = sum(r["original_covered"] for r in rows), sum(r["covered_retained"] for r in rows)
            summary.append({"split": args.split, "images": len(rows), "method": method, "extra_packets": extra,
                            "n_gt": ngt, "recall": tp/ngt if ngt else None, "precision": tp/(tp+fp) if tp+fp else None,
                            "ap50": ap(rows), "missed_recovery": recovered/missed if missed else None,
                            "covered_retention": retained/covered if covered else None,
                            "mean_bytes": float(np.mean([r["bytes"] for r in rows])),
                            "mean_packets": float(np.mean([r["packets"] for r in rows])),
                            "mean_psnr": float(np.mean([r["psnr"] for r in rows]))})
    with (ROOT / f"results/region_analysis_{args.split}_{args.max_side}_summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=summary[0])
        writer.writeheader(); writer.writerows(summary)
    print(json.dumps({"images": len(coded), "summary": [x for x in summary if x["extra_packets"] == 4]}))


if __name__ == "__main__":
    main()
