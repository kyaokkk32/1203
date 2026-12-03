"""Per-animal recall by target size and scene with camera-location bootstrap."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/proj/progdtd_wcs_pilot/results")
TRUTH = Path("/mnt/proj/progdtd_wcs_pilot/manifest.json")


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1-x0) * max(0, y1-y0)
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return intersection/max(1e-9, aa+bb-intersection)


def hits(boxes, prediction, threshold, sx, sy):
    pred = sorted(((score, [b[0]/sx,b[1]/sy,b[2]/sx,b[3]/sy])
                  for b,score,c in zip(prediction["boxes"],prediction["scores"],prediction["classes"])
                  if c == 0 and score >= threshold),reverse=True)
    used = set()
    for score, box in pred:
        overlap, index = max(((iou(box, gt), j) for j,gt in enumerate(boxes) if j not in used),default=(0,-1))
        if overlap >= .5:
            used.add(index)
    return used


def main():
    truth = {r["file_name"]: r for r in json.loads(TRUTH.read_text())["rows"] if r["split"] == "test"}
    standard = {r["file_name"]:r for r in map(json.loads,(ROOT/"mdv6c_all.jsonl").read_text().splitlines()) if r["split"] == "test"}
    sahi = {r["file_name"]:r for r in map(json.loads,(ROOT/"sahi_test.jsonl").read_text().splitlines())}
    assert len(truth) == len(standard) == len(sahi) == 600
    result = []
    for name,gt in truth.items():
        boxes = [[x,y,x+w,y+h] for x,y,w,h in gt["boxes"]]
        standard_row = standard[name]
        sx = standard_row["test_size"][0]/gt["width"]
        sy = standard_row["test_size"][1]/gt["height"]
        for threshold in (.1,.2,.3,.5):
            stage_hits = {
                "original":hits(boxes,standard_row["original"],threshold,1,1),
                "low":hits(boxes,standard_row["low"],threshold,sx,sy),
                "coarse":hits(boxes,standard_row["coarse"],threshold,sx,sy),
                "sahi":hits(boxes,sahi[name]["sahi"],threshold,1,1),
            }
            for i,b in enumerate(gt["boxes"]):
                relative_area = b[2]*b[3]/(gt["width"]*gt["height"])
                result.append({"file_name":name,"location":gt["location"],"group":gt["group"],
                               "night_by_clock":gt["night_by_clock"],"relative_area":relative_area,
                               "size":"small" if relative_area <= .01 else "medium" if relative_area <= .05 else "large",
                               "threshold":threshold,**{k:int(i in v) for k,v in stage_hits.items()}})
    with (ROOT/"target_test.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=result[0]);writer.writeheader();writer.writerows(result)
    summary=[]
    for threshold in (.1,.2,.3,.5):
        for group in ("all","small","medium","large","night","day","multi","ordinary"):
            rows=[r for r in result if r["threshold"]==threshold and (group=="all" or
                  (r["size"]==group if group in ("small","medium","large") else
                   r["night_by_clock"] if group=="night" else
                   not r["night_by_clock"] if group=="day" else r["group"]==group))]
            if not rows:continue
            summary.append({"threshold":threshold,"group":group,"targets":len(rows),
                            **{stage+"_recall":sum(r[stage] for r in rows)/len(rows) for stage in ("original","low","coarse","sahi")},
                            "sahi_recovered_original_missed":sum(r["sahi"] and not r["original"] for r in rows),
                            "original_missed":sum(not r["original"] for r in rows)})
    with (ROOT/"target_test_summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    for row in summary:
        if row["threshold"]==.2: print(row)


if __name__=="__main__":
    main()
