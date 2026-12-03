"""Paired WCS target comparison: official precomputed MDv5a vs our MDv6 Compact."""
import csv
import json
from collections import defaultdict

import numpy as np

from analyze_regions import ROOT, boxes_for, predictions, matched

truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"] if r["split"]=="test"}
v6={r["file_name"]:r["original"] for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines()) if r["split"]=="test"}
v5={r["file_name"]:r["v5_official"] for r in map(json.loads,(ROOT/"results/mdv5a_official.jsonl").read_text().splitlines()) if r["split"]=="test"}
assert len(truth)==len(v5)==len(v6)==600
rows=[]
for name,gt in truth.items():
    boxes=boxes_for(gt)
    h5,_=matched(boxes,predictions(v5[name],1,1))
    h6,_=matched(boxes,predictions(v6[name],1,1))
    for i,b in enumerate(gt["boxes"]):
        area=b[2]*b[3]/(gt["width"]*gt["height"])
        rows.append({"file_name":name,"location":gt["location"],"group":gt["group"],
                     "size":"small" if area<=.01 else "medium" if area<=.05 else "large",
                     "v5":int(i in h5),"v6":int(i in h6)})
with (ROOT/"results/model_target_comparison.csv").open("w",newline="") as out:
    writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
for group in ("all","small","medium","large","multi","ordinary"):
    sub=[r for r in rows if group=="all" or r["size"]==group or r["group"]==group]
    print(group,len(sub),"v5",sum(r["v5"] for r in sub)/len(sub),"v6",sum(r["v6"] for r in sub)/len(sub),
          "v5_only",sum(r["v5"] and not r["v6"] for r in sub),"v6_only",sum(r["v6"] and not r["v5"] for r in sub))
clusters=defaultdict(list)
for r in rows:clusters[r["location"]].append(r)
locations=list(clusters)
rng=np.random.default_rng(1202)
def diff(sample):
    chosen=[r for loc in sample for r in clusters[loc]]
    return sum(r["v5"]-r["v6"] for r in chosen)/len(chosen)
samples=[diff(rng.choice(locations,size=len(locations),replace=True)) for _ in range(2000)]
low,high=np.percentile(samples,(2.5,97.5))
print("v5_minus_v6",diff(locations),low,high,len(locations))
with (ROOT/"results/model_bootstrap.csv").open("w",newline="") as out:
    writer=csv.writer(out);writer.writerow(["metric","estimate","ci95_low","ci95_high","clusters","replicates"])
    writer.writerow(["v5_minus_v6_target_recall",diff(locations),low,high,len(locations),2000])
