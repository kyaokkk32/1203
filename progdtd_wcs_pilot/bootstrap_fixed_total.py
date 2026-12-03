"""Paired camera-location intervals for equal-total-packet comparisons."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path("/mnt/proj/progdtd_wcs_pilot/results")
rows=list(csv.DictReader((ROOT/"fixed_total_budget_test.csv").open()))
comparisons=[
    (11,(256,"whole_image"),(384,"whole_image")),
    (14,(384,"oracle"),(384,"low_threshold")),
    (14,(384,"oracle"),(384,"whole_image")),
]
rng=np.random.default_rng(1202)
output=[]
for cap,a,b in comparisons:
    selected=[r for r in rows if int(r["cap_packets"])==cap and (int(r["side"]),r["method"]) in (a,b)]
    byloc=defaultdict(lambda:defaultdict(list))
    for r in selected:byloc[r["location"]][(int(r["side"]),r["method"])].append(r)
    locations=list(byloc)
    def diff(sample):
        sums={a:[0,0],b:[0,0]}
        for loc in sample:
            for key in (a,b):
                for r in byloc[loc][key]:
                    sums[key][0]+=int(r["tp"])
                    sums[key][1]+=int(r["n_gt"])
        return sums[a][0]/sums[a][1]-sums[b][0]/sums[b][1]
    estimate=diff(locations)
    samples=[diff(rng.choice(locations,size=len(locations),replace=True)) for _ in range(2000)]
    low,high=np.percentile(samples,(2.5,97.5))
    output.append({"cap_packets":cap,"first":f"{a[0]}:{a[1]}","second":f"{b[0]}:{b[1]}",
                   "recall_difference":estimate,"ci95_low":low,"ci95_high":high,
                   "clusters":len(locations),"replicates":2000})
with (ROOT/"fixed_total_bootstrap.csv").open("w",newline="") as out:
    writer=csv.DictWriter(out,fieldnames=output[0]);writer.writeheader();writer.writerows(output)
for r in output:print(r)
