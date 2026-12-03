"""Camera-location bootstrap for WCS detector recall and SAHI difference."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path("/mnt/proj/progdtd_wcs_pilot/results")
rows=[r for r in csv.DictReader((ROOT/"target_test.csv").open()) if float(r["threshold"])==.2]
clusters=defaultdict(list)
for row in rows:clusters[row["location"]].append(row)
locations=list(clusters)
rng=np.random.default_rng(1202)
def score(sample):
    selected=[r for loc in sample for r in clusters[loc]]
    n=len(selected)
    original=sum(int(r["original"]) for r in selected)/n
    sahi=sum(int(r["sahi"]) for r in selected)/n
    missed=[r for r in selected if not int(r["original"])]
    recovered=sum(int(r["sahi"]) for r in missed)/max(1,len(missed))
    return 1-original,sahi-original,recovered
observed=score(locations)
replicates=np.asarray([score(rng.choice(locations,size=len(locations),replace=True)) for _ in range(2000)])
with (ROOT/"detection_bootstrap.csv").open("w",newline="") as out:
    writer=csv.writer(out);writer.writerow(["metric","estimate","ci95_low","ci95_high","clusters","replicates"])
    for i,name in enumerate(("original_miss_rate","sahi_minus_original_recall","sahi_recovery_of_original_misses")):
        lo,hi=np.percentile(replicates[:,i],(2.5,97.5))
        writer.writerow([name,observed[i],lo,hi,len(locations),2000])
        print(name,observed[i],lo,hi)
