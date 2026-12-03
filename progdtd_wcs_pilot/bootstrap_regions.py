"""Location-cluster paired bootstrap for packet-constrained region strategies."""
import csv
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/proj/progdtd_wcs_pilot/results")
parser=argparse.ArgumentParser()
parser.add_argument("--max-side",type=int,default=256)
args=parser.parse_args()
val = list(csv.DictReader((ROOT / f"region_analysis_val_{args.max_side}_summary.csv").open()))
test = list(csv.DictReader((ROOT / f"region_analysis_test_{args.max_side}.csv").open()))
methods = ("uniform", "hard_roi", "fixed_bg", "low_threshold", "expanded_roi", "soft_confidence")
rng = np.random.default_rng(1202)
out = []
for extra in (0, 1, 2, 3, 4, 6, 8):
    best = max((r for r in val if int(r["extra_packets"]) == extra and r["method"] in methods),
               key=lambda r: float(r["recall"]))["method"]
    selected = [r for r in test if int(r["extra_packets"]) == extra and r["method"] in (best, "oracle")]
    byloc = defaultdict(list)
    for r in selected:
        byloc[r["location"]].append(r)
    locs = list(byloc)
    def difference(sample):
        sums = defaultdict(lambda: defaultdict(int))
        for loc in sample:
            for row in byloc[loc]:
                for key in ("tp", "n_gt", "missed_recovered", "original_missed", "covered_retained", "original_covered"):
                    sums[row["method"]][key] += int(row[key])
        o, b = sums["oracle"], sums[best]
        return ((o["tp"]-b["tp"])/max(1,o["n_gt"]),
                (o["missed_recovered"]-b["missed_recovered"])/max(1,o["original_missed"]),
                (o["covered_retained"]-b["covered_retained"])/max(1,o["original_covered"]))
    observed = difference(locs)
    samples = np.array([difference(rng.choice(locs, size=len(locs), replace=True)) for _ in range(2000)])
    for i, metric in enumerate(("recall", "missed_recovery", "covered_retention")):
        lo, hi = np.percentile(samples[:,i], (2.5, 97.5))
        out.append({"extra_packets": extra, "validation_best_simple": best, "metric": metric,
                    "oracle_minus_best": observed[i], "ci95_low": lo, "ci95_high": hi,
                    "bootstrap_clusters": len(locs), "bootstrap_replicates": 2000})
with (ROOT / f"region_bootstrap_{args.max_side}.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=out[0]); writer.writeheader(); writer.writerows(out)
for r in out:
    print(r)
