"""Static research figures from saved summary tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("/mnt/proj/progdtd_wcs_pilot/results")
def rows(name):return list(csv.DictReader((ROOT/name).open()))
det=rows("mdv6c_all_summary.csv")
sahi=rows("sahi_test_summary.csv")
v5=rows("mdv5a_official_summary.csv") if (ROOT/"mdv5a_official_summary.csv").exists() else []
fig,ax=plt.subplots(figsize=(9,4))
for name,data,stage in (("Original",det,"original"),("Low resolution",det,"low"),
                        ("ProgDTD coarse 640",det,"coarse"),("SAHI",sahi,"sahi"),
                        ("V5a official precomputed",v5,"v5_official")):
    r=sorted((x for x in data if x["split"]=="test" and x["stage"]==stage),key=lambda x:float(x["threshold"]))
    ax.plot([float(x["threshold"]) for x in r],[float(x["recall"]) for x in r],marker="o",label=name)
ax.set(xlabel="Detection confidence threshold",ylabel="Animal recall",ylim=(0,1))
ax.legend(loc="center left",bbox_to_anchor=(1.02,.5));fig.tight_layout();fig.savefig(ROOT/"detection_thresholds.png",dpi=180);plt.close(fig)

region=rows("region_analysis_test_256_summary.csv")
full=rows("full_analysis_test_summary.csv")
fig,ax=plt.subplots(figsize=(7,4))
for name,method in (("Uniform","uniform"),("Low-threshold ROI","low_threshold"),
                    ("Expanded ROI","expanded_roi"),("Oracle","oracle")):
    r=sorted((x for x in region if x["method"]==method),key=lambda x:int(x["extra_packets"]))
    ax.plot([int(x["extra_packets"]) for x in r],[float(x["recall"]) for x in r],marker="o",label=name)
r=sorted(full,key=lambda x:int(x["extra_packets"]))
ax.plot([int(x["extra_packets"]) for x in r],[float(x["recall"]) for x in r],marker="s",label="Whole image")
ax.set(xlabel="Additional 400-byte packets",ylabel="Animal recall",ylim=(0,.25))
ax.legend();fig.tight_layout();fig.savefig(ROOT/"packet_recall.png",dpi=180);plt.close(fig)

fixed_path=ROOT/"fixed_total_budget_summary.csv"
if fixed_path.exists():
    fixed=rows("fixed_total_budget_summary.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    for side,method,label in ((256,"whole_image","Whole 256"),(384,"whole_image","Whole 384"),
                              (256,"low_threshold","ROI 256"),(384,"low_threshold","ROI 384"),
                              (384,"oracle","Oracle 384")):
        items=sorted((x for x in fixed if int(x["side"])==side and x["method"]==method),
                     key=lambda x:int(x["cap_packets"]))
        ax.plot([int(x["cap_packets"]) for x in items],[float(x["recall"]) for x in items],
                marker="o",label=label)
    ax.set(xlabel="Total 400-byte packets",ylabel="Animal recall",ylim=(0,.3))
    ax.legend();fig.tight_layout();fig.savefig(ROOT/"fixed_total_packets.png",dpi=180);plt.close(fig)
