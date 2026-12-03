"""Compare whole-image ProgDTD rate points under each matched packet allowance."""
import csv
import json
import math
import argparse
from pathlib import Path

from analyze_regions import ROOT, EXTRAS, PAYLOAD, boxes_for, predictions, matched, ap


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--max-side",type=int,default=256)
    args=parser.parse_args()
    truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"]}
    original={r["file_name"]:r["original"] for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines())}
    base={r["file_name"]:r["record_bytes"][0] for r in map(json.loads,(ROOT/f"results/region_test_{args.max_side}.jsonl").read_text().splitlines())}
    full_path=ROOT/f"results/full_test_{args.max_side}.jsonl"
    if args.max_side==256 and not full_path.exists():full_path=ROOT/"results/full_test.jsonl"
    full=[json.loads(x) for x in full_path.read_text().splitlines() if x.strip()]
    per=[]
    for row in full:
        gt=truth[row["file_name"]]
        boxes=boxes_for(gt)
        orig_hit,_=matched(boxes,predictions(original[row["file_name"]],1,1))
        sx,sy=row["test_size"][0]/gt["width"],row["test_size"][1]/gt["height"]
        for extra in EXTRAS:
            allowance=math.ceil(base[row["file_name"]]/PAYLOAD)+extra
            feasible=[state for state in row["states"] if math.ceil(state["bytes"]/PAYLOAD)<=allowance]
            if not feasible:
                continue
            state=max(feasible,key=lambda x:x["fraction"])
            hit,outcomes=matched(boxes,predictions(state,sx,sy))
            per.append({"file_name":row["file_name"],"location":gt["location"],"extra_packets":extra,
                        "fraction":state["fraction"],"bytes":state["bytes"],"packets":math.ceil(state["bytes"]/PAYLOAD),
                        "psnr":state["psnr"],"encode_seconds":state["encode_seconds"],"detect_seconds":state["detect_seconds"],
                        "n_gt":len(boxes),"tp":len(hit),"fp":len(outcomes)-len(hit),
                        "original_missed":len(boxes)-len(orig_hit),"missed_recovered":len(hit-orig_hit),
                        "original_covered":len(orig_hit),"covered_retained":len(hit&orig_hit),"outcomes":outcomes})
    with (ROOT/f"results/full_analysis_test_{args.max_side}.csv").open("w",newline="") as out:
        keys=[k for k in per[0] if k!="outcomes"]
        writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader();writer.writerows({k:r[k] for k in keys} for r in per)
    summary=[]
    for extra in EXTRAS:
        rows=[r for r in per if r["extra_packets"]==extra]
        tp,fp,ngt=sum(r["tp"] for r in rows),sum(r["fp"] for r in rows),sum(r["n_gt"] for r in rows)
        summary.append({"extra_packets":extra,"images":len(rows),"n_gt":ngt,
                        "recall":tp/ngt if ngt else None,"precision":tp/(tp+fp) if tp+fp else None,"ap50":ap(rows),
                        "missed_recovery":sum(r["missed_recovered"] for r in rows)/max(1,sum(r["original_missed"] for r in rows)),
                        "covered_retention":sum(r["covered_retained"] for r in rows)/max(1,sum(r["original_covered"] for r in rows)),
                        "mean_bytes":sum(r["bytes"] for r in rows)/max(1,len(rows)),
                        "mean_psnr":sum(r["psnr"] for r in rows)/max(1,len(rows))})
    with (ROOT/f"results/full_analysis_test_{args.max_side}_summary.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    for row in summary: print(row)


if __name__=="__main__": main()
