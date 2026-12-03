"""Tune a minimum background-tile share on validation, then freeze it for test."""
import csv
import argparse
import json
import math

from analyze_regions import ROOT, EXTRAS, boxes_for, predictions, matched, tile_scores, subset_bytes, packets, feasible

RATIOS=(0,.25,.5,.75,1)


def score_rows(split,max_side):
    truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"]}
    original={r["file_name"]:r["original"] for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines())}
    coded=[json.loads(x) for x in (ROOT/f"results/region_{split}_{max_side}.jsonl").read_text().splitlines()]
    output=[]
    for r in coded:
        gt=truth[r["file_name"]]
        boxes=boxes_for(gt)
        sx,sy=r["test_size"][0]/gt["width"],r["test_size"][1]/gt["height"]
        states=[matched(boxes,predictions(p,sx,sy))[0] for p in r["states"]]
        scores=tile_scores(gt,original[r["file_name"]],.2)
        background=[x==0 for x in scores]
        for extra in EXTRAS:
            possible=feasible(r["record_bytes"],extra)
            for ratio in RATIOS:
                allowed=[m for m in possible if m==0 or
                         sum(background[j] for j in range(4) if m&(1<<j))>=math.ceil(ratio*m.bit_count())]
                mask=max(allowed,key=lambda m:(sum(scores[j] for j in range(4) if m&(1<<j)),
                                               m.bit_count(),-subset_bytes(r["record_bytes"],m)))
                output.append({"split":split,"file_name":r["file_name"],"extra_packets":extra,"bg_ratio":ratio,
                               "mask":mask,"n_gt":len(boxes),"tp":len(states[mask]),
                               "bytes":subset_bytes(r["record_bytes"],mask)})
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--max-side",type=int,default=256)
    args=parser.parse_args()
    val=score_rows("val",args.max_side)
    test=score_rows("test",args.max_side)
    chosen={}
    for extra in EXTRAS:
        chosen[extra]=max(RATIOS,key=lambda ratio:sum(r["tp"] for r in val if r["extra_packets"]==extra and r["bg_ratio"]==ratio))
    with (ROOT/f"results/fixed_background_tuning_{args.max_side}.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=["extra_packets","validation_ratio","validation_recall","test_recall","test_mean_bytes"])
        writer.writeheader()
        for extra in EXTRAS:
            ratio=chosen[extra]
            v=[r for r in val if r["extra_packets"]==extra and r["bg_ratio"]==ratio]
            t=[r for r in test if r["extra_packets"]==extra and r["bg_ratio"]==ratio]
            item={"extra_packets":extra,"validation_ratio":ratio,
                  "validation_recall":sum(r["tp"] for r in v)/sum(r["n_gt"] for r in v),
                  "test_recall":sum(r["tp"] for r in t)/sum(r["n_gt"] for r in t),
                  "test_mean_bytes":sum(r["bytes"] for r in t)/len(t)}
            writer.writerow(item);print(item)


if __name__=="__main__":main()
