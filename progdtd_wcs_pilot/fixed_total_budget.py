"""Compare 256/384-pixel coded streams under the same absolute packet cap."""
import csv
import json
import math

from analyze_regions import ROOT, boxes_for, predictions, matched, tile_scores, subset_bytes, select

CAPS=(4,6,8,10,11,12,14)
METHODS=("uniform","low_threshold","expanded_roi","oracle","whole_image")


def main():
    truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"] if r["split"]=="test"}
    orig={r["file_name"]:r["original"] for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines())}
    all_rows=[]
    for side in (256,384):
        region={r["file_name"]:r for r in map(json.loads,(ROOT/f"results/region_test_{side}.jsonl").read_text().splitlines())}
        full_path=ROOT/f"results/full_test_{side}.jsonl"
        if side==256 and not full_path.exists():full_path=ROOT/"results/full_test.jsonl"
        full={r["file_name"]:r for r in map(json.loads,full_path.read_text().splitlines())}
        assert len(region)==len(full)==len(truth)==600
        for name,gt in truth.items():
            boxes=boxes_for(gt)
            orig_hits,_=matched(boxes,predictions(orig[name],1,1))
            r=region[name]
            sx,sy=r["test_size"][0]/gt["width"],r["test_size"][1]/gt["height"]
            state_hits=[matched(boxes,predictions(p,sx,sy))[0] for p in r["states"]]
            score={"uniform":[0]*4,"low_threshold":tile_scores(gt,orig[name],.1),
                   "expanded_roi":tile_scores(gt,orig[name],.2,1.5),"oracle":[0]*4}
            f=full[name]
            fsx,fsy=f["test_size"][0]/gt["width"],f["test_size"][1]/gt["height"]
            for cap in CAPS:
                feasible=[m for m in range(16) if math.ceil(subset_bytes(r["record_bytes"],m)/392)<=cap]
                for method in METHODS:
                    if method=="whole_image":
                        states=[p for p in f["states"] if math.ceil(p["bytes"]/392)<=cap]
                        if states:
                            state=max(states,key=lambda p:p["fraction"])
                            hit=matched(boxes,predictions(state,fsx,fsy))[0]
                            nbytes=state["bytes"]
                        else:hit=set();nbytes=0
                    elif feasible:
                        mask=select(method,feasible,r["record_bytes"],score[method],state_hits,orig_hits)
                        hit=state_hits[mask];nbytes=subset_bytes(r["record_bytes"],mask)
                    else:hit=set();nbytes=0
                    all_rows.append({"file_name":name,"location":gt["location"],"side":side,"cap_packets":cap,
                                     "method":method,"served":int(nbytes>0),"bytes":nbytes,"n_gt":len(boxes),
                                     "tp":len(hit),"original_missed":len(boxes)-len(orig_hits),
                                     "missed_recovered":len(hit-orig_hits),"original_covered":len(orig_hits),
                                     "covered_retained":len(hit&orig_hits)})
    with (ROOT/"results/fixed_total_budget_test.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=all_rows[0]);writer.writeheader();writer.writerows(all_rows)
    summary=[]
    for side in (256,384):
        for cap in CAPS:
            for method in METHODS:
                rows=[r for r in all_rows if r["side"]==side and r["cap_packets"]==cap and r["method"]==method]
                summary.append({"side":side,"cap_packets":cap,"method":method,"served_images":sum(r["served"] for r in rows),
                                "recall":sum(r["tp"] for r in rows)/sum(r["n_gt"] for r in rows),
                                "missed_recovery":sum(r["missed_recovered"] for r in rows)/sum(r["original_missed"] for r in rows),
                                "covered_retention":sum(r["covered_retained"] for r in rows)/sum(r["original_covered"] for r in rows),
                                "mean_bytes":sum(r["bytes"] for r in rows)/len(rows)})
    with (ROOT/"results/fixed_total_budget_summary.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    for r in summary:
        if r["cap_packets"]==11:print(r)


if __name__=="__main__":main()
