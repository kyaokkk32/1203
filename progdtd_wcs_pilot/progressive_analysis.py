"""Fixed-order cumulative tile transmission and one deliberately removed sender ROI."""
import csv
import json
from pathlib import Path

from analyze_regions import ROOT, EXTRAS, boxes_for, predictions, matched, tile_scores, subset_bytes, packets, feasible, select, iou


def main():
    truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"]}
    standard={r["file_name"]:r for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines())}
    region=[json.loads(x) for x in (ROOT/"results/region_test_256.jsonl").read_text().splitlines()]
    cumulative=[]
    synthetic=[]
    for row in region:
        gt=truth[row["file_name"]]
        original=standard[row["file_name"]]["original"]
        boxes=boxes_for(gt)
        orig_hits,_=matched(boxes,predictions(original,1,1))
        sx,sy=row["test_size"][0]/gt["width"],row["test_size"][1]/gt["height"]
        states=[matched(boxes,predictions(p,sx,sy))[0] for p in row["states"]]
        score=tile_scores(gt,original,.1)
        order=sorted(range(4),key=lambda j:(-score[j]/max(1,row["record_bytes"][j+1]),j))
        prefix=[0]
        mask=0
        for j in order:
            mask|=1<<j;prefix.append(mask)
        for extra in EXTRAS:
            cap=packets(row["record_bytes"][0])+extra
            mask=max((m for m in prefix if packets(subset_bytes(row["record_bytes"],m))<=cap),key=lambda m:m.bit_count())
            hit=states[mask]
            cumulative.append({"file_name":row["file_name"],"location":gt["location"],"extra_packets":extra,
                               "mask":mask,"bytes":subset_bytes(row["record_bytes"],mask),"n_gt":len(boxes),
                               "tp":len(hit),"original_missed":len(boxes)-len(orig_hits),
                               "missed_recovered":len(hit-orig_hits),"original_covered":len(orig_hits),
                               "covered_retained":len(hit&orig_hits)})
        if not orig_hits:
            continue
        chosen=min(orig_hits)
        pred=predictions(original,1,1)
        candidates=[(iou_score,k) for k,(_,b) in enumerate(pred) if (iou_score:=iou(b,boxes[chosen]))>=.5]
        if not candidates:
            continue
        _,remove=max(candidates)
        removed_box=pred[remove][1]
        modified={key:list(original[key]) for key in ("boxes","scores","classes")}
        index=next((i for i,(b,s,c) in enumerate(zip(original["boxes"],original["scores"],original["classes"]))
                    if c==0 and abs(s-pred[remove][0])<1e-6 and all(abs(x-y)<1e-5 for x,y in zip(b,removed_box))),None)
        if index is None:
            continue
        for key in modified:
            modified[key].pop(index)
        scores={"hard_roi":[float(x>0) for x in tile_scores(gt,modified,.3)],
                "low_threshold":tile_scores(gt,modified,.1),
                "expanded_roi":tile_scores(gt,modified,.2,1.5),
                "soft_confidence":tile_scores(gt,modified,.05)}
        for extra in EXTRAS:
            masks=feasible(row["record_bytes"],extra)
            for method in ("hard_roi","low_threshold","expanded_roi","soft_confidence","oracle"):
                mask=select(method,masks,row["record_bytes"],scores.get(method,[0]*4),states,orig_hits-{chosen})
                synthetic.append({"file_name":row["file_name"],"location":gt["location"],"extra_packets":extra,
                                  "method":method,"deleted_target_recovered":int(chosen in states[mask]),
                                  "mask":mask,"bytes":subset_bytes(row["record_bytes"],mask)})
    for filename,rows in (("progressive_test.csv",cumulative),("artificial_delete_test.csv",synthetic)):
        with (ROOT/"results"/filename).open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for extra in EXTRAS:
        rows=[r for r in cumulative if r["extra_packets"]==extra]
        print("cumulative",extra,"recall",sum(r["tp"] for r in rows)/sum(r["n_gt"] for r in rows),
              "missed_recovery",sum(r["missed_recovered"] for r in rows)/sum(r["original_missed"] for r in rows))
        for method in ("hard_roi","low_threshold","expanded_roi","soft_confidence","oracle"):
            sub=[r for r in synthetic if r["extra_packets"]==extra and r["method"]==method]
            print("deleted",extra,method,len(sub),sum(r["deleted_target_recovered"] for r in sub)/len(sub))


if __name__=="__main__":main()
