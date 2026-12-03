"""Build a deterministic visual audit sheet: WCS truth green, MD predictions red."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

from target_analysis import hits

ROOT=Path("/mnt/proj/progdtd_wcs_pilot")
truth={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"] if r["split"]=="test"}
pred={r["file_name"]:r for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines()) if r["split"]=="test"}
misses=[];empty_fp=[]
for name,row in truth.items():
    boxes=[[x,y,x+w,y+h] for x,y,w,h in row["boxes"]]
    found=hits(boxes,pred[name]["original"],.2,1,1)
    if boxes and len(found)<len(boxes):misses.append(name)
    if not boxes and any(c==0 and s>=.2 for c,s in zip(pred[name]["original"]["classes"],pred[name]["original"]["scores"])):
        empty_fp.append(name)
chosen=misses[:12]+empty_fp[:4]
sheet=Image.new("RGB",(4*400,4*310),"white")
draw=ImageDraw.Draw(sheet)
for i,name in enumerate(chosen):
    gt=truth[name]
    image=Image.open(ROOT/"images"/name).convert("RGB")
    image.thumbnail((390,270))
    x=(i%4)*400+(400-image.width)//2
    y=(i//4)*310+25
    for a,b,w,h in gt["boxes"]:
        sx,sy=image.width/gt["width"],image.height/gt["height"]
        ImageDraw.Draw(image).rectangle((a*sx,b*sy,(a+w)*sx,(b+h)*sy),outline="lime",width=2)
    for box,score,cls in zip(pred[name]["original"]["boxes"],pred[name]["original"]["scores"],pred[name]["original"]["classes"]):
        if cls==0 and score>=.2:
            sx,sy=image.width/gt["width"],image.height/gt["height"]
            ImageDraw.Draw(image).rectangle((box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy),outline="red",width=2)
    sheet.paste(image,(x,y))
    draw.text(((i%4)*400+5,(i//4)*310+5),f"{i+1} {name} GT {len(gt['boxes'])}",fill="black")
sheet.save(ROOT/"results/audit_misses.png")
(ROOT/"results/audit_misses.json").write_text(json.dumps({"misses":misses[:12],"empty_false_positives":empty_fp[:4]},indent=2))
print(len(misses),len(empty_fp),chosen)
