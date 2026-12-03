"""Contact sheets of every officially empty WCS test image for visual audit."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT=Path("/mnt/proj/progdtd_wcs_pilot")
truth=[r for r in json.loads((ROOT/"manifest.json").read_text())["rows"] if r["split"]=="test" and not r["boxes"]]
pred={r["file_name"]:r for r in map(json.loads,(ROOT/"results/mdv6c_all.jsonl").read_text().splitlines())}
print("empty_test_images",len(truth))
for page in range((len(truth)+15)//16):
    sheet=Image.new("RGB",(1600,1240),"white")
    d=ImageDraw.Draw(sheet)
    for j,row in enumerate(truth[page*16:(page+1)*16]):
        i=page*16+j
        im=Image.open(ROOT/"images"/row["file_name"]).convert("RGB")
        im.thumbnail((390,270))
        painter=ImageDraw.Draw(im)
        for box,score,cls in zip(pred[row["file_name"]]["original"]["boxes"],
                                 pred[row["file_name"]]["original"]["scores"],
                                 pred[row["file_name"]]["original"]["classes"]):
            if cls==0 and score>=.2:
                sx,sy=im.width/row["width"],im.height/row["height"]
                painter.rectangle((box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy),outline="red",width=2)
                painter.text((max(0,box[0]*sx),max(0,box[1]*sy)),f"{score:.2f}",fill="red")
        x=(j%4)*400+(400-im.width)//2
        y=(j//4)*310+25
        sheet.paste(im,(x,y))
        d.text(((j%4)*400+5,(j//4)*310+5),f"{i+1}: {row['file_name']}",fill="black")
    sheet.save(ROOT/f"results/audit_empty_{page+1}.png")
(ROOT/"results/audit_empty_manifest.json").write_text(json.dumps([{ "index":i+1,"file_name":r["file_name"]} for i,r in enumerate(truth)],indent=2))
