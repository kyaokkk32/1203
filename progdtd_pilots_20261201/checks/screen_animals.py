from pathlib import Path
import argparse
import json
import random

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor

BASE = Path("/mnt/proj/progdtd_pilots_20261201")
DATA = Path("/mnt/proj/progdtd/data/vimeo_triplet")
ANIMALS = {16:"bird", 17:"cat", 18:"dog", 19:"horse", 20:"sheep", 21:"cow",
           22:"elephant", 23:"bear", 24:"zebra", 25:"giraffe"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=78123)
    parser.add_argument("--directory", type=Path, default=BASE/"checks")
    args = parser.parse_args()
    out = args.directory
    out.mkdir(exist_ok=True, parents=True)
    records = (DATA/"tri_testlist.txt").read_text().splitlines()
    records = sorted(set(s.strip() for s in records if s.strip()))
    random.Random(args.seed).shuffle(records)
    subset = records[:args.count]
    weights = BASE/"roi"/"ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    matches = []
    seen = 0
    for start in range(0,len(subset),12):
        keys = subset[start:start+12]
        images = [Image.open(DATA/"sequences"/k/"im2.png").convert("RGB") for k in keys]
        with torch.inference_mode():
            dets=model([to_tensor(im).to(device) for im in images])
        for key,im,det in zip(keys,images,dets):
            w,h=im.size
            boxes = []
            for box,cls,score in zip(det["boxes"].cpu().tolist(),det["labels"].cpu().tolist(),det["scores"].cpu().tolist()):
                if cls in ANIMALS and score >= 0.45:
                    boxes.append(dict(label=ANIMALS[cls],coco_id=cls,score=round(score,4),
                                      xyxy=[round(v/(w if i%2==0 else h),5) for i,v in enumerate(box)]))
            if boxes: matches.append(dict(key=key,proposals=boxes))
            im.close()
        seen+=len(keys)
        if start%120==0: print(f"Scanned {seen}, animal candidates {len(matches)}",flush=True)
    meta=dict(seed=args.seed, n=len(subset),threshold=0.45,device=device,screened=subset,candidates=matches)
    (out/"animal_screen.json").write_text(json.dumps(meta,indent=2))
    print(f"Final: {seen} frames, {len(matches)} candidates",flush=True)
    for i in range(0,len(matches),12):
        group=matches[i:i+12]
        canvas=Image.new("RGB",(1008,4*208),"white")
        for t,entry in enumerate(group):
            image=Image.open(DATA/"sequences"/entry["key"]/"im2.png").convert("RGB")
            image.thumbnail((320,182))
            x=(t%3)*336+5
            y=(t//3)*208+20
            canvas.paste(image,(x,y))
            draw=ImageDraw.Draw(canvas)
            draw.text((x,y-16),f'{i+t}: '+entry["key"],fill="black")
            for box in entry["proposals"]:
                a,b,c,d=box["xyxy"]
                draw.rectangle((x+a*image.width,y+b*image.height,x+c*image.width,y+d*image.height),
                               outline="orange",width=2)
                draw.text((x+a*image.width+2,y+b*image.height+2),box["label"],fill="orange",
                          stroke_width=1,stroke_fill="black")
        canvas.save(out/f"animals{i//12:02}.jpg",quality=90)
if __name__=="__main__":
    main()
