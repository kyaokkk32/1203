"""Extract LILA's official MDv5a detections for exactly this WCS manifest."""
import json
import zipfile
from pathlib import Path

ROOT=Path("/mnt/proj/progdtd_wcs_pilot")
manifest={r["file_name"]:r for r in json.loads((ROOT/"manifest.json").read_text())["rows"]}
archive=ROOT/"metadata/wcs_mdv5a_official_predictions.zip"
with zipfile.ZipFile(archive) as z:
    d=json.load(z.open(z.namelist()[0]))
assert d["info"]["detector"]=="md_v5a.0.0.pt"
assert d["detection_categories"]["1"]=="animal"
found={}
for image in d["images"]:
    name=image["file"]
    if name not in manifest:continue
    gt=manifest[name]
    if image.get("failure"):continue
    pred={"boxes":[],"scores":[],"classes":[],"seconds":None}
    for p in image.get("detections",[]):
        x,y,w,h=p["bbox"]
        pred["boxes"].append([x*gt["width"],y*gt["height"],(x+w)*gt["width"],(y+h)*gt["height"]])
        pred["scores"].append(p["conf"])
        pred["classes"].append(int(p["category"])-1)
    found[name]={"file_name":name,"split":gt["split"],"v5_official":pred}
missing=set(manifest)-set(found)
print("manifest",len(manifest),"matched",len(found),"missing",len(missing),sorted(missing)[:10])
with (ROOT/"results/mdv5a_official.jsonl").open("w") as out:
    for name in sorted(found):out.write(json.dumps(found[name])+"\n")
(ROOT/"results/mdv5a_official_source.json").write_text(json.dumps({"source":"https://lila.science/public/lila-md-results/wcs-camera-traps_animals_mdv5a.0.0_results.json.zip",
    "info":d["info"],"matched":len(found),"missing":sorted(missing)},indent=2))
