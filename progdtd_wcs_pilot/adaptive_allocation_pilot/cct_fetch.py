import json,urllib.request,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent/'external_cct';H.mkdir(exist_ok=True)
for name,url in [('boxes.json','https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json'),('splits.json','https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/CaltechCameraTrapsSplits_v0.json')]:
 p=H/name
 if not p.exists():
  with urllib.request.urlopen(url,timeout=45) as r:p.write_bytes(r.read())
d=json.loads((H/'boxes.json').read_text());s=json.loads((H/'splits.json').read_text())
print('images',len(d['images']),'boxes',len(d['annotations']),'example',d['images'][0],d['annotations'][0],flush=True)
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
boxes=defaultdict(list)
for a in d['annotations']:
 if 'bbox' in a and a['category_id'] not in (30,33):boxes[a['image_id']].append(a['bbox'])
valid=set(s['splits']['val']);buckets=defaultdict(list)
for im in d['images']:
 if im['location'] in valid and boxes[im['id']]:buckets[im['location']].append(im)
selected=[]
for cam,ims in sorted(buckets.items()):
 # Deterministic choices by image ID hash, one sequence per image, three per location.
 seen=set()
 for im in sorted(ims,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()):
  if im['seq_id'] in seen:continue
  seen.add(im['seq_id']);selected.append({**im,'boxes':boxes[im['id']]})
  if len(seen)==3:break
(H/'frozen_external_manifest.json').write_text(json.dumps(selected,indent=2))
(H/'images').mkdir(exist_ok=True)
def fetch(im):
 p=H/'images'/im['file_name']
 if p.exists():return True
 for root in ['https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/','https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/']:
  try:
   with urllib.request.urlopen(root+im['file_name'],timeout=15) as r:p.write_bytes(r.read())
   return True
  except Exception:pass
 return False
with ThreadPoolExecutor(max_workers=6) as ex:ok=list(ex.map(fetch,selected))
(H/'download_status.json').write_text(json.dumps(dict(selected=len(selected),downloaded=sum(ok),locations=len(buckets),md_overlap_risk='CCT is documented MD training data; exact training locations are not publicly disclosed; external to WCS, independence from MD cannot be claimed'),indent=2))
print('downloaded',sum(ok),'of',len(selected),flush=True)
