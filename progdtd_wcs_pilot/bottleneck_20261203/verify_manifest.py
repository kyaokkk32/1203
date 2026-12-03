"""Cross-check evaluated files against the local release and its official split."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image

root = Path('/mnt/proj/progdtd_wcs_pilot')
manifest = root/'manifest.json'
official = root/'metadata/wcs_splits.json'
archive = root/'metadata/wcs_20220205_bboxes_with_classes.zip'
rows = [r for r in json.loads(manifest.read_text())['rows'] if r['split'] in ('val','test')]
by_id = {r['image_id']:r for r in rows}
assert len(by_id)==800 and len({r['file_name'] for r in rows})==800
splits = {s:{str(x) for x in locations} for s,locations in json.loads(official.read_text()).items()}
with zipfile.ZipFile(archive) as z:
    source = json.load(z.open(z.namelist()[0]))
ann = collections.defaultdict(list)
for a in source['annotations']:
    if a['image_id'] in by_id and a.get('bbox') and a['category_id']!=0:
        ann[a['image_id']].append(a['bbox'])
dims = collections.Counter()
seen = set()
for original in source['images']:
    if original['id'] not in by_id:
        continue
    r = by_id[original['id']]
    assert str(original['location'])==r['location'] and r['location'] in splits[r['split']]
    for k in ('file_name','width','height','datetime'):
        assert r[k]==original[k] or (str(r[k])==str(original[k])=="nan"), (k,r[k],original[k])
    assert r['boxes']==ann[r['image_id']]
    with Image.open(root/'images'/r['file_name']) as im:
        if im.size!=(r['width'],r['height']):
            dims[r['split']] += 1
        assert im.width > 0 and im.height > 0
    seen.add(r['image_id'])
assert seen==set(by_id)
details = {s:{'images':sum(r['split']==s for r in rows),
              'gt_boxes':sum(len(r['boxes']) for r in rows if r['split']==s),
              'cameras':len({r['location'] for r in rows if r['split']==s}),
              'size_mismatches':dims[s],
              'groups':dict(collections.Counter(r['group'] for r in rows if r['split']==s))}
           for s in ('val','test')}
out = dict(sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (manifest,official,archive)},**details)
Path('manifest_audit.json').write_text(json.dumps(out,indent=2))
