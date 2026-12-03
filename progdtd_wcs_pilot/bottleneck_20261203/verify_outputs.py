"""Check complete cohorts, byte accounting and metric identities without rerunning inference."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

config = json.loads(Path('config.json').read_text())
selection = json.loads(Path('frozen_selection.json').read_text())
counts = {('base','smoke'):20,('region','smoke'):20,('base','val'):200,('base','test'):600}
if selection:
    counts.update({('region','val'):200,('region','test'):600})
for (stage,split),count in counts.items():
    paths = list((Path('cache')/stage/split).glob('*.json'))
    assert len(paths)==count, (stage,split,len(paths))
    names = set()
    for path in paths:
        obj = json.loads(path.read_text())
        names.add(obj['file'])
        keys = set()
        for r in obj['states']:
            key = (r['method'],r['side'],tuple(r.get('fractions',[])),r.get('cap'))
            assert key not in keys, (path,key)
            keys.add(key)
            assert r['tp']+r['fn']==r['n_gt']
            assert r['natural_recovered']+r['original_retained']==r['tp']
            assert r['tp_small']<=r['n_small']<=r['n_gt']
            assert r['compression_recovered']<=r['n_compression']<=r['n_original']
            assert r['packets']==math.ceil(r.get('bytes',0)/392)
            assert r['wire_bytes']==400*r['packets']
            if stage=='region':
                assert r['packets']<=r['cap']
                assert r['served']==bool(r.get('bytes',0))
                assert r['base_fits']==(r['base_bytes']<=392*r['cap'])
            elif r['method']=='progdtd':
                assert r['bytes']==r['y_bytes']+r['z_bytes']+r['metadata_bytes']
    assert len(names)==count
    print(stage,split,count,'images validated')

tables = ['resolution_comparison.csv','rate_distortion_detection.csv','region_exploration.csv',
          'fixed_budget_comparison.csv','bootstrap_ci.csv']
for name in tables:
    with Path(name).open() as f:
        rows = list(csv.DictReader(f))
    if selection or name not in ['region_exploration.csv','fixed_budget_comparison.csv']:
        assert rows, name
    print(name,len(rows),'rows')
for name in ['BOTTLENECK_RESULTS.md','config.json','run.sh','figures/resolution_recall.png','figures/packet_recall.png']:
    assert Path(name).stat().st_size
assert len(list(Path('examples').glob('*.400b-packets.bin')))>8
