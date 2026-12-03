"""Re-evaluate the old '+8' result with the same four-tile states and cap."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path('/mnt/proj/progdtd_wcs_pilot')
sys.path.insert(0, str(ROOT))
from analyze_regions import boxes_for, feasible, matched, predictions, select, subset_bytes, tile_scores

truth = {r['file_name']: r for r in json.loads((ROOT/'manifest.json').read_text())['rows']}
orig = {r['file_name']: r['original'] for r in map(json.loads, (ROOT/'results/mdv6c_all.jsonl').read_text().splitlines())}
old = list(csv.DictReader((ROOT/'results/region_analysis_test_256_summary.csv').open()))
old = {r['method']: float(r['missed_recovery']) for r in old if r['extra_packets'] == '8'}
counts = dict.fromkeys(['low_threshold', 'old_oracle', 'corrected_oracle'], 0)
denom = 0
for row in map(json.loads, (ROOT/'results/region_test_256.jsonl').read_text().splitlines()):
    name = row['file_name']
    gt = truth[name]
    boxes = boxes_for(gt)
    hits, _ = matched(boxes, predictions(orig[name], 1, 1))
    missed = set(range(len(boxes))) - hits
    denom += len(missed)
    scales = [row['test_size'][i] / gt[k] for i,k in enumerate(('width','height'))]
    states = [matched(boxes, predictions(p, *scales))[0] for p in row['states']]
    sizes = row['record_bytes']
    masks = feasible(sizes, 8)
    low = select('low_threshold', masks, sizes, tile_scores(gt, orig[name], .1), states, hits)
    previous = select('oracle', masks, sizes, [], states, hits)
    best = max(masks, key=lambda m: (len(states[m] & missed), len(states[m] & hits), -subset_bytes(sizes,m)))
    assert len(states[best] & missed) >= len(states[low] & missed)
    for method, mask in zip(counts, (low, previous, best)):
        counts[method] += len(states[mask] & missed)
assert counts['low_threshold']/denom == old['low_threshold']
assert counts['old_oracle']/denom == old['oracle']
Path('oracle_audit.json').write_text(json.dumps({'denominator': denom, 'counts': counts,
    'rates': {k:v/denom for k,v in counts.items()}}, indent=2))
