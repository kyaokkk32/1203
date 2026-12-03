"""Verify the published experiment artifact inventory with Python's standard library."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
failures = []
count = 0
with (root / 'ARTIFACT_MANIFEST.csv').open(newline='') as handle:
    for row in csv.DictReader(handle):
        path = root / row['path']
        count += 1
        if not path.is_file():
            failures.append(f"Missing file: {row['path']}")
            continue
        data = path.read_bytes()
        if len(data) != int(row['bytes']) or hashlib.sha256(data).hexdigest() != row['sha256']:
            failures.append(f"Checksum mismatch: {row['path']}")
if failures:
    raise SystemExit('\n'.join(failures))
print(f'Verified {count} experiment artifacts.')
