"""Download and verify only the WCS annotation and split metadata needed by the pilot."""
import hashlib
import argparse
import shutil
import urllib.request
from pathlib import Path

ROOT=Path("/mnt/proj/progdtd_wcs_pilot/metadata")
FILES={
    "wcs_20220205_bboxes_with_classes.zip":("https://storage.googleapis.com/public-datasets-lila/wcs/wcs_20220205_bboxes_with_classes.zip","59f5e0b7774ea35a2fd250fbdb05d493a7738602aa1450ccfbaa8d7f5147b382"),
    "wcs_splits.json":("https://storage.googleapis.com/public-datasets-lila/wcs/wcs_splits.json","c5fda786e263ef536d338d70d9f1dade9e24998770dc97538de9eb008e825c8f"),
    "wcs_mdv5a_official_predictions.zip":("https://lila.science/public/lila-md-results/wcs-camera-traps_animals_mdv5a.0.0_results.json.zip","35ae11adf913a42ca2afb2da17ac8b45034bc5cd0d0a2244e5ee1243d715efe1"),
}
parser=argparse.ArgumentParser()
parser.add_argument("--v5",action="store_true",help="also fetch LILA's precomputed V5a predictions")
args=parser.parse_args()
ROOT.mkdir(parents=True,exist_ok=True)
for name,(url,expected) in FILES.items():
    if name.startswith("wcs_mdv5a") and not args.v5:continue
    target=ROOT/name
    if not target.exists():
        temporary=ROOT/(name+".part")
        with urllib.request.urlopen(url,timeout=60) as source, temporary.open("wb") as out:
            shutil.copyfileobj(source,out)
        temporary.replace(target)
    actual=hashlib.sha256(target.read_bytes()).hexdigest()
    if actual!=expected:raise ValueError(f"WCS checksum mismatch: {name} {actual}")
    print(name,target.stat().st_size,actual)
