"""Download official MegaDetector weights to the isolated pilot directory."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/proj/progdtd_wcs_pilot/models")
MODELS = {
    "md_v5a.0.0.pt": "https://zenodo.org/records/13357337/files/md_v5a.0.0.pt?download=1",
    "MDV6-yolov9-c.pt": "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1",
    "MDV6-yolov9-e-1280.pt": "https://zenodo.org/records/15398270/files/MDV6-yolov9-e-1280.pt?download=1",
}
manifest = {}
for name, url in MODELS.items():
    target = ROOT / name
    partial = target.with_suffix(target.suffix + ".part")
    if not target.exists():
        print("download", name, flush=True)
        urllib.request.urlretrieve(url, partial)
        if partial.stat().st_size < 1_000_000:
            raise RuntimeError(f"Model file too small: {name}")
        partial.replace(target)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest[name] = {"source": url, "bytes": target.stat().st_size, "sha256": sha}
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2))
    print(name, manifest[name]["bytes"], sha, flush=True)
