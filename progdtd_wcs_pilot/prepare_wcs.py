"""Select a small WCS box-annotated subset by official camera-location split."""
import argparse
import collections
import concurrent.futures
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path("/mnt/proj/progdtd_wcs_pilot")
BASE_URL = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
SEED = 1202
COUNTS = {"train": 200, "val": 200, "test": 600}


def prepare():
    archive = ROOT / "metadata/wcs_20220205_bboxes_with_classes.zip"
    with zipfile.ZipFile(archive) as z:
        source = json.load(z.open(z.namelist()[0]))
    splits = json.loads((ROOT / "metadata/wcs_splits.json").read_text())
    split_for_location = {
        str(location): split
        for split in COUNTS
        for location in splits[split]
    }
    annotations = collections.defaultdict(list)
    for annotation in source["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for image in source["images"]:
        if image["file_name"].split("/")[0] != "animals" or image.get("corrupt"):
            continue
        split = split_for_location.get(str(image["location"]))
        if split is None:
            continue
        anns = annotations[image["id"]]
        is_empty = len(anns) == 1 and anns[0]["category_id"] == 0 and not anns[0].get("bbox")
        boxes = [a["bbox"] for a in anns if a.get("bbox") and a["category_id"] != 0]
        if not is_empty and not boxes:
            continue
        if any(len(b) != 4 or b[2] <= 0 or b[3] <= 0 for b in boxes):
            continue
        area = image["width"] * image["height"]
        small = any(b[2] * b[3] / area <= .01 for b in boxes)
        timestamp = image.get("datetime")
        hour = int(timestamp[11:13]) if isinstance(timestamp, str) and len(timestamp) >= 13 else None
        night = hour is not None and (hour < 6 or hour >= 19)
        group = "empty" if is_empty else "multi" if len(boxes) >= 2 else "small" if small else "night" if night else "ordinary"
        rows[split][group].append({
            "image_id": image["id"],
            "file_name": image["file_name"],
            "location": str(image["location"]),
            "seq_id": image.get("seq_id"),
            "width": image["width"],
            "height": image["height"],
            "datetime": image["datetime"],
            "group": group,
            "small": small,
            "night_by_clock": night,
            "boxes": boxes,
            "category_ids": [a["category_id"] for a in anns if a.get("bbox") and a["category_id"] != 0],
        })
    rng = random.Random(SEED)
    selected = []
    alternatives = {}
    for split, count in COUNTS.items():
        allocation = {
            "empty": round(count * .10),
            "multi": round(count * .25),
            "small": round(count * .25),
            "night": round(count * .20),
        }
        allocation["ordinary"] = count - sum(allocation.values())
        for group, quota in allocation.items():
            candidates = rows[split][group]
            rng.shuffle(candidates)
            if len(candidates) < quota:
                raise RuntimeError(f"{split}/{group}: {len(candidates)} < {quota}")
            selected.extend(dict(row, split=split) for row in candidates[:quota])
            alternatives[split + "/" + group] = [dict(row, split=split) for row in candidates[quota:quota + 200]]
    assert len(selected) == 1000
    assert len({row["image_id"] for row in selected}) == 1000
    assert {row["location"] for row in selected if row["split"] == "train"}.isdisjoint(
        {row["location"] for row in selected if row["split"] == "test"}
    )
    (ROOT / "manifest.json").write_text(json.dumps({
        "source": str(archive),
        "official_split": str(ROOT / "metadata/wcs_splits.json"),
        "seed": SEED,
        "annotations_complete_claim": "WCS bbox release, image-level boxes only; not independently verified exhaustive",
        "rows": selected,
        "alternatives": alternatives,
    }, indent=1))
    print({s: collections.Counter(r["group"] for r in selected if r["split"] == s) for s in COUNTS})


def download(row):
    target = ROOT / "images" / row["file_name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1000:
        return "cached"
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(BASE_URL + row["file_name"], timeout=30) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    if temporary.stat().st_size < 1000:
        raise RuntimeError(f"short download: {row['file_name']}")
    temporary.replace(target)
    return "downloaded"


def attempt(row):
    try:
        download(row)
        return None
    except Exception as error:
        return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "smoke", "download"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        rows = json.loads((ROOT / "manifest.json").read_text())["rows"]
        if args.action == "smoke":
            rows = [row for row in rows if row["split"] == "test"]
            rows = [next(row for row in rows if row["group"] == group) for group in ["empty", "multi", "small", "night", "ordinary"]]
            rows += [row for row in json.loads((ROOT / "manifest.json").read_text())["rows"] if row["split"] == "test" and row not in rows][:15]
            (ROOT / "smoke_manifest.json").write_text(json.dumps(rows, indent=1))
        manifest_path = ROOT / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        alternatives = manifest["alternatives"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(executor.map(attempt, rows))
        for index, (row, first_error) in enumerate(zip(rows, outcomes)):
            if first_error is None:
                continue
            error = first_error
            while True:
                key = row["split"] + "/" + row["group"]
                if not alternatives[key]:
                    raise RuntimeError(f"No remaining alternative for {key}") from error
                replacement = alternatives[key].pop(0)
                print("replace", row["file_name"], "with", replacement["file_name"], repr(error), flush=True)
                position = next(i for i, item in enumerate(manifest["rows"]) if item["image_id"] == row["image_id"])
                manifest["rows"][position] = replacement
                if args.action == "smoke":
                    smoke = json.loads((ROOT / "smoke_manifest.json").read_text())
                    smoke[index] = replacement
                    (ROOT / "smoke_manifest.json").write_text(json.dumps(smoke, indent=1))
                manifest["alternatives"] = alternatives
                manifest_path.write_text(json.dumps(manifest, indent=1))
                row = replacement
                try:
                    download(row)
                    break
                except Exception as error:
                    continue
        print(args.action, len(rows), "downloaded or cached")
