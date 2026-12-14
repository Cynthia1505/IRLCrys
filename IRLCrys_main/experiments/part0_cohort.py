"""Freeze the MP-20 validation cohort and verify the formal test conditions."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys


FIELDS = ("material_id", "pretty_formula", "spacegroup.number", "formation_energy_per_atom", "band_gap")
SEED = 4317
COUNT = 50


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def stratum(row):
    return (bisect_left((2, 15, 74, 142, 167, 194, 230), int(float(row["spacegroup.number"]))),
            bisect_right((.1, 1., 3.), float(row["band_gap"])),
            bisect_right((-2., -1., -.5), float(row["formation_energy_per_atom"])))


def freeze(output):
    root = Path(__file__).resolve().parents[1]
    sources = {split: root.parent / "mp_20" / f"{split}.csv" for split in ("train", "val", "test")}
    by_split = {}
    hashes = {}
    for split, path in sources.items():
        rows = read(path)
        by_id = {r["material_id"]: {k: r[k] for k in FIELDS} for r in rows}
        if len(by_id) != len(rows) or "" in by_id:
            raise ValueError(f"Duplicate or empty material IDs in {path}")
        by_split[split] = by_id
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    all_ids = [key for split in by_split.values() for key in split]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("MP-20 splits overlap by material ID")

    used = set()
    files = {}
    for i in range(1, 6):
        name = f"conditions_{i:02d}.csv"
        path = root / "mp20-test-cohorts" / "conditions" / name
        rows = read(path)
        ids = {row["material_id"] for row in rows}
        if len(rows) != 300 or len(ids) != 300 or ids & used:
            raise ValueError(f"Invalid or overlapping test cohort: {path}")
        if any(by_split["test"].get(row["material_id"]) != row for row in rows):
            raise ValueError(f"Test condition differs from the reference CSV: {path}")
        used.update(ids)
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    validation = by_split["val"]
    strata = defaultdict(list)
    for material_id in sorted(validation):
        row = validation[material_id]
        strata[stratum(row)].append(row)
    rng = random.Random(SEED)
    keys = sorted(strata)
    rng.shuffle(keys)
    quotas = {key: len(strata[key]) * COUNT // len(validation) for key in keys}
    order = sorted(keys, key=lambda key: len(strata[key]) * COUNT % len(validation), reverse=True)
    for key in order[:COUNT - sum(quotas.values())]:
        quotas[key] += 1
    selected = [row for key in keys for row in rng.sample(strata[key], quotas[key])]
    rng.shuffle(selected)
    path = output / "conditions.csv"
    if path.exists():
        if read(path) != selected:
            raise ValueError("Existing validation cohort differs from the registered selection")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(selected)
        temporary.replace(path)
    (output / "cohorts.json").write_text(json.dumps({
        "validation_seed": SEED, "validation_targets": COUNT, "test_targets": len(used),
        "split_counts": {name: len(rows) for name, rows in by_split.items()},
        "split_sha256": hashes, "test_cohort_sha256": files,
        "validation_cohort_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    print(f"Verified five test groups ({len(used)} targets); froze {COUNT} held-out validation targets")


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
