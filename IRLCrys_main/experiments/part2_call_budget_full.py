"""Freeze the pilot complement and combine paired budget results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from crystal import read_rows, write_rows
from evaluate_study import candidate_key


def index(rows):
    data = {candidate_key(row): row for row in rows}
    if len(rows) != len(data):
        raise ValueError("Duplicate candidate keys")
    return data


def ensure(path, rows):
    if path.exists():
        if read_rows(path) != rows:
            raise ValueError(f"Frozen candidates differ from {path}")
    else:
        write_rows(path, rows, rows[0].keys())


def freeze(root, pilot, archive):
    pilot_raw = pilot/"raw.csv"
    pilot_protocol = json.loads((pilot/"protocol.json").read_text())
    if sha256(pilot_raw.read_bytes()).hexdigest() != pilot_protocol["raw_sha256"]:
        raise ValueError("Pilot input differs from its frozen checksum")
    source, used = (index(read_rows(path)) for path in (archive,pilot_raw))
    if len(source) != 300 or len(used) != 50 or any(source.get(k) != v for k,v in used.items()):
        raise ValueError("Expected the pilot cohort to match 50 of the archived group_01 candidates")
    remaining = {k:v for k,v in source.items() if k not in used}
    ensure(root/"raw.csv", list(source.values()))
    ensure(root/"remaining/raw.csv", list(remaining.values()))
    protocol = dict(pilot_protocol, pilot_only=False, attempts_per_arm=300, prior_pilot_attempts=50,
                    additional_attempts=250, raw_sha256=sha256((root/"raw.csv").read_bytes()).hexdigest(),
                    remaining_sha256=sha256((root/"remaining/raw.csv").read_bytes()).hexdigest())
    (root/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print("Verified the 50 archived candidates and froze their 250-target complement", flush=True)
    return source, used, remaining


def merge(root, pilot, source, used, remaining):
    for cap in (3,6,9):
        original = pilot/f"cap-{cap}"
        extra = root/f"remaining/cap-{cap}"
        a, b = [json.loads((path/"run.json").read_text()) for path in (original,extra)]
        policy_fields = ("mode","checkpoint","correction","seed","steps","step_lr")
        if any(a[key] != b[key] for key in policy_fields):
            raise ValueError(f"Changed solver or correction policy for cap {cap}")
        old_rows, new_rows = (index(read_rows(path/"results.csv")) for path in (original,extra))
        if old_rows.keys() != used.keys() or new_rows.keys() != remaining.keys():
            raise ValueError(f"Wrong pilot or supplemental candidate keys for cap {cap}")
        combined = {**old_rows, **new_rows}
        folder = root/f"cap-{cap}"
        ensure(folder/"results.csv",[combined[k] for k in source])
        manifest = {key:a[key] for key in policy_fields}
        manifest.update(source_csv=str((root/"raw.csv").resolve()), merged_from=[str(original),str(extra)])
        (folder/"run.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Merged 300 distinct paired candidates for each of the three budgets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","merge"))
    parser.add_argument("root",type=Path)
    parser.add_argument("pilot",type=Path)
    parser.add_argument("archive",type=Path)
    args = parser.parse_args()
    cohorts = freeze(args.root,args.pilot,args.archive)
    if args.action == "merge":
        merge(args.root,args.pilot,*cohorts)
