"""Select nested real-trajectory training sets for the stage-two size ablation."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re


def stratum(row):
    signals = row["evidence"]["signals"]
    errors = tuple(min(2, int(signal["absolute_error"] >= signal["trigger"]) +
                       int(signal["absolute_error"] >= 2 * signal["trigger"]))
                   if signal["trigger"] else int(signal["triggered"])
                   for _, signal in sorted(signals.items()) if signal is not None)
    elements = set(re.findall(r"[A-Z][a-z]?", row["conditions"]["pretty_formula"]))
    return row["solver_step"], min(len(elements), 4), errors


def stratified(rows, count, seed):
    if len(rows) < count:
        raise ValueError(f"Requested {count} samples from a pool of {len(rows)}")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in rows:
        strata[stratum(row)].append(row)
    keys = list(strata)
    rng.shuffle(keys)
    quotas = {key: len(strata[key]) * count // len(rows) for key in keys}
    remaining = count - sum(quotas.values())
    priority = sorted(keys, key=lambda key: len(strata[key]) * count % len(rows), reverse=True)
    for key in priority[:remaining]:
        quotas[key] += 1

    # Within each stratum, give underrepresented target IDs priority.
    selected = []
    per_target = Counter()
    for key in sorted(keys, key=quotas.get, reverse=True):
        buckets = defaultdict(list)
        items = strata[key]
        rng.shuffle(items)
        for row in items:
            buckets[row["target_id"]].append(row)
        for _ in range(quotas[key]):
            target = min(buckets, key=per_target.__getitem__)
            selected.append(buckets[target].pop())
            per_target[target] += 1
            if not buckets[target]:
                del buckets[target]
    rng.shuffle(selected)
    return selected


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frame_key(row):
    return row["target_id"], row["sample_id"], row["solver_step"]


def write_subset(args):
    original = read(args.original)
    if len(original) != 3000:
        raise ValueError("The reference training set must contain 3,000 examples")
    extra = [row for path in args.extra for row in read(path)]
    if {r["target_id"] for r in original} & {r["target_id"] for r in extra}:
        raise ValueError("New trajectories must use different training targets")
    pool = original + extra
    if len({frame_key(row) for row in pool}) != len(pool):
        raise ValueError("Duplicate frame identity")
    if args.count == 1000:
        chosen = stratified(original, args.count, args.seed)
    else:
        chosen = original + stratified(extra, args.count - len(original), args.seed)
    payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in chosen)
    args.output.with_suffix(".jsonl.tmp").write_text(payload)
    args.output.with_suffix(".jsonl.tmp").replace(args.output)
    stats = {
        "examples": len(chosen), "targets": len({r["target_id"] for r in chosen}),
        "frames_per_solver_step": dict(Counter(r["solver_step"] for r in chosen)),
        "original_sha256": hashlib.sha256(args.original.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(payload.encode()).hexdigest(), "sampling_seed": args.seed,
    }
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


def write_cohorts(args):
    with args.previous.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        excluded = {r["material_id"] for r in reader}
    with args.train.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["material_id"] not in excluded]
    rows.sort(key=lambda r: r["material_id"])
    random.Random(args.seed).shuffle(rows)
    start = (args.wave - 1) * args.wave_size
    if not 0 <= start < len(rows):
        raise ValueError("No training targets for this wave")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        return
    with args.output.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[start:start + args.wave_size])
    args.output.with_suffix(".tmp").replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    subset = commands.add_parser("subset")
    subset.add_argument("--original", type=Path, required=True)
    subset.add_argument("--extra", type=Path, nargs="*", default=[])
    subset.add_argument("--count", type=int, choices=(1000, 9000), required=True)
    subset.add_argument("--seed", type=int, default=4321)
    subset.add_argument("--output", type=Path, required=True)
    cohorts = commands.add_parser("cohorts")
    cohorts.add_argument("--previous", type=Path, required=True)
    cohorts.add_argument("--train", type=Path, required=True)
    cohorts.add_argument("--output", type=Path, required=True)
    cohorts.add_argument("--wave-size", type=int, default=500)
    cohorts.add_argument("--wave", type=int, required=True)
    cohorts.add_argument("--seed", type=int, default=8765)
    args = parser.parse_args()
    (write_subset if args.command == "subset" else write_cohorts)(args)


if __name__ == "__main__":
    main()
