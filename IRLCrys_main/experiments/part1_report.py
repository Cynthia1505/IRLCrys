"""Score contrasts and hit transitions from paired Part 1 candidate files."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW = "Raw LLM"
FULL = "IRLCrys"
BASELINES = ("REcrysllmgen", "REflowllm")
METHODS = (RAW, *BASELINES, FULL)
METRICS = ("Complex", "composition_hit", "spacegroup_hit",
           "formation_energy_per_atom_hit", "band_gap_hit")
FLAGS = {"True": "hit", "False": "miss", "": "unknown"}
TRANSITIONS = {
    ("hit", "hit"): "retained", ("hit", "miss"): "lost",
    ("miss", "hit"): "rescued", ("miss", "miss"): "still_missed",
}


def read_group(path):
    methods = {method: {} for method in METHODS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["target_id"], row["sample_id"])
            method = methods[row["method"]]
            if key in method:
                raise ValueError(f"Duplicate candidate {key} in {path}")
            method[key] = row
    keys = sorted(methods[RAW])
    if len(keys) != 300 or len({key[0] for key in keys}) != len(keys) or any(
        set(rows) != set(keys) for rows in methods.values()
    ):
        raise ValueError(f"Expected four complete, paired methods over 300 targets in {path}")
    return keys, methods


def transitions(group, keys, methods):
    rows = []
    for method in METHODS[1:]:
        for metric in METRICS:
            raw_rows = [methods[RAW][key] for key in keys]
            final_rows = [methods[method][key] for key in keys]
            cohorts = {"All": [(raw, final) for raw, final in zip(raw_rows, final_rows)]}
            if metric == "Complex":
                cohorts["Valid composition-matched Raw"] = [
                    (raw, final) for raw, final in cohorts["All"]
                    if raw["valid"] == "True" and raw["composition_hit"] == "True"
                ]
            for cohort, pairs in cohorts.items():
                counts = Counter((FLAGS[raw[metric]], FLAGS[final[metric]]) for raw, final in pairs)
                for raw_hit in FLAGS.values():
                    denominator = sum(counts[raw_hit, state] for state in FLAGS.values())
                    for final_hit in FLAGS.values():
                        count = counts[raw_hit, final_hit]
                        rows.append(dict(group=group, method=method, metric=metric, cohort=cohort,
                                         raw_state=raw_hit, final_state=final_hit,
                                         transition=TRANSITIONS.get((raw_hit, final_hit), "unresolved"),
                                         count=count, raw_state_total=denominator,
                                         rate=count / denominator if denominator else "",
                                         raw_invalid=sum(raw["valid"] != "True" for raw, _ in pairs),
                                         final_invalid=sum(final["valid"] != "True" for _, final in pairs)))
    return rows


def bootstrap(deltas, seed=2345):
    rng = np.random.default_rng(seed)
    resampled = sum(delta[rng.integers(0, len(delta), size=(5000, len(delta)))].sum(axis=1)
                    for delta in deltas)
    attempts = sum(len(delta) for delta in deltas)
    lo, hi = np.quantile(resampled / attempts, [.025, .975])
    gains = sum(int(np.count_nonzero(delta == 1)) for delta in deltas)
    losses = sum(int(np.count_nonzero(delta == -1)) for delta in deltas)
    return dict(attempts=attempts, gains=gains, losses=losses,
                difference_pp=100 * (gains - losses) / attempts, lower95_pp=100 * lo, upper95_pp=100 * hi)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def forest(output, rows):
    groups = list(dict.fromkeys(row["group"] for row in rows))
    fig, ax = plt.subplots(figsize=(8, 1.8 + .48 * len(groups)), layout="constrained")
    for baseline, offset, color in zip(BASELINES, (-.12, .12), ("#326DA8", "#008576")):
        subset = [row for row in rows if row["baseline"] == baseline]
        estimates = np.array([row["difference_pp"] for row in subset])
        bounds = np.array([[row["lower95_pp"] for row in subset], [row["upper95_pp"] for row in subset]])
        ax.errorbar(estimates, np.arange(len(groups)) + offset,
                    xerr=np.maximum(0., np.stack((estimates - bounds[0], bounds[1] - estimates))),
                    fmt="o", color=color, capsize=3, label=f"IRLCrys vs. {baseline}")
    ax.axvline(0, color="0.5", lw=1)
    ax.set(yticks=np.arange(len(groups)), yticklabels=groups, xlabel="Joint PMR difference (percentage points)",
           title="Paired comparison with 95% bootstrap confidence intervals")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.42 if len(groups) == 1 else -.27), ncol=2, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"paired-differences.{suffix}", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    groups, paired, moved, observations, seen = {}, [], [], [], set()
    for path in args.scores:
        group = path.parent.parent.name
        keys, methods = read_group(path)
        if seen.intersection(keys) or group in groups:
            raise ValueError(f"Repeated target or group: {group}")
        seen.update(keys)
        hits = {name: np.array([methods[name][key]["Complex"] == "True" for key in keys], dtype=int)
                for name in METHODS}
        groups[group] = hits
        paired.extend(dict(group=group, baseline=baseline, **bootstrap([hits[FULL] - hits[baseline]]))
                      for baseline in BASELINES)
        moved.extend(transitions(group, keys, methods))
        observations.append(methods)

    if len(groups) > 1:
        paired.extend(dict(group="Overall", baseline=baseline,
                           **bootstrap([hits[FULL] - hits[baseline] for hits in groups.values()]))
                      for baseline in BASELINES)
        merged = {name: {key: row for group in observations for key, row in group[name].items()}
                  for name in METHODS}
        moved.extend(transitions("Overall", sorted(seen), merged))

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired-differences.csv", paired)
    write_csv(args.output / "hit-transitions.csv", moved)
    forest(args.output, paired)
    print(f"Verified {len(seen)} paired targets and wrote {args.output}")


if __name__ == "__main__":
    main()
