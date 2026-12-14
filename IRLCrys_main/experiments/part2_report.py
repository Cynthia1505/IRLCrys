"""Compare Part 2 methods on the fixed 300 shared targets."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from part1_report import bootstrap, write_csv

CONTRASTS = {
    "feedback": [("A1 scheduled", "A0 diffusion"), ("A2 feedback direct", "A1 scheduled"),
                 ("A3 prime structured", "A2 feedback direct")],
    "data": [("Real 3000", "Synthetic 3000")],
    "scale": [("Real 1000", "Real 3000"), ("Real 9000", "Real 3000")],
    "cross": [("Qwen3.5-9B", "Llama 3.1 8B"), ("Qwen3.8-27B", "Llama 3.1 8B")],
}


def load(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pairs(rows, key, method, flags, contrasts):
    groups = {}
    for row in rows:
        label = row[method]
        k = tuple(row[name] for name in key)
        if k in groups.setdefault(label, {}):
            raise ValueError(f"Duplicate {label} candidate {k}")
        groups[label][k] = row
    results = []
    for metric in flags:
        for left, right in contrasts:
            if groups[left].keys() != groups[right].keys():
                raise ValueError(f"Mismatched candidate IDs for {left} vs {right}")
            keys = sorted(groups[left])
            lhs, rhs = (np.array([groups[m][key][metric] == "True" for key in keys], dtype=int) for m in (left, right))
            results.append(dict(metric=metric, method=left, reference=right, method_hits=int(lhs.sum()),
                                reference_hits=int(rhs.sum()), **bootstrap([lhs-rhs])))
    return results


def main(folder, section):
    if section == "same-state":
        from part2_same_state import METHODS
        rows = load(folder / "proposals.csv")
        contrasts = list(zip(METHODS[1:], METHODS))
        report = pairs(rows, ["target_id"], "method", ["parsed", "accepted"], contrasts)
        detail = json.loads((folder / "details.json").read_text())
        scored = []
        nominal = ["formation_energy_per_atom", "band_gap", "spacegroup"]
        for row in detail:
            for method, event in row["results"].items():
                before, after = (event.get(k, {}).get("signals", {}) for k in ("before", "after"))
                result = dict(target_id=row["target_id"], method=method, accepted=event["accepted"], reason=event["reason"])
                for name in nominal:
                    result[name+"_error_delta"] = after[name]["absolute_error"]-before[name]["absolute_error"] if name in before and name in after else ""
                scored.append(result)
        write_csv(folder / "property-changes.csv", scored)
    else:
        rows = load(folder / "candidates.csv")
        if sum(row["method"] == "Raw LLM" for row in rows) != 300:
            raise ValueError("Expected 300 shared Raw proposals")
        report = pairs(rows, ["target_id", "sample_id"], "method", ["Complex"], CONTRASTS[section])
    write_csv(folder / "contrasts.csv", report)
    fig, ax = plt.subplots(figsize=(9, 1.8 + .55*len(report)), layout="constrained")
    for i,r in enumerate(report):
        est, lo, hi = (r[k] for k in ("difference_pp","lower95_pp","upper95_pp"))
        ax.errorbar(est, i, xerr=[[max(0.,est-lo)], [max(0.,hi-est)]], fmt="o", capsize=3, color="#217276")
    labels = [f"{r['method']} vs. {r['reference']}" + (f" ({r['metric']})" if section == "same-state" else "") for r in report]
    ax.axvline(0, color="0.6", linewidth=1)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Paired difference (percentage points; 95% CI)")
    ax.invert_yaxis()
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"contrasts.{suffix}", dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("section", choices=("same-state", *CONTRASTS))
    args = parser.parse_args()
    main(args.folder, args.section)
