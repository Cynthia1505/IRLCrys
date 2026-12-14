"""Score nested PMR tiers and plot paired method results."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from pymatgen.core import Composition
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crystal import parse_cif, read_rows, write_rows
from pipeline import save_json

TIERS = ("Basic 1", "Basic 2", "Single", "Complex")
PROPERTIES = ("formation_energy_per_atom", "band_gap")
METRICS = ("composition", "spacegroup", *PROPERTIES)


def candidate_key(row):
    return row["target_id"], row["sample_id"]


@lru_cache(maxsize=512)
def predicted(cif):
    from study_properties import evaluate
    return evaluate(parse_cif(cif))


def cumulative(flags):
    parts = [flags[:length] for length in range(1, len(flags) + 1)]
    return [False if False in part else None if None in part else True for part in parts]


def spacegroup(structure, row, symprec=.2):
    try:
        group = SpacegroupAnalyzer(structure, symprec=symprec, angle_tolerance=5).get_space_group_number()
        return group == int(float(row["spacegroup.number"]))
    except (ValueError, TypeError, RuntimeError):
        return None


def independent_score(text, row, use_properties, reference_counts=None):
    invalid = False, [False] * (4 if use_properties else 2), {}, False
    if not text:
        return invalid
    try:
        structure = parse_cif(text)
        if not np.isfinite(structure.volume) or structure.volume <= 1e-6:
            return invalid
    except (ValueError, TypeError, RuntimeError):
        return invalid
    flags = [structure.composition.reduced_composition == Composition(row["pretty_formula"]).reduced_composition,
             spacegroup(structure, row)]
    exact = None if reference_counts is None else structure.composition.get_el_amt_dict() == reference_counts
    values = {}
    if use_properties:
        values = predicted(text)
        flags.extend(None if key not in values else abs(float(values[key]) - float(row[key])) <= tolerance
                     for key, tolerance in zip(PROPERTIES, (.1, .3)))
    return True, flags, values, exact


def score(text, row, use_properties):
    valid, flags, values, _ = independent_score(text, row, use_properties)
    return valid, cumulative(flags), values


def bootstrap(totals, successes, rng):
    ids = rng.integers(0, len(totals), size=(2000, len(totals)))
    values = successes[ids].sum(axis=1) / totals[ids].sum(axis=1)
    return np.quantile(values, [.025, .975]).tolist()


def plot(output, stages, tiers, total, targets, caption):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
    labels = list(stages)
    xx = np.arange(len(tiers))
    offsets = np.linspace(-.29, .29, len(labels)) if len(labels) > 1 else [0]
    colors = plt.get_cmap("Dark2").colors
    for i, name in enumerate(labels):
        metrics = [stages[name]["pmr"][tier] for tier in tiers]
        values = np.array([entry["rate"] for entry in metrics]) * 100
        intervals = np.array([entry["lower_bound_ci95"] for entry in metrics]).T * 100
        errors = np.maximum(0, np.vstack((values - intervals[0], intervals[1] - values)))
        ax[0].errorbar(xx + offsets[i], values, yerr=errors, fmt="o", capsize=3,
                       label=name, color=colors[i % len(colors)])
    ax[0].set_xticks(xx, tiers)
    ax[0].set_ylabel("PMR (% of all attempts)")
    ax[0].set_ylim(-2, 102)
    ax[0].grid(axis="y", alpha=.25)
    ax[0].set_title("Nested constraint matches", loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    raw = stages["Raw LLM"]
    methods = labels[1:]
    if methods:
        names = [f"{m} · {tier}" for m in methods for tier in tiers]
        lost = [-stages[m]["pmr"][tier]["lost"] for m in methods for tier in tiers]
        gained = [stages[m]["pmr"][tier]["gained"] for m in methods for tier in tiers]
        y = np.arange(len(names))
        ax[1].barh(y, lost, color="#c35b44", label="Lost")
        ax[1].barh(y, gained, color="#168875", label="Gained")
        ax[1].set_yticks(y, names, fontsize=7)
        ax[1].invert_yaxis()
        ax[1].set_xlabel("Paired candidates")
        ax[1].legend(frameon=False)
        ax[1].set_title("Changes from the same raw proposals", loc="left")
    else:
        counts = [total, raw["valid"], *(raw["pmr"][t]["matched"] for t in tiers)]
        ranks = np.arange(len(counts))
        ax[1].barh(ranks, counts, color="#18798a")
        ax[1].set_yticks(ranks, ["Attempts", "Valid CIF", *tiers])
        ax[1].invert_yaxis()
        ax[1].bar_label(ax[1].containers[0], padding=4)
        ax[1].set_xlim(0, max(counts) * 1.13)
        ax[1].set_title("Proposal quality", loc="left")
    fig.suptitle(f"Llama 3.1 8B  ·  {caption}  ·  {targets} targets / {total} candidates")
    for fmt in ("png", "pdf"):
        fig.savefig(output / f"pmr.{fmt}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--properties", action="store_true")
    parser.add_argument("--references", type=Path, help="Score exact atom counts using the reference CIFs")
    parser.add_argument("--caption", default="validation")
    parser.add_argument("--profile", action="store_true", help="Record offline scoring time separately")
    args = parser.parse_args()
    started = perf_counter()
    proposals = [r for path in args.proposals for r in read_rows(path)]
    keys = [candidate_key(row) for row in proposals]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected nonempty unique proposal keys")
    conditions = [json.loads(row["conditions_json"]) for row in proposals]
    references = {}
    if args.references:
        target_ids = {key[0] for key in keys}
        for row in read_rows(args.references, required=("material_id", "cif")):
            key = row["material_id"]
            if key in target_ids:
                references[key] = parse_cif(row["cif"]).composition.get_el_amt_dict()
        if references.keys() != target_ids:
            raise ValueError("Missing reference CIFs for some target IDs")
    stage_rows = {"Raw LLM": proposals}
    for entry in args.method:
        name, path = entry.split("=", 1)
        method_rows = read_rows(path)
        rows = {candidate_key(r): r for r in method_rows}
        if len(rows) != len(method_rows) or set(rows) != set(keys):
            raise ValueError(f"Candidate IDs differ for {name}")
        stage_rows[name] = [rows[key] for key in keys]

    groups = defaultdict(list)
    for i, (target, _) in enumerate(keys):
        groups[target].append(i)
    sizes = np.array([len(indices) for indices in groups.values()])
    tiers = TIERS if args.properties else TIERS[:2]
    results, details = {}, []
    baseline = {}
    baseline_known = {}
    raw_property_errors = None
    for name, rows in stage_rows.items():
        valid, independent, values, exact = zip(*(independent_score(
            r.get("cif", "") if name == "Raw LLM" else r.get("refined_cif", ""),
            condition, args.properties, references.get(key[0]),
        ) for r, condition, key in zip(rows, conditions, keys)))
        scores = [cumulative(flags) for flags in independent]
        stats = {}
        for j, tier in enumerate(tiers):
            flags = [v[j] for v in scores]
            hits = np.array([flag is True for flag in flags])
            known = np.array([flag is not None for flag in flags])
            if name == "Raw LLM":
                baseline[tier] = hits
                baseline_known[tier] = known
            grouped_hits = np.array([hits[idx].sum() for idx in groups.values()])
            stats[tier] = {
                "matched": int(hits.sum()), "rate": float(hits.mean()),
                "unresolved": sum(flag is None for flag in flags),
                "upper_bound": float((hits | ~known).mean()),
                "lower_bound_ci95": bootstrap(sizes, grouped_hits, np.random.default_rng(1234)),
                "gained": int((hits & ~baseline[tier] & baseline_known[tier]).sum()),
                "lost": int((~hits & known & baseline[tier]).sum()),
                "paired_unresolved": int((~(known & baseline_known[tier])).sum()),
            }
        results[name] = {
            "valid": sum(valid), "pmr": stats,
            "individual": {metric: summarize(flags) for metric, flags in zip(METRICS, zip(*independent))},
            "llm_calls": sum(int(r.get("llm_calls") or 0) for r in rows),
            "accepted": sum(int(r.get("accepted_corrections") or 0) for r in rows),
            "rejected": sum(int(r.get("rejected_corrections") or 0) for r in rows),
            "refinement_seconds": sum(float(r.get("refinement_seconds") or 0) for r in rows),
        }
        if args.properties:
            errors = {key: np.array([abs(float(p[key]) - float(c[key])) if key in p else np.nan
                                     for p, c in zip(values, conditions)]) for key in PROPERTIES}
            if raw_property_errors is None:
                raw_property_errors = errors
            results[name]["paired_property_mae"] = {}
            for key, current in errors.items():
                initial = raw_property_errors[key]
                common = np.isfinite(initial) & np.isfinite(current)
                results[name]["paired_property_mae"][key] = {
                    "scorable": int(np.isfinite(current).sum()), "common_with_raw": int(common.sum()),
                    "raw_mae": float(initial[common].mean()) if common.any() else None,
                    "current_mae": float(current[common].mean()) if common.any() else None,
                }
        if args.references:
            results[name]["exact_atom_counts"] = summarize(exact)
        for key, ok, flags, individual, props, exact_count in zip(keys, valid, scores, independent, values, exact):
            details.append({"method": name, "target_id": key[0], "sample_id": key[1], "valid": ok,
                            **dict(zip(tiers, flags)),
                            **{f"{metric}_hit": hit for metric, hit in zip(METRICS, individual)},
                            "exact_atom_counts": exact_count if args.references else None,
                            "formation_energy_per_atom": props.get("formation_energy_per_atom"),
                            "band_gap": props.get("band_gap")})
    evaluated = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "candidates.csv", details, details[0].keys())
    save_json(args.output / "summary.json", {"targets": len(groups), "attempts": len(keys), "methods": results})
    plot(args.output, results, tiers, len(keys), len(groups), args.caption)
    if args.profile:
        ended = perf_counter()
        save_json(args.output / "offline-timing.json", {"wall_seconds": ended-started,
                  "evaluation_seconds": evaluated-started, "export_seconds": ended-evaluated,
                  "attempts_per_method": len(keys), "methods": len(results)})
    print(f"Scored {len(keys)} candidates for {len(results)} stages in {args.output}", flush=True)


def summarize(flags):
    successes = sum(value is True for value in flags)
    unresolved = sum(value is None for value in flags)
    return {"matched": successes, "attempts": len(flags), "unresolved": unresolved,
            "rate": successes / len(flags), "upper_bound": (successes + unresolved) / len(flags)}


if __name__ == "__main__":
    main()
