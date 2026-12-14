"""Compare frozen IRLCrys final candidates with all MP-20 reference structures."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from crystal import read_rows
from part1_report import FULL, read_group
from part4_composition_overlap import METRICS, export, first_geometry_match, read_conditions
from part4_generalization import MATCHER_SETTINGS, load_splits, parse_entry

SPLITS = ("train", "val", "test")
SPACEGROUP_TOLERANCE = dict(symprec=.20, angle_tolerance=5)
REFERENCE_SCOPES = (
    ("Full MP-20", SPLITS, False),
    ("Full MP-20 excluding own target", SPLITS, True),
    ("Train + validation", ("train", "val"), False),
    ("Train + test", ("train", "test"), False),
    ("Train only", ("train",), False),
)
NOVELTY_SCOPES = ("Full MP-20", "Train + validation", "Train + test", "Train only")
NOVELTY_COHORTS = ("Valid final CIFs", "Four-condition joint hits")


def load_candidates(part1):
    candidates, seen = [], set()
    for index in range(1, 6):
        group = f"group_{index:02}"
        folder = part1 / group
        keys, methods = read_group(folder / "evaluation/candidates.csv")
        raw = read_rows(folder / "full/results.csv", required=("target_id", "sample_id", "refined_cif"))
        final = {(row["target_id"], row["sample_id"]): row for row in raw}
        if set(final) != set(keys) or len(final) != len(raw) or seen.intersection(keys):
            raise ValueError(f"Final candidate IDs do not match the frozen score files in {group}")
        seen.update(keys)
        candidates.extend((group, final[key], methods[FULL][key]) for key in keys)
    if len({row["target_id"] for _, row, _ in candidates}) != 1500:
        raise ValueError("Expected 1,500 distinct targets")
    return candidates


def parse_candidate(item):
    group, final, score = item
    name, cif = final["target_id"], final["refined_cif"]
    if cif:
        entry, structure = parse_entry(("IRLCrys", {"material_id":name,"cif":cif}))
    else:
        entry = dict(formula="", cif_sha256="", structure_sha256="", parse_error="Missing final CIF")
        structure = None
    valid = structure is not None and np.isfinite(structure.volume) and structure.volume > 1e-6
    if score["valid"] not in ("True", "False") or valid != (score["valid"] == "True"):
        raise ValueError(f"Final CIF validity differs from Part 1 for {name}")
    hit = score["Complex"] == "True"
    if hit and not valid:
        raise ValueError(f"Invalid CIF received a joint hit for {name}")
    spacegroup = None
    if valid:
        try:
            spacegroup = SpacegroupAnalyzer(structure, **SPACEGROUP_TOLERANCE).get_space_group_number()
        except (ValueError, TypeError, RuntimeError) as exc:
            entry["parse_error"] = f"Space group unavailable: {exc}"
        actual = (spacegroup == int(float(json.loads(final["conditions_json"])["spacegroup.number"]))
                  if spacegroup is not None else None)
        expected = {"True": True, "False": False, "": None}[score["spacegroup_hit"]]
        if actual != expected:
            raise ValueError(f"Recomputed space group differs from Part 1 for {name}")
    row = dict(group=group, target_id=name, sample_id=final["sample_id"], valid_cif=valid,
               joint_hit=hit, joint_score=score["Complex"], final_formula=entry["formula"],
               final_spacegroup=spacegroup, error=entry["parse_error"])
    return row, entry, structure


def match_library(candidates, entries, structures, conditions, pool, reference_splits, exclude_target):
    reference_by_formula = defaultdict(list)
    ref_conditions, ref_formulas, ref_splits = Counter(), Counter(), {}
    ref_cif_hash, ref_structure_hash = Counter(), Counter()
    for split in reference_splits:
        if entries[split].keys() != conditions[split].keys() or structures[split].keys() != entries[split].keys():
            raise ValueError(f"Incomplete reference library: {split}")
        ref_conditions.update(conditions[split].values())
        ref_formulas.update(formula for formula, _ in conditions[split].values())
        for name, item in sorted(entries[split].items()):
            if name in ref_splits:
                raise ValueError(f"Duplicate reference material ID: {name}")
            ref_splits[name] = split
            ref_cif_hash[item["cif_sha256"]] += 1
            ref_structure_hash[item["structure_sha256"]] += 1
            reference_by_formula[item["formula"]].append((name, structures[split][name]))

    jobs, rows = [], []
    for row, entry, structure in candidates:
        name, formula, spacegroup = row["target_id"], row["final_formula"], row["final_spacegroup"]
        if name not in entries["test"]:
            raise ValueError(f"Expected a test-set reference CIF for {name}")
        target = entries["test"][name] if exclude_target else {}
        target_condition = conditions["test"][name] if exclude_target else (None, None)
        valid = row["valid_cif"]
        cif_hash, structure_hash = entry["cif_sha256"], entry["structure_sha256"]
        exact_cif = ref_cif_hash[cif_hash] > (cif_hash == target.get("cif_sha256")) if valid else None
        exact_normalized = (ref_structure_hash[structure_hash] > (structure_hash == target.get("structure_sha256"))
                            if valid else None)
        options = reference_by_formula.get(formula, ())
        if exclude_target:
            options = [option for option in options if option[0] != name]
        if valid and options:
            # Try the paired target first so reuse of the target geometry is explicit.
            target_first = sorted(options, key=lambda option: option[0] != name)
            jobs.append((name, (structure, target_first)))
        combination = (formula, spacegroup)
        rows.append(dict(**row, formula_seen=ref_formulas[formula] > (formula == target_condition[0]) if valid else None,
                         formula_spacegroup_seen=(ref_conditions[combination] > (combination == target_condition)
                                                  if spacegroup else None),
                         exact_cif=exact_cif, exact_normalized_structure=exact_normalized,
                         exact_duplicate=exact_cif or exact_normalized))
    print(f"{len(rows)} attempts; {sum(r['valid_cif'] for r in rows)} valid CIFs; "
          f"{sum(r['joint_hit'] for r in rows)} joint hits. Geometry: {len(jobs)} candidates, "
          f"{sum(len(job[1][1]) for job in jobs)} possible reference pairs.", flush=True)
    matches = dict(zip((name for name, _ in jobs),
                       pool.map(first_geometry_match, (job for _, job in jobs), chunksize=8)))
    for row in rows:
        name = row["target_id"]
        matched = matches.get(name, "")
        row.update(geometry_match=bool(matched) if row["valid_cif"] else None,
                   geometry_reference_id=matched, geometry_reference_split=ref_splits.get(matched, ""),
                   geometry_matches_own_target=(matched == name) if row["valid_cif"] else None)
    return rows


def summarize(rows):
    groups = {
        "All attempts": rows,
        "Valid final CIFs": [row for row in rows if row["valid_cif"]],
        "Four-condition joint hits": [row for row in rows if row["joint_hit"]],
    }
    totals = []
    for cohort, records in groups.items():
        for key, _ in (*METRICS, ("exact_cif", ""), ("exact_normalized_structure", ""),
                       ("geometry_matches_own_target", "")):
            count = sum(row[key] is True for row in records)
            known = sum(row[key] is not None for row in records)
            totals.append(dict(cohort=cohort, metric=key, cohort_size=len(records), assessable=known,
                               overlaps=count, assessed_no_overlap=known-count, unassessable=len(records)-known,
                               overlap_per_cohort=count/len(records), overlap_per_assessable=count/known if known else None))
    return totals


def plot(output, totals):
    labels = dict(METRICS)
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for cohort, offset, color in (("Valid final CIFs", -.17, "#356FA6"),
                                  ("Four-condition joint hits", .17, "#087F72")):
        selected = [r for r in totals if r["cohort"] == cohort and r["metric"] in labels]
        heights = 100 * np.array([r["overlap_per_assessable"] for r in selected])
        bars = ax.barh(np.arange(len(labels)) + offset, heights, height=.28, color=color,
                       label=f"{cohort} (n={selected[0]['cohort_size']:,})")
        ax.bar_label(bars, labels=[f"{p:.2f}% ({r['overlaps']:,}/{r['assessable']:,})"
                                   for p,r in zip(heights,selected)], padding=4, fontsize=9)
    ax.set(yticks=np.arange(len(labels)), yticklabels=labels.values(), xlabel="Overlap with MP-20 (%)",
           xticks=np.arange(0, 101, 20), xlim=(0,100),
           title="IRLCrys final candidates vs. the full MP-20 library")
    ax.spines[["top", "right"]].set_visible(False)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.17), ncol=2, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(output/f"library-overlap.{suffix}", dpi=200)
    plt.close(fig)


def plot_reference_sensitivity(output, totals):
    labels = dict(METRICS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    for ax, cohort in zip(axes, ("Valid final CIFs", "Four-condition joint hits")):
        cohort_rows = [row for row in totals if row["cohort"] == cohort]
        colors = ("#8794A1", "#356FA6", "#7D5A9D", "#B45A29", "#087F72")
        for (scope, _, _), offset, color in zip(REFERENCE_SCOPES, np.linspace(-.32,.32,5), colors):
            series = [row for row in cohort_rows if row["reference_scope"] == scope and row["metric"] in labels]
            heights = [100 * row["overlap_per_assessable"] for row in series]
            ax.barh(np.arange(len(labels))+offset, heights, height=.14, color=color, label=scope)
            for i, rate in enumerate(heights):
                ax.text(rate+1, i+offset, f"{rate:.1f}%", va="center", fontsize=7)
        ax.set(yticks=np.arange(len(labels)), yticklabels=labels.values(), xlabel="Overlap (%)",
               xticks=np.arange(0,101,20), xlim=(0,111), title=f"{cohort} (n={cohort_rows[0]['cohort_size']:,})")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("IRLCrys novelty under different MP-20 reference libraries")
    for suffix in ("pdf", "png"):
        fig.savefig(output/f"reference-sensitivity.{suffix}", dpi=200)
    plt.close(fig)


def summarize_novelty(totals):
    rows = []
    for scope in NOVELTY_SCOPES:
        for row in totals:
            if (row["reference_scope"] != scope or row["cohort"] not in NOVELTY_COHORTS
                    or row["metric"] not in dict(METRICS)):
                continue
            novel = row["assessed_no_overlap"]
            rows.append(dict(reference_scope=scope, cohort=row["cohort"], metric=row["metric"],
                             cohort_size=row["cohort_size"], assessable=row["assessable"],
                             matches=row["overlaps"], novel=novel, unassessable=row["unassessable"],
                             novelty_rate=novel/row["assessable"]))
    return rows


def plot_novelty(output, rows):
    fig, ax = plt.subplots(figsize=(9,4.6), layout="constrained")
    positions = np.arange(len(NOVELTY_SCOPES))
    for cohort, offset, color in (("Valid final CIFs", -.17, "#356FA6"),
                                  ("Four-condition joint hits", .17, "#087F72")):
        subset = [row for row in rows if row["cohort"] == cohort]
        rates = [100 * row["novelty_rate"] for row in subset]
        bars = ax.barh(positions+offset, rates, height=.28, color=color, label=cohort)
        ax.bar_label(bars, labels=[f"{rate:.2f}% ({row['novel']:,}/{row['assessable']:,})"
                                   for row,rate in zip(subset,rates)], padding=4, fontsize=9)
    ax.set(yticks=positions, yticklabels=("Full MP-20", "Exclude test split", "Exclude validation split", "Train only"),
           xlabel="No geometric match in the reference library (%)", xticks=np.arange(0,101,20), xlim=(0,100),
           title="Geometric novelty of IRLCrys final candidates")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.17), ncol=2, frameon=False)
    for suffix in ("pdf","png"):
        fig.savefig(output/f"geometric-novelty.{suffix}",dpi=200)
    plt.close(fig)


def plot_novelty_overview(output, rows):
    lookup = {(row["cohort"], row["metric"], row["reference_scope"]): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(13,4.9), layout="constrained", sharey=True)
    for ax, cohort in zip(axes, NOVELTY_COHORTS):
        cells = [[lookup[cohort,key,scope] for scope in NOVELTY_SCOPES] for key,_ in METRICS]
        values = [[100 * row["novelty_rate"] for row in line] for line in cells]
        heatmap = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i,line in enumerate(cells):
            for j,row in enumerate(line):
                rate = values[i][j]
                ax.text(j,i,f"{rate:.2f}%\n{row['novel']:,}/{row['assessable']:,}",ha="center",va="center",
                        color="white" if rate > 62 else "#152737",fontsize=9)
        ax.set(xticks=range(4), xticklabels=("Full MP-20","Exclude test","Exclude validation","Train only"),
               yticks=range(4), yticklabels=("Reduced formula","Formula + space group","Geometric structure",
                                             "Exact CIF / structure fingerprint"),
               title=f"{cohort} (n={cells[0][0]['cohort_size']:,})")
    fig.colorbar(heatmap,ax=axes,shrink=.8,label="Novelty (%)")
    fig.suptitle("IRLCrys novelty by criterion and reference library")
    for suffix in ("pdf","png"):
        fig.savefig(output / f"novelty-overview.{suffix}", dpi=200)
    plt.close(fig)


def write_novelty_reports(output, totals):
    novelty = summarize_novelty(totals)
    geometry = [row for row in novelty if row["metric"] == "geometry_match"]
    export(output/"novelty-summary.csv", novelty)
    export(output/"geometric-novelty.csv", geometry)
    plot_novelty(output, geometry)
    plot_novelty_overview(output, novelty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp20", type=Path, required=True)
    parser.add_argument("--part1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    candidates = load_candidates(args.part1)
    paths = {split: args.mp20 / f"{split}.csv" for split in SPLITS}
    conditions = {split: read_conditions(path) for split, path in paths.items()}
    all_rows, sensitivity = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        entries, structures = load_splits(paths, pool)
        parsed = list(pool.map(parse_candidate, candidates, chunksize=12))
        for scope, splits, exclude_target in REFERENCE_SCOPES:
            print(f"Reference scope: {scope}", flush=True)
            rows = match_library(parsed, entries, structures, conditions, pool, splits, exclude_target)
            totals = summarize(rows)
            if scope == "Full MP-20":
                full_rows, full_totals = rows, totals
            all_rows.extend(dict(reference_scope=scope, **row) for row in rows)
            sensitivity.extend(dict(reference_scope=scope, **row) for row in totals)
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.output/"candidate-overlap.csv", full_rows)
    export(args.output/"overlap-summary.csv", full_totals)
    export(args.output/"reference-sensitivity-candidates.csv", all_rows)
    export(args.output/"reference-sensitivity.csv", sensitivity)
    write_novelty_reports(args.output, sensitivity)
    plot(args.output, full_totals)
    plot_reference_sensitivity(args.output, sensitivity)
    protocol = dict(reference_rows={split: len(entries[split]) for split in SPLITS},
                    reference_scopes={scope: dict(splits=splits, exclude_own_target=exclude_target)
                                      for scope,splits,exclude_target in REFERENCE_SCOPES},
                    candidate_source=str(args.part1), candidate_formula="Reduced formula parsed from final CIF.",
                    reference_formula="Reduced formula from MP-20 pretty_formula; geometric prefilter uses CIF composition.",
                    candidate_spacegroup=SPACEGROUP_TOLERANCE, reference_spacegroup="MP-20 spacegroup.number.",
                    structure_matcher=dict(**MATCHER_SETTINGS, comparator="ElementComparator"),
                    novelty_report="For each matching criterion, novelty is the fraction of assessable CIFs with "
                                   "no match in the reference scope. Report valid final CIFs and joint hits.",
                    geometry_reference_order="The corresponding test reference is tried first.",
                    exact_duplicate="Original CIF or normalized parsed structure fingerprint. The parsed fingerprint uses "
                                    "eight decimal places, sorted elemental sites and wrapped fractional coordinates.",
                    joint_hit="Complex=True in the frozen Part 1 evaluation/candidates.csv.",
                    denominator="Invalid outputs are unassessable. Report overlap per attempted candidate and per assessable CIF.")
    (args.output/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    print(f"Library overlap audit complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
