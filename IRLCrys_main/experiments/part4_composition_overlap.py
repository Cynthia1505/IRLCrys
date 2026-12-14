"""Measure compositional and structural overlap between the MP-20 splits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.core import Composition

from part4_generalization import MATCHER, MATCHER_SETTINGS, load_splits

SPLITS = ("Train", "Validation", "Test")
FILENAMES = ("train.csv", "val.csv", "test.csv")
METRICS = (
    ("formula_seen", "Reduced formula"),
    ("formula_spacegroup_seen", "Reduced formula and space group"),
    ("geometry_match", "Geometric structure match"),
    ("exact_duplicate", "Exact duplicate"),
)


@lru_cache(maxsize=None)
def reduced_formula(formula):
    return Composition(formula).reduced_formula


def read_conditions(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    conditions = {row["material_id"]: (reduced_formula(row["pretty_formula"]), int(row["spacegroup.number"]))
                  for row in records}
    if len(conditions) != len(records) or not all(conditions) or not all(
        formula and 1 <= group <= 230 for formula, group in conditions.values()
    ):
        raise ValueError(f"Expected unique material IDs, nonempty formulas and valid space groups in {path}")
    return conditions


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def overlap_rows(formulas):
    rows = []
    for source, source_records in formulas.items():
        source_counts = Counter(source_records.values())
        for reference, reference_records in formulas.items():
            common = source_counts.keys() & set(reference_records.values())
            seen_rows = sum(source_counts[f] for f in common)
            rows.append(dict(source=source, reference=reference, source_rows=len(source_records),
                             seen_rows=seen_rows, row_overlap=seen_rows / len(source_records),
                             source_unique_formulas=len(source_counts), shared_formulas=len(common),
                             formula_overlap=len(common) / len(source_counts)))
    return rows


def test_membership(formulas, formal_ids):
    train = set(formulas["Train"].values())
    validation = set(formulas["Validation"].values())
    return [dict(material_id=name, reduced_formula=formula, seen_in_train=formula in train,
                 seen_in_validation=formula in validation, formal_cohort=name in formal_ids)
            for name, formula in formulas["Test"].items()]


def test_summary(test):
    rows = []
    for cohort, records in (("MP-20 test", test), ("Formal test cohort", [x for x in test if x["formal_cohort"]])):
        total_formulas = len({row["reduced_formula"] for row in records})
        for train, val in ((True, True), (True, False), (False, True), (False, False)):
            matches = [row for row in records if (row["seen_in_train"], row["seen_in_validation"]) == (train, val)]
            unique = len({row["reduced_formula"] for row in matches})
            rows.append(dict(cohort=cohort, seen_in_train=train, seen_in_validation=val, rows=len(matches),
                             total_rows=len(records), row_fraction=len(matches) / len(records),
                             unique_formulas=unique, total_unique_formulas=total_formulas,
                             formula_fraction=unique / total_formulas))
    return rows


def first_geometry_match(job):
    source, candidates = job
    for name, reference in candidates:
        if MATCHER.fit(source, reference):
            return name
    return ""


def structural_membership(conditions, entries, structures, pool, formal_ids):
    memberships, totals = [], []
    for reference in SPLITS:
        by_formula = defaultdict(list)
        for name, entry in sorted(entries[reference].items()):
            by_formula[entry["formula"]].append((name, structures[reference][name]))
        ref_conditions = set(conditions[reference].values())
        ref_formulas = {formula for formula, _ in ref_conditions}
        ref_hashes = {field: {row[field] for row in entries[reference].values()}
                      for field in ("cif_sha256", "structure_sha256")}
        for source in SPLITS:
            if source == reference:
                continue
            source_conditions = conditions[source]
            candidates = {name: by_formula.get(entry["formula"], ())
                          for name, entry in entries[source].items()}
            jobs = [(name, (structures[source][name], options)) for name, options in candidates.items() if options]
            print(f"{source} vs {reference}: {len(jobs)} sources with CIF-composition references, "
                  f"{sum(len(job[1][1]) for job in jobs)} possible pairs", flush=True)
            matches = dict(zip((name for name, _ in jobs),
                               pool.map(first_geometry_match, (job for _, job in jobs), chunksize=8)))
            rows = []
            for name, (formula, spacegroup) in source_conditions.items():
                entry = entries[source][name]
                same_cif = entry["cif_sha256"] in ref_hashes["cif_sha256"]
                same_normalized = entry["structure_sha256"] in ref_hashes["structure_sha256"]
                geometry_ref = matches.get(name, "")
                rows.append(dict(source=source, reference=reference, material_id=name, reduced_formula=formula,
                                 spacegroup=spacegroup, formal_cohort=source == "Test" and name in formal_ids,
                                 formula_seen=formula in ref_formulas,
                                 formula_spacegroup_seen=(formula, spacegroup) in ref_conditions,
                                 geometry_match=bool(geometry_ref), geometry_reference_id=geometry_ref,
                                 exact_cif=same_cif, exact_normalized_structure=same_normalized,
                                 exact_duplicate=same_cif or same_normalized))
            memberships.extend(rows)
            groups = [(source, rows)]
            if source == "Test":
                groups.append(("Formal test", [row for row in rows if row["formal_cohort"]]))
            for label, group in groups:
                for field, _ in (*METRICS, ("exact_cif", ""), ("exact_normalized_structure", "")):
                    total = sum(row[field] for row in group)
                    totals.append(dict(source=label, reference=reference, metric=field,
                                       matches=total, source_rows=len(group), fraction=total / len(group)))
    return memberships, totals


def plot(path, totals):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    lookup = {(row["source"], row["reference"], row["metric"]): row["fraction"] for row in totals}
    for ax, (metric, title) in zip(axes.flat, METRICS):
        matrix = 100 * np.array([[lookup.get((a, b, metric), np.nan) for b in SPLITS] for a in SPLITS])
        colors = plt.colormaps["Blues"].with_extremes(bad="#f0f1f3")
        heatmap = ax.imshow(matrix, vmin=0, vmax=25, cmap=colors)
        for i in range(3):
            for j in range(3):
                value = matrix[i, j]
                label = "—" if np.isnan(value) else f"{value:.2f}%"
                ax.text(j, i, label, ha="center", va="center", color="white" if value > 15 else "#142333")
        ax.set(xticks=range(3), xticklabels=SPLITS, yticks=range(3), yticklabels=SPLITS,
               title=title, xlabel="Reference split", ylabel="Source split")
    fig.colorbar(heatmap, ax=axes, shrink=.8, label="Overlap (%)")
    fig.suptitle("MP-20 overlap across splits")
    for suffix in ("pdf", "png"):
        fig.savefig(path / f"split-overlap.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp20", type=Path, required=True)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    files = {label: args.mp20 / filename for label, filename in zip(SPLITS, FILENAMES)}
    conditions = {label: read_conditions(path) for label, path in files.items()}
    formulas = {label: {name: formula for name, (formula, _) in rows.items()}
                for label, rows in conditions.items()}
    cohort = {}
    for index in range(1, 6):
        group = read_conditions(args.cohorts / f"conditions_{index:02}.csv")
        if len(group) != 300 or cohort.keys() & group.keys():
            raise ValueError("Expected five disjoint groups of 300 targets")
        cohort.update(group)
    if any(conditions["Test"].get(name) != key for name, key in cohort.items()):
        raise ValueError("Formal cohort conditions differ from the MP-20 test split")

    args.output.mkdir(parents=True, exist_ok=True)
    matrix = overlap_rows(formulas)
    test = test_membership(formulas, cohort.keys())
    export(args.output / "split-overlap.csv", matrix)
    export(args.output / "test-composition-membership.csv", test)
    export(args.output / "test-overlap-summary.csv", test_summary(test))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        entries, structures = load_splits(files, pool)
        for label in SPLITS:
            if structures[label].keys() != conditions[label].keys():
                raise ValueError(f"{label} has missing or unparseable CIFs")
        members, totals = structural_membership(conditions, entries, structures, pool, cohort.keys())
    export(args.output / "overlap-rates.csv", totals)
    export(args.output / "overlap-membership.csv", members)
    plot(args.output, totals)
    protocol = {
        "denominator": "All rows in the source split or formal cohort.",
        "formula": "Pymatgen reduced formula derived from MP-20 pretty_formula.",
        "spacegroup": "MP-20 spacegroup.number.",
        "geometry": "Match within the reduced CIF composition. The source counts once if "
                    "StructureMatcher.fit(source, reference) succeeds for any reference.",
        "matcher": dict(**MATCHER_SETTINGS, comparator="ElementComparator"),
        "exact_duplicate": "Identical original CIF hash or normalized parsed structure hash. "
                           "The parsed fingerprint uses lattice parameters and sorted elemental sites "
                           "with wrapped fractional coordinates and eight decimal places in the original basis.",
    }
    (args.output / "overlap-protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"Overlap audit complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
