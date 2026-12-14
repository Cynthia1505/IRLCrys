"""Audit MP-20 split overlap and stratify the frozen Part 1 outcomes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from scipy.stats import beta

from crystal import parse_cif, read_rows, write_rows
from part1_report import BASELINES, FULL, METHODS, bootstrap, read_group


SPLITS = ("train", "val", "test")
HASH_FIELDS = ("material_id", "cif_sha256", "structure_sha256")
MATCHER_SETTINGS = dict(ltol=.20, stol=.30, angle_tol=5, primitive_cell=True,
                        scale=True, attempt_supercell=False, allow_subset=False)
UNSEEN = "Unseen composition"
UNMATCHED = "Seen composition, no match"
CLOSE = "Matched, RMS ≤ 0.10"
FAR = "Matched, RMS > 0.10"
UNKNOWN = "Unresolved"
CLOSE_RMS = .10
SMALL_N = 30
MATCHER = StructureMatcher(**MATCHER_SETTINGS, comparator=ElementComparator())


def digest(value):
    return sha256(value.encode()).hexdigest()


def normalized_fingerprint(structure):
    lattice = np.round(structure.lattice.parameters, 8).tolist()
    # Sort the sites and wrap periodic coordinates without changing the cell basis.
    coords = np.round(structure.frac_coords % 1, 8) % 1
    sites = sorted((element.symbol, *xyz) for element, xyz in zip(structure.species, coords))
    return digest(json.dumps([lattice, sites], separators=(",", ":")))


def parse_entry(item):
    split, row = item
    target_id, cif = row["material_id"], row["cif"]
    entry = dict(split=split, material_id=target_id, cif_sha256=digest(cif),
                 structure_sha256="", formula="", parse_error="")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            structure = parse_cif(cif)
        structure.remove_oxidation_states()
        entry.update(structure_sha256=normalized_fingerprint(structure),
                     formula=structure.composition.reduced_formula)
    except (ValueError, TypeError, ArithmeticError, IndexError, np.linalg.LinAlgError) as exc:
        entry["parse_error"] = str(exc)
        structure = None
    return entry, structure


def load_splits(files, pool):
    entries = {}
    structures = {}
    for split, path in files.items():
        rows = read_rows(path, required=("material_id", "cif"))
        ids = [row["material_id"] for row in rows]
        if len(set(ids)) != len(ids) or not all(ids) or not all(row["cif"] for row in rows):
            raise ValueError(f"Missing ID/CIF or duplicate material ID within {path}")
        parsed = pool.map(parse_entry, ((split, row) for row in rows), chunksize=64)
        entries[split], structures[split] = {}, {}
        for entry, structure in parsed:
            name = entry["material_id"]
            entries[split][name] = entry
            if structure is not None:
                structures[split][name] = structure
        print(f"{split}: {len(ids)} rows, {len(structures[split])} structures parsed", flush=True)
    return entries, structures


def audit_overlap(entries, output):
    counts, details = [], []
    for field in HASH_FIELDS:
        indices = {}
        for split, rows in entries.items():
            index = defaultdict(list)
            for name, entry in rows.items():
                if key := entry[field]:
                    index[key].append(name)
            indices[split] = index
        for a, b in combinations(SPLITS, 2):
            left, right = indices[a], indices[b]
            common = sorted(left.keys() & right.keys())
            counts.append(dict(key_type=field, split_a=a, split_b=b, shared_keys=len(common),
                               split_a_rows=sum(len(left[key]) for key in common),
                               split_b_rows=sum(len(right[key]) for key in common)))
            details.extend(dict(key_type=field, split_a=a, split_b=b, key=key,
                                ids_a=" ".join(sorted(left[key])), ids_b=" ".join(sorted(right[key])))
                           for key in common)
    write_rows(output/"split-overlap.csv", counts, counts[0].keys())
    write_rows(output/"split-overlap-pairs.csv", details,
               ("key_type", "split_a", "split_b", "key", "ids_a", "ids_b"))
    return counts


def training_indices(rows):
    indices = {field: defaultdict(list) for field in (*HASH_FIELDS, "formula")}
    for name, entry in rows.items():
        for field, index in indices.items():
            if key := entry[field]:
                index[key].append(name)
    return indices


def match_target(job):
    entry, target, references, exact = job
    best, errors, matches = None, [], 0
    for ref_id, ref in references:
        try:
            if not MATCHER.fit(target, ref):
                continue
            distances = MATCHER.get_rms_dist(target, ref)
            if distances is None:
                raise ValueError("RMS unavailable for a matched pair")
            match = (float(distances[0]), ref_id, float(distances[1]))
            matches += 1
            if best is None or match < best:
                best = match
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            errors.append(f"{ref_id}: {exc}")
    if target is None or errors:
        stratum = UNKNOWN
    elif not references:
        stratum = UNSEEN
    elif best is None:
        stratum = UNMATCHED
    else:
        stratum = CLOSE if best[0] <= CLOSE_RMS else FAR
    return dict(target_id=entry["material_id"], formula=entry["formula"], stratum=stratum,
                same_formula_train_count=len(references), matched_train_count=matches,
                nearest_train_id=best[1] if best else "", nearest_normalized_rms=best[0] if best else "",
                max_site_displacement_at_min_rms=best[2] if best else "",
                **{f"train_{key}_matches": " ".join(sorted(ids)) for key, ids in exact.items()},
                parse_error=entry["parse_error"], match_errors=" | ".join(errors))


def match_test_targets(groups, entries, structures, pool):
    index = training_indices(entries["train"])
    jobs, targets = [], []
    for group, (keys, _) in groups.items():
        for target_id, sample_id in keys:
            entry = entries["test"][target_id]
            reference_ids = index["formula"].get(entry["formula"], ())
            refs = [(name, structures["train"][name]) for name in reference_ids]
            exact = {field: index[field].get(entry[field], ()) for field in HASH_FIELDS}
            jobs.append((entry, structures["test"].get(target_id), refs, exact))
            targets.append((group, sample_id))
    matches = []
    print(f"Matching {len(jobs)} formal test targets against "
          f"{sum(len(job[2]) for job in jobs)} same-composition pairs", flush=True)
    for (group, sample_id), result in zip(targets, pool.map(match_target, jobs, chunksize=4)):
        matches.append(dict(group=group, sample_id=sample_id, **result))
        if len(matches) % 300 == 0:
            print(f"Matched or classified {len(matches)}/{len(jobs)} targets", flush=True)
    return matches


def exact_interval(count, n, alpha=.05):
    lo = beta.ppf(alpha / 2, count, n - count + 1) if count else 0.
    hi = beta.ppf(1 - alpha / 2, count + 1, n - count) if count < n else 1.
    return 100 * lo, 100 * hi


def summarize(groups, matches):
    all_ids = {row["target_id"] for row in matches}
    bins = {"Overall": all_ids}
    for label in (UNSEEN, UNMATCHED, CLOSE, FAR, UNKNOWN):
        bins[label] = {row["target_id"] for row in matches if row["stratum"] == label}
    bins["Seen composition"] = bins[UNMATCHED] | bins[CLOSE] | bins[FAR]
    bins["Structure match"] = bins[CLOSE] | bins[FAR]
    bins["No structure match"] = bins[UNSEEN] | bins[UNMATCHED]
    bins["Exclude exact train overlap"] = {
        row["target_id"] for row in matches
        if not any(row[f"train_{field}_matches"] for field in HASH_FIELDS)
    }

    summary, paired = [], []
    for label, ids in bins.items():
        hits = {method: [] for method in METHODS}
        unknown = Counter()
        for keys, methods in groups.values():
            subset = [key for key in keys if key[0] in ids]
            if not subset:
                continue
            for method in METHODS:
                outcomes = [methods[method][key]["Complex"] for key in subset]
                if set(outcomes) - {"True", "False", ""}:
                    raise ValueError("Unexpected joint outcome")
                hits[method].append(np.array([value == "True" for value in outcomes], dtype=int))
                unknown[method] += outcomes.count("")
        n = len(ids)
        for method in METHODS:
            estimate = bootstrap(hits[method]) if n else {}
            count = sum(int(group.sum()) for group in hits[method])
            interval = (estimate.get("lower95_pp", ""), estimate.get("upper95_pp", ""))
            if n and (n < SMALL_N or count in (0, n)):
                interval = exact_interval(count, n)
            summary.append(dict(stratum=label, method=method, targets=n, joint_hits=count,
                                unresolved=unknown[method], pmr_percent=100 * count / n if n else "",
                                lower95_percent=interval[0], upper95_percent=interval[1], small_sample=n < SMALL_N))
        for baseline in BASELINES:
            pair = bootstrap([a - b for a, b in zip(hits[FULL], hits[baseline])]) if n else dict(
                attempts=0, gains=0, losses=0, difference_pp="", lower95_pp="", upper95_pp="")
            if n and (n < SMALL_N or pair["lower95_pp"] == pair["upper95_pp"]):
                # Simultaneous intervals for paired gains and losses via Bonferroni.
                gain_lo, gain_hi = exact_interval(pair["gains"], n, alpha=.025)
                loss_lo, loss_hi = exact_interval(pair["losses"], n, alpha=.025)
                pair.update(lower95_pp=gain_lo-loss_hi, upper95_pp=gain_hi-loss_lo)
            paired.append(dict(stratum=label, baseline=baseline, small_sample=n < SMALL_N, **pair))
    return summary, paired


def plot_summary(output, summary, paired):
    strata = ("Overall", UNSEEN, UNMATCHED, CLOSE, FAR)
    position = np.arange(len(strata))
    fig, (rates, gains) = plt.subplots(1, 2, sharey=True, figsize=(12, 4.6), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.1, 1]})
    for method, offset, color in zip(METHODS, (-.24, -.08, .08, .24),
                                       ("#7C8996", "#356FA6", "#7D5A9D", "#087F72")):
        by_stratum = {r["stratum"]: r for r in summary if r["method"] == method}
        for i, stratum in enumerate(strata):
            row = by_stratum[stratum]
            if row["small_sample"]:
                continue
            p = row["pmr_percent"]
            rates.errorbar(p, i + offset,
                           xerr=[[max(0, p-row["lower95_percent"])], [max(0, row["upper95_percent"]-p)]],
                           fmt="o", color=color, capsize=2, label=method if i == 0 else None)
    for baseline, offset, color in zip(BASELINES, (-.10, .10), ("#356FA6", "#7D5A9D")):
        by_stratum = {r["stratum"]: r for r in paired if r["baseline"] == baseline}
        for i, stratum in enumerate(strata):
            row = by_stratum[stratum]
            if row["small_sample"]:
                continue
            p = row["difference_pp"]
            gains.errorbar(p, i + offset, xerr=[[max(0, p-row["lower95_pp"])], [max(0, row["upper95_pp"]-p)]],
                           fmt="o", color=color, capsize=2, label=f"vs. {baseline}" if i == 0 else None)
    counts = {r["stratum"]: r["targets"] for r in summary if r["method"] == FULL}
    labels = [f"{s}  (n={counts[s]})" + (" *" if counts[s] < SMALL_N else "") for s in strata]
    rates.set(yticks=position, yticklabels=labels, xlabel="Four-condition joint PMR (%)",
              title="Match rates by training overlap", ylim=(len(strata)-.55, -.55))
    rates.set_xlim(left=0)
    gains.axvline(0, color=".5", lw=1)
    gains.set(xlabel="Joint PMR difference (percentage points)", title="Paired IRLCrys gains")
    for ax in (rates, gains):
        ax.grid(axis="x", alpha=.22)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("MP-20 held-out generalization")
    fig.supxlabel("95% intervals are based on target resampling within test groups or exact bounds.  "
                  "* Fewer than 30 targets, results in the table.", fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(output/f"generalization-overview.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp20", type=Path, required=True)
    parser.add_argument("--part1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {f"group_{i:02}": read_group(args.part1/f"group_{i:02}"/"evaluation/candidates.csv")
              for i in range(1, 6)}
    if len({key[0] for keys, _ in groups.values() for key in keys}) != 1500:
        raise ValueError("Expected 1,500 distinct formal test targets")
    files = {split: args.mp20/f"{split}.csv" for split in SPLITS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        entries, structures = load_splits(files, pool)
        overlap = audit_overlap(entries, args.output)
        matches = match_test_targets(groups, entries, structures, pool)
    write_rows(args.output/"target-overlap.csv", matches, matches[0].keys())
    error_fields = ("split", "material_id", "parse_error")
    errors = [{key: row[key] for key in error_fields} for rows in entries.values()
              for row in rows.values() if row["parse_error"]]
    write_rows(args.output/"parse-errors.csv", errors, error_fields)
    summary, paired = summarize(groups, matches)
    write_rows(args.output/"stratified-pmr.csv", summary, summary[0].keys())
    write_rows(args.output/"paired-differences.csv", paired, paired[0].keys())
    plot_summary(args.output, summary, paired)
    manifest = dict(split_rows={split: len(rows) for split, rows in entries.items()},
                    parse_errors=len(errors), dataset_sha256={split: sha256(path.read_bytes()).hexdigest()
                                                               for split, path in files.items()},
                    formal_targets=len(matches), overlap=overlap,
                    exclusive_strata=Counter(row["stratum"] for row in matches),
                    matching=dict(**MATCHER_SETTINGS, comparator="ElementComparator", close_rms=CLOSE_RMS),
                    fingerprint="Parsed lattice lengths/angles and sorted elemental sites, wrapped fractional coordinates, 8 decimals, original cell basis.",
                    match_direction="fit(test target, train reference), then get_rms_dist for each matched pair.",
                    min_stratum_for_interpretation=SMALL_N,
                    estimator="Confirmed four-condition hits / all attempted targets.",
                    confidence_intervals="Target bootstrap stratified by original test group. For small or degenerate "
                                         "strata, exact binomial intervals and conservative bounds formed by "
                                         "subtracting Bonferroni-adjusted gain and loss intervals.")
    (args.output/"summary.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    print(f"Generalization report complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
