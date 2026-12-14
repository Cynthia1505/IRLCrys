"""Sensitivity and seed analyses for the paired Part 1 tests."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_study import METRICS, PROPERTIES, cumulative, independent_score, spacegroup
from crystal import parse_cif
from part1_report import BASELINES, FULL, METHODS, RAW, bootstrap, read_group, write_csv

SCENARIOS = ((.1, .3, .2), (.05, .3, .2), (.15, .3, .2), (.1, .2, .2),
             (.1, .5, .2), (.1, .3, .1), (.1, .3, .3))
COLORS = ("#66778B", "#3575A9", "#9B6438", "#07846F")


def raw_rows(path):
    with path.open(newline="") as stream:
        return {(row["target_id"], row["sample_id"]): row for row in csv.DictReader(stream)}


def export(fig, dest, name):
    for suffix in ("png", "pdf"):
        fig.savefig(dest / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def sensitivity(root, output):
    paths = dict(zip(METHODS, ("raw/proposals.csv", "diffusion/results.csv", "flow.csv", "full/results.csv")))
    cohorts = []
    for group in sorted(root.glob("group_*")):
        keys, scores = read_group(group / "evaluation/candidates.csv")
        raw = raw_rows(group / paths[RAW])
        conditions = {key: json.loads(raw[key]["conditions_json"]) for key in keys}
        flags = {}
        for method, path in paths.items():
            candidates = raw if method == RAW else raw_rows(group / path)
            condition_flags = []
            for key in keys:
                fixed = scores[method][key]
                if fixed["valid"] != "True":
                    condition_flags.append([False] * len(SCENARIOS))
                    continue
                structure = parse_cif(candidates[key]["cif" if method == RAW else "refined_cif"])
                condition = conditions[key]
                symmetry = {tol: spacegroup(structure, condition, tol) for tol in (.1, .2, .3)}
                composition = {"True": True, "False": False, "": None}[fixed["composition_hit"]]
                errors = [abs(float(fixed[name]) - float(condition[name])) if fixed[name] else None for name in PROPERTIES]
                condition_flags.append([
                    cumulative([composition, symmetry[sym], *[
                        error <= tol if error is not None else None
                        for error, tol in zip(errors, (energy, gap))
                    ]])[-1] for energy, gap, sym in SCENARIOS
                ])
            array = np.array(condition_flags, dtype=object).T
            base = np.array([scores[method][key]["Complex"] == "True" for key in keys])
            if not np.array_equal(array[0] == True, base):
                raise ValueError(f"Default tolerance does not reproduce original scores for {group.name} / {method}")
            flags[method] = array
        cohorts.append(flags)
        print(f"Rescored {group.name}", flush=True)
    rates, contrasts = [], []
    for i, (energy, gap, sym) in enumerate(SCENARIOS):
        config = dict(energy_tolerance=energy, gap_tolerance=gap, symprec=sym)
        for method in METHODS:
            values = np.concatenate([group[method][i] for group in cohorts])
            matched, unknown = int(sum(values == True)), int(sum(values == None))
            rates.append(dict(**config, method=method, matched=matched, unresolved=unknown,
                              attempts=len(values), pmr=matched / len(values), upper_bound=(matched + unknown) / len(values)))
        for baseline in BASELINES:
            contrasts.append(dict(**config, baseline=baseline, **bootstrap([
                (group[FULL][i] == True).astype(int) - (group[baseline][i] == True).astype(int) for group in cohorts
            ])))
    write_csv(output / "sensitivity.csv", rates)
    write_csv(output / "sensitivity-paired.csv", contrasts)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for j, (key, label) in enumerate(zip(config, ("Formation energy (eV/atom)", "Band gap (eV)", "Space-group tolerance (Å)"))):
        default = dict(zip(config, SCENARIOS[0]))
        def panel(rows, col, value):
            return sorted((row for row in rows if row[col] == value
                           and all(row[k] == v for k, v in default.items() if k != key)), key=lambda row: row[key])
        for method, color in zip(METHODS, COLORS):
            selected = panel(rates, "method", method)
            axes[0, j].plot([r[key] for r in selected], [100*r["pmr"] for r in selected], "o-", color=color, label=method)
        for baseline, color in zip(BASELINES, COLORS[1:]):
            selected = panel(contrasts, "baseline", baseline)
            x = [r[key] for r in selected]
            axes[1, j].plot(x, [r["difference_pp"] for r in selected], "o-", color=color, label=f"IRLCrys vs. {baseline}")
            axes[1, j].fill_between(x, [r["lower95_pp"] for r in selected], [r["upper95_pp"] for r in selected],
                                    color=color, alpha=.13)
        for ax in axes[:, j]:
            ax.axvline(default[key], color=".75", linewidth=1, zorder=0)
            ax.set_xticks(x)
        axes[1, j].axhline(0, linewidth=1, color=".75")
        axes[1, j].set_xlabel(label)
    axes[0, 0].set_ylabel("Joint PMR (%)")
    axes[1, 0].set_ylabel("Paired difference (pp)")
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[1, 1].legend(frameon=False, fontsize=8)
    export(fig, output, "sensitivity")


def seeds(root, output):
    sources = [root / "group_01/evaluation/candidates.csv", *[
        output / f"seed_{n}/evaluation/candidates.csv" for n in (3456, 4567)
    ]]
    groups = [read_group(path) for path in sources]
    keys = groups[0][0]
    if any(ordered != keys for ordered, _ in groups):
        raise ValueError("Seed comparison requires the same ordered targets")
    hits = [{method: np.array([data[method][key]["Complex"] == "True" for key in keys], dtype=int)
             for method in METHODS} for _, data in groups]
    rows, pmr = [], []
    for seed, flags in zip((2345, 3456, 4567), hits):
        pmr.extend(dict(seed=seed, method=m, attempts=len(keys), hits=int(v.sum()), pmr=v.mean())
                   for m, v in flags.items())
        rows.extend(dict(seed=str(seed), baseline=b, **bootstrap([flags[FULL] - flags[b]])) for b in BASELINES)
    rng = np.random.default_rng(2345)
    sample = rng.integers(0, len(keys), size=(5000, len(keys)))
    for baseline in BASELINES:
        delta = np.stack([flags[FULL] - flags[baseline] for flags in hits])
        means = delta.mean(axis=0)
        lo, hi = np.quantile(means[sample].mean(axis=1), [.025, .975])
        rows.append(dict(seed="Pooled", baseline=baseline, attempts=delta.size, gains=int((delta == 1).sum()),
                         losses=int((delta == -1).sum()), difference_pp=100*means.mean(),
                         lower95_pp=100*lo, upper95_pp=100*hi))
    write_csv(output / "seed-pmr.csv", pmr)
    write_csv(output / "seed-paired.csv", rows)
    from part1_report import forest
    forest(output, [dict(row, group=row["seed"]) for row in rows])
def primary(root, output):
    summaries = []
    for path in sorted(root.glob("group_*/evaluation/candidates.csv")):
        keys, data = read_group(path)
        summaries.append((path.parent.parent.name, keys, data))
    out = []
    for method in METHODS:
        per_group = []
        unknown = []
        for name, keys, data in summaries:
            flags = np.array([data[method][key]["Complex"] for key in keys])
            known = (flags == "True").astype(int)
            bounds = bootstrap([known])
            per_group.append(known)
            missing = int((flags == "").sum())
            unknown.append(missing)
            out.append(dict(group=name, method=method, attempted=len(known), matched=int(known.sum()),
                            unresolved=missing, pmr_pct=bounds["difference_pp"],
                            lower95_pct=bounds["lower95_pp"], upper95_pct=bounds["upper95_pp"]))
        bounds = bootstrap(per_group)
        out.append(dict(group="Overall", method=method, attempted=bounds["attempts"], matched=bounds["gains"],
                        unresolved=sum(unknown), pmr_pct=bounds["difference_pp"],
                        lower95_pct=bounds["lower95_pp"], upper95_pct=bounds["upper95_pp"]))
    write_csv(output / "primary-joint-pmr.csv", out)


def retention(root, output):
    groups = [read_group(path) for path in sorted(root.glob("group_*/evaluation/candidates.csv"))]
    result = []
    for population, state in (("Retention", "True"), ("Rescue", "False"), ("Rescue: valid composition-matched", "False")):
        samples = []
        for keys, scores in groups:
            eligible = [key for key in keys if scores[RAW][key]["Complex"] == state and (
                population != "Rescue: valid composition-matched"
                or scores[RAW][key]["valid"] == scores[RAW][key]["composition_hit"] == "True"
            )]
            if eligible:
                samples.append({method: np.array([scores[method][key]["Complex"] for key in eligible])
                                for method in METHODS[1:]})
        for method in METHODS[1:]:
            flags = [(group[method] == "True").astype(int) for group in samples]
            bounds = bootstrap(flags)
            count = sum(int(flag.sum()) for flag in flags)
            unknown = sum(int((group[method] == "").sum()) for group in samples)
            result.append(dict(population=population, comparison=method, confirmed_hits=count,
                               attempts=bounds["attempts"], unknown=unknown,
                               upper_bound_pct=100*(count+unknown)/bounds["attempts"], estimate_pct=bounds["difference_pp"], lower95_pct=bounds["lower95_pp"],
                               upper95_pct=bounds["upper95_pp"]))
        for baseline in BASELINES:
            diffs = [(group[FULL] == "True").astype(int) - (group[baseline] == "True").astype(int) for group in samples]
            bounds = bootstrap(diffs)
            result.append(dict(population=population, comparison=f"IRLCrys vs. {baseline}", confirmed_hits="",
                               attempts=bounds["attempts"], unknown="", upper_bound_pct="", estimate_pct=bounds["difference_pp"],
                               lower95_pct=bounds["lower95_pp"], upper95_pct=bounds["upper95_pp"]))
    write_csv(output / "retention-rescue.csv", result)
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    categories = list(dict.fromkeys(row["population"] for row in result))
    for i, (method, color) in enumerate(zip(METHODS[1:], COLORS[1:])):
        rows = [row for row in result if row["comparison"] == method]
        x = np.arange(len(rows)) + (i-1)*.23
        rate = np.array([row["estimate_pct"] for row in rows])
        errors = np.maximum(0., np.array([rate - [row["lower95_pct"] for row in rows],
                                         [row["upper95_pct"] for row in rows] - rate]))
        ax.errorbar(x, rate, yerr=errors, fmt="o", capsize=4, color=color, label=method)
    ax.set(xticks=range(len(categories)), xticklabels=categories, ylabel="Confirmed match rate (%)")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    export(fig, output, "retention-rescue")
    with (root / "paired/hit-transitions.csv").open() as f:
        transitions = [r for r in csv.DictReader(f) if r["group"] == "Overall"
                       and r["metric"] == "Complex" and r["cohort"] == "All"]
    labels = ("hit", "miss", "unknown")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for ax, method in zip(axes, METHODS[1:]):
        counts = {(r["raw_state"], r["final_state"]): int(r["count"]) for r in transitions if r["method"] == method}
        matrix = np.array([[counts[a,b] for b in labels] for a in labels])
        fraction = np.divide(matrix, matrix.sum(axis=1, keepdims=True), out=np.zeros_like(matrix, dtype=float),
                             where=matrix.sum(axis=1, keepdims=True) > 0)
        ax.imshow(fraction, cmap="Blues", vmin=0, vmax=1)
        ax.set(title=method, xticks=range(3), xticklabels=labels, yticks=range(3), yticklabels=labels,
               xlabel="Final state")
        for i, j in np.ndindex(matrix.shape):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if fraction[i,j] > .55 else "black")
    axes[0].set_ylabel("Raw state")
    export(fig, output, "hit-transition-matrices")

    errors = []
    for method in METHODS[1:]:
        for metric in PROPERTIES:
            first, final = [], []
            for path, (keys, scores) in zip(sorted(root.glob("group_*/raw/proposals.csv")), groups):
                proposals = raw_rows(path)
                for key in keys:
                    raw_value, final_value = (scores[name][key][metric] for name in (RAW, method))
                    if raw_value and final_value:
                        target = float(json.loads(proposals[key]["conditions_json"])[metric])
                        first.append(abs(float(raw_value) - target))
                        final.append(abs(float(final_value) - target))
            errors.append(dict(method=method, metric=metric, paired_targets=len(first),
                               raw_mae=np.mean(first), final_mae=np.mean(final), change=np.mean(np.array(final)-first)))
    write_csv(output / "paired-property-errors.csv", errors)



def mechanism(root, output):
    from collections import Counter, defaultdict
    from random import Random
    base = output / "mechanism"
    with (base / "branches.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (base / "status.csv").open() as f:
        status = list(csv.DictReader(f))
    events = json.loads((base / "events.json").read_text())
    observed, by_target, groups = [], defaultdict(list), defaultdict(list)
    for row in rows:
        cond = json.loads(row["conditions_json"])
        trigger = row["triggered"].split(";")
        scores = [independent_score(row[field], cond, True) for field in ("keep_cif", "applied_cif")]
        detail = {k: row[k] for k in ("target_id", "sample_id", "trigger_step", "solver_step",
                                     "steps_after", "moment", "accepted", "triggered")}
        for label, (ok, flags, values, _) in zip(("keep", "applied"), scores):
            detail[f"{label}_valid"] = ok
            detail[f"{label}_joint"] = cumulative(flags)[-1]
            for metric, flag in zip(METRICS, flags):
                detail[f"{label}_{metric}_hit"] = flag
            for metric in PROPERTIES:
                detail[f"{label}_{metric}_error"] = abs(values[metric] - float(cond[metric])) if metric in values else None
        observed.append(detail)
        by_target[row["target_id"]].append(detail)
        entry = dict(joint=int(detail["applied_joint"] is True)-int(detail["keep_joint"] is True),
                     lost_any=int(any(before is True and after is False
                                      for before, after in zip(scores[0][1], scores[1][1]))))
        for metric in PROPERTIES:
            before, after = (detail[f"{label}_{metric}_error"] for label in ("keep", "applied"))
            if metric in trigger and before is not None and after is not None:
                entry[metric] = after-before
        sg = [detail[f"{label}_spacegroup_hit"] for label in ("keep", "applied")]
        if "spacegroup" in trigger and None not in sg:
            entry["spacegroup"] = int(not sg[1])-int(not sg[0])
        moments = [row["moment"]] if row["moment"] != "next_and_final" else ["next", "final"]
        for moment in moments:
            groups["All triggered", moment].append(entry)
            if row["accepted"] == "True":
                groups["Accepted only", moment].append(entry)
    write_csv(base / "branch-scores.csv", observed)
    stats = []
    for (cohort, moment), values in groups.items():
        for metric in ("joint", "lost_any", "spacegroup", *PROPERTIES):
            series = np.array([point[metric] for point in values if metric in point])
            if not len(series):
                continue
            idx = np.random.default_rng(4317).integers(0, len(series), size=(5000, len(series)))
            lo, hi = np.quantile(series[idx].mean(axis=1), [.025, .975])
            stats.append(dict(cohort=cohort, moment=moment, metric=metric, targets=len(series),
                              estimate=series.mean(), lower95=lo, upper95=hi))
    write_csv(base / "mechanism-summary.csv", stats)
    reasons = Counter(entry["reason"] or entry["status"] for entry in status)
    save = {"targets": len(status), "status_counts": dict(Counter(entry["status"] for entry in status)),
            "reasons": dict(reasons), "targets_with_missing_signal": sum(bool(entry["missing_evidence"]) for entry in status)}
    (base / "screening.json").write_text(json.dumps(save, indent=2)+"\n")
    rng = Random(json.loads((base / "cohort.json").read_text())["case_seed"])
    cases = []
    categories = defaultdict(list)
    for entry in status:
        categories[entry["reason"] or entry["status"]].append(entry)
    for reason, pool in sorted(categories.items()):
        target = rng.choice(sorted(pool, key=lambda row: row["target_id"]))
        name = target["target_id"]
        cases.append({"category": reason, "category_count": len(pool), "candidate": target,
                      "decision": events.get(name), "scored_branches": by_target[name]})
    (base / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2)+"\n")
    with (base / "cases.md").open("w") as f:
        f.write("# First-trigger correction cases\n\n")
        for case in cases:
            target, decision = case["candidate"], case["decision"] or {}
            f.write(f"## {case['category']} ({case['category_count']} targets)\n\n")
            f.write(f"Target {target['target_id']}. Trigger step {target['trigger_step'] or 'none'}.\n\n")
            if decision:
                for label, field in (("Trigger evidence", "before"), ("LLM proposal", "raw_output"),
                                     ("Diagnosis", "diagnosis"), ("Actual edits", "actual_edits"), ("Error", "error")):
                    value = decision.get(field)
                    if value is not None:
                        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
                        f.write(f"**{label}**\n\n```text\n{text}\n```\n\n")
                f.write("| Step | Moment | Keep joint match | Apply joint match |\n| --- | --- | --- | --- |\n")
                for data in case["scored_branches"]:
                    f.write(f"| {data['solver_step']} | {data['moment']} | {data['keep_joint']} | {data['applied_joint']} |\n")
                f.write("\n")
    triggered_cases = [case for case in cases if case["scored_branches"]]
    if triggered_cases:
        case_fig, case_axes = plt.subplots(len(triggered_cases), 2, squeeze=False,
                                          figsize=(11, 2.4*len(triggered_cases)), layout="constrained")
        for axes_row, case in zip(case_axes, triggered_cases):
            branch_rows = case["scored_branches"]
            steps = [int(row["solver_step"]) for row in branch_rows]
            for ax, metric, label, threshold in zip(axes_row, PROPERTIES, ("Formation energy (eV/atom)", "Band gap (eV)"), (.1, .3)):
                for branch, color, style in (("keep", COLORS[1], "--"), ("applied", COLORS[-1], "-")):
                    ys = [row[f"{branch}_{metric}_error"] for row in branch_rows]
                    ax.plot(steps, ys, style, marker="o", color=color, label=branch.capitalize())
                ax.axhline(threshold, color=".6", linewidth=1)
                ax.set(title=f"{case['category'].replace('_', ' ').capitalize()} · {case['candidate']['target_id']}",
                       xlabel="Solver step", ylabel=label, xticks=steps)
        case_axes[0, 0].legend(frameon=False)
        export(case_fig, base, "case-trajectories")
    metrics = ("joint", "lost_any", "spacegroup", *PROPERTIES)
    labels = ("Joint match difference (pp)", "Previously matched condition lost (%)", "Space-group error difference (pp)",
              "Formation energy error difference (eV/atom)", "Band gap error difference (eV)")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    timeline = ["immediate", "next", "final"]
    for ax, metric, label in zip(axes.flat, metrics, labels):
        for i, (cohort, color) in enumerate(zip(("All triggered", "Accepted only"), (COLORS[1], COLORS[-1]))):
            series = [r for r in stats if r["cohort"] == cohort and r["metric"] == metric]
            x = [timeline.index(r["moment"])+(i-.5)*.12 for r in series]
            scale = 1 if metric in PROPERTIES else 100
            center = np.array([scale*r["estimate"] for r in series])
            bounds = np.array([[scale*r["lower95"] for r in series], [scale*r["upper95"] for r in series]])
            if len(x):
                ax.errorbar(x, center, yerr=np.maximum(0., [center-bounds[0], bounds[1]-center]),
                            fmt="o", color=color, capsize=3, label=cohort)
        ax.axhline(0, color=".6", lw=1)
        ax.set(title=label, xticks=range(3), xticklabels=["Immediate", "Next check", "Final"])
    axes.flat[0].legend(frameon=False)
    axes.flat[-1].axis("off")
    export(fig, base, "mechanism")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("sensitivity", "seeds", "retention", "mechanism", "primary"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    destination = args.root / "supplement"
    destination.mkdir(parents=True, exist_ok=True)
    {"sensitivity": sensitivity, "seeds": seeds, "retention": retention, "mechanism": mechanism, "primary": primary}[args.analysis](args.root, destination)
