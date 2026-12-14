"""Combine Part 2 paired contrasts, correction metrics and training distributions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from part1_report import bootstrap


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def forest(ax, rows, labels, color, xlim=(-5.5, 4.5)):
    if len(rows) != len(labels):
        raise ValueError("Labels must match the contrast table")
    pos = np.arange(len(rows))
    value, lower, upper = (
        np.array([float(row[field]) for row in rows])
        for field in ("difference_pp", "lower95_pp", "upper95_pp")
    )
    ax.errorbar(value, pos, xerr=[value-lower, upper-value], fmt="o", markersize=4.5,
                color=color, capsize=3, linewidth=1.4)
    ax.axvline(0, color="#687b89", linestyle="--", linewidth=.9)
    ax.set(yticks=pos, yticklabels=labels, xlim=xlim, ylim=(len(rows)-.6,-.4))
    ax.tick_params(axis="y", labelsize=8)
    ax.margins(y=.22)
    for i, row in enumerate(rows):
        ax.text(xlim[-1]-.12, i-.16, f"{row['method_hits']} vs. {row['reference_hits']}",
                ha="right", va="center", fontsize=7.2, color="#45596d")
    ax.grid(axis="x", alpha=.25)


def budget_panel(fig, placement, root, blue, teal):
    budgets = (3, 6, 9)
    summary = json.loads((root / "summary.json").read_text())
    arms = summary["arms"]
    scores = {cap: {} for cap in ("raw", "diffusion", *budgets)}
    methods = {"Raw LLM":"raw", "REcrysllmgen":"diffusion", **{f"Cap {cap}":cap for cap in budgets}}
    for row in table(root / "scores/candidates.csv"):
        if row["method"] not in methods:
            continue
        records = scores[methods[row["method"]]]
        key = row["target_id"], row["sample_id"]
        if key in records:
            raise ValueError(f"Duplicate budget score for {key}")
        records[key] = int(row["Complex"] == "True")
    keys = sorted(scores[3])
    if len(keys) != 300 or set(arms) != set(map(str, budgets)):
        raise ValueError("Expected the three completed 300-target arms")
    hits, means = [], []
    for source in ("raw", "diffusion"):
        baseline = summary[f"{source}_baseline"]
        if scores[source].keys() != scores[3].keys() or baseline["attempts"] != len(keys):
            raise ValueError(f"The {source} baseline does not match the paired cohort")
        if sum(scores[source].values()) != baseline["joint_hits"]:
            raise ValueError(f"{source} hit count differs from the source scores")
        hits.append(baseline["joint_hits"])
    for cap in budgets:
        arm = arms[str(cap)]
        if scores[cap].keys() != scores[3].keys() or arm["attempts"] != len(keys):
            raise ValueError(f"Budget {cap} does not match the paired cohort")
        if sum(scores[cap].values()) != arm["joint_hits"]:
            raise ValueError(f"Budget {cap} hit count differs from the source scores")
        hits.append(arm["joint_hits"])
        means.append(arm["mean_llm_calls"])

    grid = placement.subgridspec(1, 3, wspace=.71)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    rates = 100 * np.asarray(hits) / len(keys)
    plot_specs = (
        (axes[0], means, [f"{n:.2f}" for n in means], budgets,
         "Actual correction calls", "Mean calls per target", "LLM call cap", 10, blue),
        (axes[1], rates, [f"{rate:.2f}%\n{n}/300" for rate,n in zip(rates,hits)], ("Raw", "Diffusion", *budgets),
         "Joint match rate", "Joint PMR (%)", "Baseline and LLM call cap", 32,
         ["#8998a8",blue,teal,teal,teal]),
    )
    for ax, values, labels, groups, title, ylabel, xlabel, ceiling, color in plot_specs:
        positions = np.arange(len(groups))
        ax.bar(positions, values, color=color, width=.53)
        for i, (val, label) in enumerate(zip(values, labels)):
            ax.text(i, val+ceiling*.025, label, ha="center", va="bottom", fontsize=8)
        ax.set(xticks=positions, xticklabels=groups, ylim=(0,ceiling), xlabel=xlabel,
               ylabel=ylabel, title=title)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.25)

    contrasts = []
    for high, low in ((6,3),(9,6),(9,3)):
        delta = np.array([scores[high][k]-scores[low][k] for k in keys])
        paired = bootstrap([delta])
        recorded = summary[f"cap_{high}_vs_cap_{low}"]
        if (paired["gains"], paired["losses"]) != (recorded["rescued"], recorded["lost"]):
            raise ValueError("Budget transitions differ from the saved paired summary")
        contrasts.append(dict(paired,method_hits=arms[str(high)]["joint_hits"],
                              reference_hits=arms[str(low)]["joint_hits"]))
    forest(axes[2], contrasts, ["6 vs. 3", "9 vs. 6", "9 vs. 3"], teal, xlim=(-4,4))
    axes[2].set(title="Paired endpoint differences", xlabel="Joint PMR difference (pp)")
    return axes[0].get_position().y1


def render(root):
    report = root / "report"
    distribution = root / "distribution"
    summary = table(distribution / "summary.csv")
    provenance = json.loads((distribution / "provenance.json").read_text())
    if provenance["matched_training_pairs"] != 3000 or any(
        row["source"] == "Reconstructed synthetic" for row in summary
    ):
        raise ValueError("The overview requires the verified original training archives")
    fg, gray, teal, blue, orange = "#142839", "#50677b", "#077969", "#2d71a3", "#ad5b2b"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,
                         "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "text.color":fg,"pdf.fonttype":42})
    fig = plt.figure(figsize=(17, 14.2), facecolor="white")
    outer = fig.add_gridspec(4, 1, left=.105, right=.977, top=.872, bottom=.098,
                             hspace=.67, height_ratios=[1,1,1,1.08])
    upper = [fig.add_subplot(outer[i].subgridspec(1,3,wspace=.71)[0,j])
             for i in range(2) for j in range(3)]
    for ax, title in zip(upper, ("A  Feedback workflow", "B  Same-state proposal checks",
                                 "C  Training data source", "D  Real training data volume",
                                 "E  Cross-model endpoint", "F  Cross-model correction acceptance")):
        ax.set_title(title, loc="left", weight="bold", pad=9)

    forest(upper[0], table(report/"feedback/contrasts.csv"),
           ["Scheduled vs. diffusion", "Feedback vs. scheduled", "Structured vs. direct"], blue)
    upper[0].set_xlabel("Joint PMR difference (pp)")
    same = table(root/"same-state/contrasts.csv")
    forest(upper[1], same, ["Parse · format", "Parse · verification", "Accept · format", "Accept · verification"],
           orange, xlim=(-6,4.5))
    upper[1].set_xlabel("Paired rate difference (pp)")
    forest(upper[2], table(report/"data/contrasts.csv"), ["Real vs. synthetic (3,000 each)"], teal)
    upper[2].set_xlabel("Joint PMR difference (pp)")
    forest(upper[3], table(report/"scale/contrasts.csv"), ["1,000 vs. 3,000", "9,000 vs. 3,000"], blue)
    upper[3].set_xlabel("Joint PMR difference (pp)")
    forest(upper[4], table(report/"cross/contrasts.csv"), ["Qwen3.5-9B vs. Llama", "Qwen3.8-27B vs. Llama"], teal)
    upper[4].set_xlabel("Joint PMR difference (pp)")

    ax = upper[5]
    data = json.loads((report/"cross/summary.json").read_text())["methods"]
    names = ("Llama 3.1 8B","Qwen3.5-9B","Qwen3.8-27B")
    calls = [data[m]["llm_calls"] for m in names]
    accepted = [data[m]["accepted"] for m in names]
    rates = np.array(accepted) / calls * 100
    ax.barh(range(len(names)), rates, color=[blue, orange, teal], height=.48)
    for i, (rate, hits, n) in enumerate(zip(rates,accepted,calls)):
        ax.text(rate+.7,i,f"{rate:.1f}%  ({hits}/{n})",va="center",fontsize=8)
    ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0,58),
           xlabel="Accepted corrections (% of LLM calls)")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.25)

    budget_top = budget_panel(fig, outer[2], root / "call-budget-300", blue, teal)
    fig.text(.105, budget_top+.039, "G  LLM correction-call budget", fontsize=11, weight="bold")
    fig.text(.105, budget_top+.022, "300 paired targets · Diffusion is REcrysllmgen without LLM correction · Correction checks at steps 20–180",
             fontsize=8, color=gray)
    profiles = outer[3].subgridspec(1,5,wspace=.31)
    sources = dict(zip(("Archived real training","Original synthetic training","Held-out validation"),
                       (blue,orange,teal)))
    metrics = (
        ("fractional_rms","Fractional coordinate RMS"),
        ("cell_strain","Lattice strain"),
        ("spacegroup_hit","Space group (%)"),
        ("formation_energy_per_atom_error","Formation energy (eV/atom)"),
        ("band_gap_error","Band gap (eV)"),
    )
    lower_axes = []
    for i,(metric,title) in enumerate(metrics):
        ax = fig.add_subplot(profiles[0,i])
        lower_axes.append(ax)
        for name,color in sources.items():
            rows = sorted([r for r in summary if r["source"] == name and r["metric"] == metric],
                          key=lambda r:int(r["solver_step"]))
            x = [int(r["solver_step"]) for r in rows]
            y = [100*float(r["mean"]) if metric=="spacegroup_hit" else float(r["median"]) for r in rows]
            ax.plot(x,y,"o-",color=color,markersize=3,linewidth=1.4)
            if metric != "spacegroup_hit":
                ax.fill_between(x,[float(r["q10"]) for r in rows],[float(r["q90"]) for r in rows],
                                color=color,alpha=.09)
        ax.set(title=title, xticks=[40,80,120,160], xlabel="Solver step")
        ax.grid(axis="y",alpha=.2)
    fig.text(.105,.957,"IRLCrys  |  Part 2 results",fontsize=23,weight="bold")
    fig.text(.105,.922,"Ablations and cross-model corrections on 300 shared MP-20 targets",
             fontsize=12,color=gray)
    lower_title = lower_axes[0].get_position().y1
    fig.text(.105,lower_title+.044,"H  Training-state distributions by solver step",fontsize=11,weight="bold")
    fig.legend(handles=[Line2D([0],[0],color=c,marker="o",markersize=3,label=n) for n,c in sources.items()],
               loc="upper left",bbox_to_anchor=(.102,lower_title+.034),ncol=3,frameon=False,fontsize=8)
    held_out = f"{provenance['held_out_frames']} frames from {provenance['held_out_targets']} targets"
    fig.text(.105,.056,"Paired differences use 95% target-level bootstrap intervals. Labels show counts for the tested method and its reference. "
             "B uses 287 first-trigger states.",fontsize=8,color=gray)
    fig.text(.105,.038,f"H uses 300 matched real–synthetic training frame pairs and {held_out} in held-out validation. "
             "Shading marks the 10th–90th percentiles, and the space-group panel shows the match rate.",fontsize=8,color=gray)
    for ext in ("png","pdf"):
        fig.savefig(root/f"part2-overview.{ext}",dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    render(parser.parse_args().root)
