"""Visualize the completed, fixed 50-candidate DFT validation cohort."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

GREEN = "#137e74"
ORANGE = "#bf653f"
GRAY = "#a5b0ba"
NAVY = "#20384c"
BLUE = "#537fa3"


def panel(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, color=NAVY, pad=15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5ebf0", linewidth=.8)


def status_bars(ax, rows, specs, total):
    for i, (label, key) in enumerate(specs):
        counts = Counter(row[key] for row in rows)
        left = 0
        for state, color in (("True", GREEN), ("False", ORANGE), ("", GRAY)):
            n = counts[state]
            if n:
                ax.barh(i, n, left=left, height=.51, color=color)
                if n >= 3:
                    ax.text(left+n/2, i, str(n), ha="center", va="center",
                            color="white" if state else "#182b3c", fontsize=10, fontweight="bold")
                else:
                    ax.annotate(str(n), (left+n/2, i-.26), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom",
                                color=NAVY, fontsize=8)
            left += n
        ax.text(total+1, i, f"{counts['True']/total:.0%}", color=GREEN, va="center", fontweight="bold")
    ax.set(yticks=range(len(specs)), yticklabels=[spec[0] for spec in specs],
           xticks=range(0, total+1, 10), xlim=(0, total+6), xlabel="Candidates")
    ax.invert_yaxis()


def joint_breakdown(rows):
    return [
        ("Joint hit · resolution check passed",
         sum(r["joint_hit"]=="True" and r["resolution_check_passed"]=="True" for r in rows), GREEN),
        ("Joint hit · resolution-sensitive",
         sum(r["joint_hit"]=="True" and r["resolution_check_passed"]=="False" for r in rows), BLUE),
        ("Joint miss", sum(r["joint_hit"]=="False" for r in rows), ORANGE),
        ("Unresolved · elemental reference missing",
         sum(not r["joint_hit"] and r["relaxation_converged"]=="True" and not r["formation_energy_hit"]
             for r in rows), "#758596"),
        ("Unresolved · relaxation failed",
         sum(not r["joint_hit"] and r["relaxation_converged"]=="False" for r in rows), GRAY),
    ]


def main(root):
    with (root/"dft50-results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((root/"dft50-summary.json").read_text())
    protocol = json.loads((root/"protocol.json").read_text())
    total = summary["total"]
    endpoints = (
        ("Relaxation converged", "relaxation_converged", "relaxation_converged"),
        ("Input geometry preserved", "geometry_preserved", "geometry_preserved"),
        ("Four-condition joint hit", "joint_hit", "joint_hit"),
    )
    assert len({row["target_id"] for row in rows}) == len(rows) == total == 50
    assert all(sum(r[key]=="True" for r in rows)==summary[metric] for _,key,metric in endpoints)
    breakdown = joint_breakdown(rows)
    assert sum(n for _,n,_ in breakdown) == total

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})
    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(.86, 1.12, .22), width_ratios=(1, 1.18))
    top = fig.add_subplot(grid[0, :])
    panel(top, "A  DFT relaxation and condition retention")
    status_bars(top, rows, [(name,key) for name,key,_ in endpoints], total)

    properties = fig.add_subplot(grid[1, 0])
    panel(properties, "B  Individual conditions after relaxation")
    status_bars(properties, rows, (
        ("Composition", "composition_hit"),
        ("Space group", "spacegroup_hit"),
        ("Formation energy", "formation_energy_hit"),
        ("PBE band gap", "band_gap_hit"),
    ), total)

    joint = fig.add_subplot(grid[1, 1])
    panel(joint, "C  Joint outcome and numerical resolution")
    y = range(len(breakdown))
    bars = joint.barh(y, [n for _,n,_ in breakdown], color=[color for _,_,color in breakdown], height=.53)
    joint.bar_label(bars, labels=[f"{n}/{total} ({n/total:.0%})" for _,n,_ in breakdown], padding=4)
    joint.set(yticks=y, yticklabels=[label for label,_,_ in breakdown],
              xticks=range(0, 31, 5), xlim=(0,34), xlabel="Candidates")
    joint.invert_yaxis()

    footer = fig.add_subplot(grid[2, :])
    footer.axis("off")
    footer.legend(handles=[Patch(color=GREEN, label="Criterion met"),
                           Patch(color=ORANGE, label="Criterion failed"),
                           Patch(color=GRAY, label="Unresolved")],
                  loc="upper left", ncol=3, frameon=False, borderaxespad=0)
    energy = protocol["resolution_energy_tolerance_ev_atom"]
    gap = protocol["resolution_gap_tolerance_ev"]
    footer.text(0,.12,f"All percentages use n={total}. Numerical resolution check: ΔE ≤ {energy:.2f} eV/atom "
                f"and Δgap ≤ {gap:.2f} eV.", transform=footer.transAxes, color="#53687b",fontsize=9)
    fig.suptitle("IRLCrys  |  Independent DFT validation of 50 selected candidates",
                 fontweight="bold", fontsize=19, color=NAVY)
    for suffix in ("pdf","png"):
        fig.savefig(root / f"dft50-overview.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
