"""Draw the archived MP-20 overlap table as a pure-vector heatmap."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib import pyplot as plt
import numpy as np

SPLITS = ("Train", "Validation", "Test")
METRICS = (
    ("formula_seen", "Reduced formula"),
    ("formula_spacegroup_seen", "Reduced formula and space group"),
    ("geometry_match", "Geometric structure match"),
    ("exact_duplicate", "Exact duplicate"),
)


def render(source, output):
    with source.open(newline="") as stream:
        rates = {
            (row["source"], row["reference"], row["metric"]): float(row["fraction"])
            for row in csv.DictReader(stream)
        }
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    edges = np.arange(4) - 0.5
    colors = plt.colormaps["Blues"].with_extremes(bad="#f0f1f3")
    for ax, (metric, title) in zip(axes.flat, METRICS):
        matrix = 100 * np.array([
            [rates.get((left, right, metric), np.nan) for right in SPLITS]
            for left in SPLITS
        ])
        heatmap = ax.pcolormesh(edges, edges, matrix, shading="flat", vmin=0, vmax=25, cmap=colors)
        for (i, j), value in np.ndenumerate(matrix):
            label = "—" if np.isnan(value) else f"{value:.2f}%"
            ax.text(j, i, label, ha="center", va="center", color="white" if value > 15 else "#142333")
        ax.set(ylim=(2.5, -0.5), aspect="equal", xticks=range(3), xticklabels=SPLITS,
               yticks=range(3), yticklabels=SPLITS, title=title,
               xlabel="Reference split", ylabel="Source split")
    colorbar = fig.colorbar(heatmap, ax=axes, shrink=0.8, label="Overlap (%)")
    colorbar.solids.set_rasterized(False)
    fig.suptitle("MP-20 overlap across splits")
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    source = root / "runs/llama31-8b-part4/composition-overlap/overlap-rates.csv"
    render(source, Path(sys.argv[1]))
