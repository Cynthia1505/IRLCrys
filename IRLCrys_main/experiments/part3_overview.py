"""Build the Part 3 overview from the completed efficiency reports."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

METHODS = ("REcrysllmgen", "REflowllm", "IRLCrys", "Scheduled direct", "Feedback direct")
SHORT = ("Diffusion", "Flow", "Full", "Scheduled", "Feedback")
COLORS = ("#597d9c", "#825e98", "#087d73", "#679a9b", "#b26746")
LABELS = (
    ("Stage 1 Llama 3.1 8B", "Stage 1 LoRA"),
    ("Diffusion training", "Diffusion training"),
    ("Flow GPU queue", "Flow GPU queue"),
    ("Flow proposal generation", "Flow proposal generation"),
    ("Flow pair construction", "Flow pair construction"),
    ("Flow training", "Flow training"),
    ("Correction trajectory collection", "Correction trajectories"),
    ("Correction pair construction", "Correction pairs"),
    ("Synthetic 3000 correction LoRA", "Synthetic correction LoRA"),
    ("Real 3000 correction LoRA", "Trajectory correction LoRA"),
)
PHASES = (
    ("geometry_seconds", "Geometry", "#597d9c"),
    ("llm_seconds", "LLM correction", "#0b8278"),
    ("detection_seconds", "Detection", "#ba7a4e"),
    ("validation_seconds", "Verification", "#916fa5"),
)
IO_FIELDS = ("preparation_seconds", "required_io_seconds", "output_serialization_seconds", "run_overhead")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def setup(ax, title, subtitle, axis="x"):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=29, color="#152b3c")
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color="#50667a")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e5ebef", lw=.75)
    ax.tick_params(length=3, color="#a6b6c2")
    if axis == "x":
        ax.xaxis.set_major_locator(MaxNLocator(5))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))


def hbars(ax, labels, values, colors, annotations, xmax):
    bars = ax.barh(range(len(labels)), values, color=colors, height=.58)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0, xmax))
    ax.invert_yaxis()
    ax.bar_label(bars, labels=annotations, padding=4, fontsize=8.5)


def latency_panel(ax, rows):
    setup(ax, "A  Single-candidate latency", "50 targets × 3 rounds · shared GPU load observed")
    rows = {row["method"]: row for row in rows if row["phase"] == "End-to-end"}
    series = [rows[name] for name in ("Diffusion", "Flow", "Full")]
    y = np.arange(len(series))
    for i, row in enumerate(series):
        p50, p90 = (float(row[key]) for key in ("p50_seconds", "p90_seconds"))
        ax.hlines(i, p50, p90, color=COLORS[i], lw=2.6, alpha=.55)
        ax.scatter(p50, i, color=COLORS[i], s=41, zorder=3)
        ax.scatter(p90, i, marker="|", color=COLORS[i], s=135, zorder=3)
        ax.text(p90+5, i, f"{p50:.1f} / {p90:.1f}", fontsize=9, va="center")
    ax.set(yticks=y, yticklabels=("Diffusion", "Flow", "Full"), xlabel="End-to-end seconds (P50 / P90)",
           xlim=(0, 192), ylim=(2.6, -.6))


def throughput_panel(ax, cost):
    setup(ax, "B  Batch throughput", "300 shared targets · valid outputs per minute")
    values = [float(cost[name]["valid_per_minute"]) for name in METHODS]
    hbars(ax, SHORT, values, COLORS, [f"{value:.2f}" for value in values], 30)
    ax.set_xlabel("Valid outputs per minute")


def phases_panel(ax, rows):
    setup(ax, "C  Refinement time breakdown", "Total measured stage time across 300 attempts")
    times = {(row["method"], row["phase"]): float(row["total_seconds"])/3600 for row in rows}
    base = np.zeros(len(METHODS))
    for key, label, color in (*PHASES, ("io", "I/O and overhead", "#a5b1bb")):
        values = [sum(times[name, field] for field in IO_FIELDS) if key == "io" else times[name,key]
                  for name in METHODS]
        ax.barh(range(len(values)), values, left=base, color=color, height=.58, label=label)
        base += values
    ax.set(yticks=range(len(METHODS)), yticklabels=SHORT, xlabel="Refinement hours", xlim=(0, 5.25))
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.23), ncols=3, frameon=False, fontsize=8,
              handlelength=1.3, columnspacing=.9)


def hit_cost_panel(ax, cost):
    setup(ax, "D  Time per confirmed hit", "Four-condition joint hits out of 300 targets")
    values = [float(cost[name]["seconds_per_confirmed_hit"]) for name in METHODS]
    labels = [f"{value:.1f} s  ·  {cost[name]['confirmed_joint_hits']} hits"
              for name,value in zip(METHODS,values)]
    hbars(ax, SHORT, values, COLORS, labels, 350)
    ax.set_xlabel("End-to-end seconds per joint hit")


def load_panel(ax, shared):
    setup(ax, "E  Throughput by GPU load", "Valid Raw candidates in observed load windows")
    x_max = 140
    for i,(folder,caption) in enumerate((("full","Full"),("scheduled-direct","Scheduled"),("feedback-direct","Feedback"))):
        samples = {row["gpu_load"]:row for row in read(shared/folder/"gpu-load-summary.csv")}
        for offset,name,color in ((-.18,"Exclusive","#5689ae"),(.18,"Shared","#b26746")):
            row = samples[name]
            n = int(row["valid_raw"])
            if n:
                x = float(row["candidates_per_hour"])
                ax.barh(i+offset,x,color=color,height=.28,label=name if i==0 else None)
                mean = float(row["mean_seconds"])
                ax.text(x+2,i+offset,f"{mean:.1f} s  (n={n})",va="center",fontsize=8)
            else:
                ax.text(2,i+offset,"0 observed",va="center",fontsize=8,color="#62798d")
    ax.set(yticks=range(3),yticklabels=("Full","Scheduled","Feedback"),xlim=(0,x_max),ylim=(2.52,-.52),
           xlabel="Valid candidates per hour")
    ax.legend(loc="upper left",bbox_to_anchor=(-.02,-.23),ncols=2,frameon=False,fontsize=8)


def cross_panel(ax, rows):
    setup(ax, "F  Cross-model correction time", "Same 50 starting candidates · shared GPU load observed")
    for i,row in enumerate(rows):
        p50,p90 = (float(row[key]) for key in ("median_llm_call_seconds","p90_llm_call_seconds"))
        ax.hlines(i,p50,p90,color=COLORS[i],lw=2.6,alpha=.55)
        ax.scatter(p50,i,color=COLORS[i],s=40,zorder=3)
        ax.scatter(p90,i,color=COLORS[i],marker="|",s=130,zorder=3)
        hits = int(row["joint_hits"])
        ax.text(p90+5,i,f"{p50:.1f} / {p90:.1f}\n{hits}/50 hits",va="center",fontsize=8.5)
    ax.set(yticks=range(len(rows)), yticklabels=[row["method"] for row in rows],
           xlim=(0,258),ylim=(2.55,-.55),xlabel="Seconds per correction call (P50 / P90)")


def offline_panel(ax, rows):
    setup(ax, "G  Offline preparation and training", "Archived wall-clock durations by stage")
    data = {row["stage"]:row for row in rows}
    values = [float(data[name]["elapsed_seconds"])/3600 for name,_ in LABELS]
    colors = ["#b26746" if name=="Flow GPU queue" else "#087d73" for name,_ in LABELS]
    hbars(ax,[label for _,label in LABELS],values,colors,[f"{value:.2f}" for value in values],26.5)
    ax.tick_params(axis="y",labelsize=8.5)
    ax.set_xlabel("Elapsed hours")


def budget_panel(ax, data):
    setup(ax, "H  Correction call budget", "300 paired targets · actual mean calls shown below cap",axis="y")
    rows = [data[f"Budget {k}"] for k in range(4)]
    rates = [100 * float(row["pmr"]) for row in rows]
    ax.plot(range(4),rates,"o-",lw=1.8,color="#087d73")
    for i,row in enumerate(rows):
        ax.annotate(f"{rates[i]:.2f}%\n{row['hits']}/300",(i,rates[i]),xytext=(0,9),
                    textcoords="offset points",ha="center",fontsize=8.5)
    ax.set(xticks=range(4),xticklabels=[f"{k}\n{int(r['calls'])/int(r['attempts']):.2f}"
                                       for k,r in enumerate(rows)],xlim=(-.45,3.45),ylim=(21.5,25.35),
           ylabel="Joint PMR (%)",xlabel="Maximum calls per candidate")


def tradeoff_panel(ax, data, matches):
    setup(ax, "I  Quality–cost trade-off", "300 paired targets · observed GPU slot time",axis="y")
    for names,label,color,marker in (
        ([f"Budget {k}" for k in range(4)],"Feedback budget","#087d73","o"),
        ([f"Resample {k}" for k in range(1,5)],"No-feedback resampling","#825e98","s"),
    ):
        xx = [float(data[name]["gpu_slot_hours"]) for name in names]
        yy = [100 * float(data[name]["pmr"]) for name in names]
        ax.plot(xx,yy,marker=marker,lw=1.6,ms=4.5,color=color,label=label)
        for i,(x,y) in enumerate(zip(xx,yy)):
            if label=="Feedback budget" and i==0:
                continue
            text = "0 / R1" if i==0 else (f"R{i+1}" if marker=="s" else str(i))
            shift = (5,6) if marker=="s" or i>1 else (-10,-10)
            ax.annotate(text,(x,y),xytext=shift,textcoords="offset points",fontsize=8,color=color)
    for name,marker in (("Scheduled direct","^"),("Feedback direct","D")):
        row = data[name]
        ax.scatter(float(row["gpu_slot_hours"]),100*float(row["pmr"]),marker=marker,color="#b26746",s=30,
                   label=name)
    matched = {(m["method"],m["reference"]) for m in matches["matches"]}
    if matched == {("Budget 0","Resample 1")}:
        ax.text(.98,.97,"Only 0 / R1 within ±10% cost",ha="right",va="top",
                transform=ax.transAxes,fontsize=8,color="#50667a")
    ax.set(xlabel="GPU slot hours",ylabel="Joint PMR (%)",xlim=(0,5.6),ylim=(21.2,33.7))
    ax.legend(loc="upper left",bbox_to_anchor=(-.04,-.23),ncols=2,frameon=False,fontsize=8,
              handlelength=1.4,columnspacing=.85)


def main(root):
    remaining = root/"remaining"
    shared = root/"shared-300"
    cost = {row["method"]:row for row in read(shared/"report/costs.csv")}
    budget = {row["method"]:row for row in read(remaining/"budget-results.csv")}
    phases = read(shared/"report/phases.csv")
    load = read(remaining/"resampling-gpu-load.csv")
    matches = json.loads((remaining/"budget-matches.json").read_text())

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"pdf.fonttype":42,
                         "axes.labelcolor":"#253d50","xtick.color":"#253d50","ytick.color":"#253d50",
                         "axes.edgecolor":"#a6b6c2"})
    fig, axes = plt.subplots(3,3,figsize=(16.5,12.6))
    fig.subplots_adjust(left=.143,right=.963,bottom=.119,top=.87,wspace=.49,hspace=.88)
    latency_panel(axes[0,0],read(remaining/"latency/summary.csv"))
    throughput_panel(axes[0,1],cost)
    phases_panel(axes[0,2],phases)
    hit_cost_panel(axes[1,0],cost)
    load_panel(axes[1,1],shared)
    cross_panel(axes[1,2],read(remaining/"cross-timed.csv"))
    offline_panel(axes[2,0],read(root/"offline-training-cost.csv"))
    budget_panel(axes[2,1],budget)
    tradeoff_panel(axes[2,2],budget,matches)

    fig.text(.143,.965,"IRLCrys  |  Part 3 efficiency and cost",fontsize=25,fontweight="bold",color="#152b3c")
    fig.text(.143,.927,
             "MP-20 evaluation  ·  Llama 3.1 8B unless indicated  ·  timing reflects the GPU load recorded for each run",
             fontsize=11,color="#50667a")
    load_notes = "  ·  ".join(f"Extra draw {row['group']} (GPU {row['gpu']}): {row['load'].lower()}" for row in load)
    fig.text(.143,.048,load_notes,fontsize=9,color="#50667a")
    fig.text(.143,.028,"Panel E reports observed windows and excludes transition samples. "
             "Panel I uses GPU slot time and the prespecified ±10% cost window.",
             fontsize=9,color="#50667a")
    for suffix in ("pdf","png"):
        fig.savefig(root/f"part3-overview.{suffix}",dpi=200,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
