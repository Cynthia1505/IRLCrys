"""Analyze the remaining latency, call-budget, and resampling experiments."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_study import candidate_key
from correction import Evidence, PROPERTIES
from crystal import parse_cif, read_rows, write_rows
from part1_report import bootstrap
from pipeline import load_predictor, save_json

NAMES = {"cross-llama":"Llama 3.1 8B","cross-qwen35":"Qwen3.5-9B","cross-qwen38":"Qwen3.8-27B"}
LATENCY = {"Diffusion": "diffusion/results.csv", "Flow": "flow.csv", "Full": "full/results.csv"}


def checked(rows, size):
    index = {candidate_key(r):r for r in rows}
    if len(rows) != size or len(index) != size:
        raise ValueError(f"Expected {size} unique candidates")
    return index


def timing(path):
    data = json.loads(path.read_text())
    wall = data["wall_seconds"]
    if wall is None:
        raise ValueError(f"Continuous wall time unavailable in {path}")
    return wall, sum(c["input_tokens"]+c["output_tokens"] for b in data.get("batches",[]) for c in b["candidates"])


def scope(folder):
    foreign = folder/"foreign-pids.log"
    return "Shared load observed" if foreign.exists() and foreign.stat().st_size else "No co-tenant observed"


def describe_load(clean_samples,shared_samples,unknown_samples):
    if clean_samples and shared_samples:
        return "Mixed exclusive and shared load observed"
    if shared_samples:
        return "Shared load observed"
    if unknown_samples or not clean_samples:
        return "GPU load observations incomplete"
    return "No co-tenant observed"


def load_polls(samples):
    with samples.open(newline="") as stream:
        return [(datetime.fromisoformat(timestamp),count) for timestamp,count in csv.reader(stream)]


def count_load(polls,start,end):
    counts=[count for timestamp,count in polls if start<=timestamp<end]
    clean=counts.count("0")
    unknown=counts.count("unknown")
    return dict(clean_samples=clean,shared_samples=len(counts)-clean-unknown,unknown_samples=unknown)


def latency_load(folder):
    windows = folder/"round-windows.csv"
    samples = folder/"gpu-load.csv"
    if not windows.exists() or not samples.exists():
        return {}, scope(folder)
    polls = load_polls(samples)
    by_round = {}
    with windows.open(newline="") as stream:
        for index,started,finished in csv.reader(stream):
            start,end = datetime.fromisoformat(started),datetime.fromisoformat(finished)
            by_round[int(index)] = count_load(polls,start,end)

    totals = {key: sum(round_counts[key] for round_counts in by_round.values())
              for key in ("clean_samples","shared_samples","unknown_samples")}
    return {index: dict(load=describe_load(**counts), **counts)
            for index,counts in by_round.items()}, describe_load(**totals)


def resampling_load(root):
    observations=[]
    for group in (1,2,3):
        task=f"resample-{group}"
        folder=root/task
        suffix=f" {task} started on GPU "
        starts=[line.split(suffix,1) for line in (root/"logs"/f"{task}.log").read_text().splitlines()
                if suffix in line]
        started,gpu=starts[-1]
        finished=(folder/"complete").read_text().strip()
        samples=folder/"gpu-load.csv"
        counts=dict(clean_samples=None,shared_samples=None,unknown_samples=None)
        load=scope(folder)
        if samples.exists():
            counts=count_load(load_polls(samples),datetime.fromisoformat(started),datetime.fromisoformat(finished))
            load=describe_load(**counts)
        observations.append(dict(group=group,gpu=gpu,started=started,finished=finished,load=load,**counts))
    return observations


def export(path, rows):
    write_rows(path,rows,rows[0].keys())


def selection(crystal, conditions, evidence):
    if not crystal:
        return 1,0,float("inf")
    try:
        signals, notes = evidence(parse_cif(crystal),conditions)
    except (ValueError,TypeError,RuntimeError,np.linalg.LinAlgError):
        return 1,0,float("inf")
    hits = int(notes.get("composition_matches",False))
    excess = float(not hits)
    for name in ("spacegroup",*PROPERTIES):
        signal = signals.get(name)
        if signal is None:
            return 1,0,float("inf")
        hits += int(signal.error <= signal.tolerance)
        excess += max(0,signal.error-signal.tolerance)/signal.tolerance if signal.tolerance else signal.error
    return 0,-hits,excess


def choose(root, policy):
    settings = json.loads(policy.read_text())["correction"]
    evidence = Evidence(SimpleNamespace(**settings),load_predictor(settings["predictor"]))
    shared = root.parent/"shared-300"
    candidates = [checked(read_rows(shared/"diffusion/results.csv"),300)]
    candidates += [checked(read_rows(root/f"resample-{k}/refine/results.csv"),300) for k in (1,2,3)]
    base = checked(read_rows(shared/"raw/proposals.csv"),300)
    targets = [k[0] for k in base]
    if any(set(rows) != {(t,str(slot)) for t in targets} for slot,rows in enumerate(candidates)):
        raise ValueError("Resampling methods do not cover the same 300 targets")
    selected = [[] for _ in candidates]
    measurements = [0.]*len(candidates)
    detail = []
    for key in base:
        target = key[0]
        conditions = json.loads(base[key]["conditions_json"])
        ranks = []
        for slot, rows in enumerate(candidates):
            row = rows[target,str(slot)]
            started = perf_counter()
            score = selection(row["refined_cif"],conditions,evidence)
            seconds = perf_counter()-started
            measurements[slot] += seconds
            ranks.append((*score,slot))
            detail.append(dict(target_id=target,source_sample_id=slot,missing_proxy=score[0],
                               hits=-score[1],normalized_excess=score[2],selector_seconds=seconds))
            chosen = min(ranks)[-1]
            picked = candidates[chosen][target,str(chosen)]
            selected[slot].append(dict(picked,sample_id=key[1],chosen_sample_id=chosen))
    for k,rows in enumerate(selected,1):
        export(root/f"select-{k}.csv",rows)
    export(root/"selection-details.csv",detail)
    save_json(root/"selection-time.json",dict(seconds_by_sample=measurements,
              semantics="Observed CPU selector time; included in serial-equivalent end-to-end time"))


def budget(root):
    scores = read_rows(root/"budget-scores/candidates.csv")
    flags = {}
    for name in dict.fromkeys(r["method"] for r in scores):
        flags[name] = {k:r["Complex"]=="True" for k,r in
                       checked([r for r in scores if r["method"]==name],300).items()}
    shared = root.parent/"shared-300"
    raw_time, raw_tokens = timing(shared/"raw/timing.json")
    summary = []
    for name,folder in {
        "Budget 0":shared/"diffusion", "Budget 1":root/"budget-1/refine", "Budget 2":root/"budget-2/refine",
        "Budget 3":shared/"full", "Scheduled direct":shared/"scheduled-direct",
        "Feedback direct":shared/"feedback-direct",
    }.items():
        ref_time,_ = timing(folder/"timing.json")
        samples = checked(read_rows(folder/"results.csv"),300)
        hits = sum(flags[name].values())
        level = scope(folder.parent) if name in ("Budget 1","Budget 2") else (
            "Mixed load" if (folder/".mixed").exists() else "Exclusive"
        )
        summary.append(dict(method=name,attempts=300,hits=hits,pmr=hits/300,load=level,
                            calls=sum(int(r["llm_calls"]) for r in samples.values()),
                            tokens=raw_tokens+sum(int(r["correction_input_tokens"])+int(r["correction_output_tokens"]) for r in samples.values()),
                            end_to_end_seconds=raw_time+ref_time,gpu_slot_hours=(raw_time+ref_time)/3600,
                            seconds_per_hit=(raw_time+ref_time)/hits if hits else None,discarded=0))
    selection_times = json.loads((root/"selection-time.json").read_text())["seconds_by_sample"]
    load_by_run = resampling_load(root)
    export(root/"resampling-gpu-load.csv",load_by_run)
    g, t = raw_time, raw_tokens
    f,_ = timing(shared/"diffusion/timing.json")
    for k in range(1,5):
        if k > 1:
            extra=root/f"resample-{k-1}"
            gt, tokens=timing(extra/"raw/timing.json")
            ft,_=timing(extra/"refine/timing.json")
            g,t,f=g+gt,t+tokens,f+ft
        name=f"Resample {k}"
        hits=sum(flags[name].values())
        seconds=g+f+sum(selection_times[:k])
        components = "; ".join(f"R{r['group']}: {r['load']}" for r in load_by_run[:k-1])
        load = f"Shared-300 baseline as recorded; {components}" if components else "Shared-300 baseline as recorded"
        summary.append(dict(method=name,attempts=300,hits=hits,pmr=hits/300,load=load,
                            calls=0,tokens=t,end_to_end_seconds=seconds,gpu_slot_hours=(g+f)/3600,
                            seconds_per_hit=seconds/hits if hits else None,discarded=(k-1)*300))
    export(root/"budget-results.csv",summary)

    def paired(left,right):
        keys=sorted(flags[left])
        if flags[left].keys() != flags[right].keys():
            raise ValueError("Conjoined methods have different candidate keys")
        return bootstrap([np.array([int(flags[left][k])-int(flags[right][k]) for k in keys])])

    contrasts=[dict(method=f"Budget {k}",reference=f"Budget {k-1}",
                    **paired(f"Budget {k}",f"Budget {k-1}")) for k in range(1,4)]
    export(root/"budget-paired.csv",contrasts)
    matches=[]
    for left in summary[:6]:
        for right in summary[6:]:
            for metric in ("end_to_end_seconds","gpu_slot_hours"):
                relative=abs(left[metric]-right[metric])/left[metric]
                if relative <= .1:
                    matches.append(dict(method=left["method"],reference=right["method"],cost=metric,
                                        relative_cost_difference=relative,**paired(left["method"],right["method"])))
    save_json(root/"budget-matches.json",dict(max_relative_cost_difference=.1,matches=matches,
              cost_note="Times sum measured phases; parallel resources do not reduce serial-equivalent time. "
                        "CPU selector time is included in end-to-end seconds and outside GPU slot hours."))
    fig, axes=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
    axes[0].plot(range(4),[100*r["pmr"] for r in summary[:4]],"o-",label="Feedback budget")
    axes[0].set(xticks=range(4),xlabel="Maximum LLM calls")
    for ax,field,label in zip(axes[1:],("end_to_end_seconds","gpu_slot_hours"),("Serial-equivalent hours","GPU slot hours")):
        for items,color,name in ((summary[:4],"#2876a5","Feedback budget"),(summary[6:],"#137b78","Resampling")):
            ax.plot([r[field]/(3600 if field.endswith("seconds") else 1) for r in items],
                    [100*r["pmr"] for r in items],"o-",color=color,label=name)
        for r in summary[4:6]:
            ax.scatter(r[field]/(3600 if field.endswith("seconds") else 1),100*r["pmr"],label=r["method"],s=25)
        ax.set_xlabel(label)
        ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_ylabel("Joint PMR (%)")
        ax.grid(alpha=.2)
    for suffix in ("png","pdf"):
        fig.savefig(root/f"quality-cost.{suffix}",dpi=180)


def latency(root):
    folder=root/"latency"
    round_load,run_load=latency_load(folder)
    rounds={}
    for i in (1,2,3):
        path=folder/f"round-{i}"
        raw=checked(read_rows(path/"raw/proposals.csv"),50)
        manifest=json.loads((path/"raw/timing.json").read_text())
        if any(b["batch_size"] != 1 for b in manifest["batches"]):
            raise ValueError("Latency requires batch size one")
        by_key={(c["target_id"],str(c["sample_id"])):b["wall_seconds"]
                for b in manifest["batches"] for c in b["candidates"]}
        if by_key.keys() != raw.keys() or len(manifest["batches"]) != 50:
            raise ValueError("Wrong Raw timing sample")
        rounds[i]={}
        for name,output in LATENCY.items():
            data=checked(read_rows(path/output),50)
            if data.keys() != raw.keys():
                raise ValueError("Latency candidate IDs differ")
            rounds[i][name]={k:(by_key[k],float(data[k]["candidate_wall_seconds"])) for k in by_key}
    keys=sorted(rounds[1]["Diffusion"])
    sample=np.random.default_rng(4317).integers(0,50,(5000,50))
    rows,round_rows=[],[]
    base=np.array([[sum(r["Diffusion"][k]) for k in keys] for r in rounds.values()])
    for name in LATENCY:
        starts=np.array([[r[name][k][0] for k in keys] for r in rounds.values()])
        refines=np.array([[r[name][k][1] for k in keys] for r in rounds.values()])
        total=starts+refines
        delta=(total-base).mean(axis=0)
        lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975])
        for stage,values in (("Raw",starts),("Refinement",refines),("End-to-end",total)):
            rows.append(dict(method=name,phase=stage,targets=50,rounds=3,load=run_load,
                             mean_seconds=values.mean(),p50_seconds=np.median(values),p90_seconds=np.quantile(values,.9),
                             paired_lower95_seconds=lo if stage=="End-to-end" else None,
                             paired_upper95_seconds=hi if stage=="End-to-end" else None,
                             relative_to_diffusion=total.mean()/base.mean() if stage=="End-to-end" else None))
            for index,measurements in zip(rounds,values):
                if index in round_load:
                    round_rows.append(dict(round=index,method=name,phase=stage,targets=len(measurements),
                                           **round_load[index],mean_seconds=measurements.mean(),
                                           p50_seconds=np.median(measurements),p90_seconds=np.quantile(measurements,.9)))
    export(folder/"summary.csv",rows)
    if round_rows:
        export(folder/"round-summary.csv",round_rows)


def cross(root, historical=False):
    scores_path=(root.parent.parent/"llama31-8b-part2/report/cross/candidates.csv") if historical else root/"cross-scores/candidates.csv"
    scores=read_rows(scores_path)
    count=300 if historical else 50
    rows=[]
    for name,label in NAMES.items():
        if historical:
            folders=root.parent.parent/"llama31-8b-part2"
            result=root.parent.parent/"llama31-8b-part1/group_01/full" if name=="cross-llama" else folders/name.removeprefix("cross-")
        else:
            result=root/name/"refine"
        run=json.loads((result/"run.json").read_text())
        with (result/"interventions.jsonl").open() as stream:
            events=[row for line in stream if (row:=json.loads(line)).get("llm_seconds") is not None]
        call_times=[r["llm_seconds"] for r in events]
        hits=sum(r["Complex"]=="True" for r in scores if r["method"]==label)
        data=json.loads((result/"timing.json").read_text()) if not historical else {}
        elapsed=data.get("wall_seconds",run["elapsed_seconds"])
        peaks_path=result.parent/"owned-gpu-memory.csv"
        if not historical and peaks_path.is_file():
            with peaks_path.open() as stream:
                peak=max(int(r[1]) for r in csv.reader(stream))
        else:
            peak=""
        rows.append(dict(method=label,targets=count,joint_hits=hits,llm_calls=len(events),
                         input_tokens=sum(r.get("input_tokens",0) for r in events),
                         output_tokens=sum(r.get("output_tokens",0) for r in events),
                         median_llm_call_seconds=float(np.median(call_times)),p90_llm_call_seconds=float(np.quantile(call_times,.9)),
                         refine_wall_seconds=elapsed,refinement_seconds_per_hit=elapsed/hits if hits else None,
                         sampled_peak_owned_gpu_mib=peak,
                         load="Historical load not controlled" if historical else scope(result.parent)))
    export(root/("cross-historical.csv" if historical else "cross-timed.csv"),rows)
    if not historical:
        fig,ax=plt.subplots(figsize=(7.2,4.5),layout="constrained")
        for row,color in zip(rows,("#2876a5","#b0612f","#137b78")):
            x=row["refine_wall_seconds"]/row["targets"]
            y=100*row["joint_hits"]/row["targets"]
            ax.scatter(x,y,color=color,s=48,label=row["method"])
        ax.set(title="Correction models on shared Raw proposals",
               xlabel="Mean refinement wall time per target (seconds)",ylabel="Joint PMR (%)")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        for suffix in ("png","pdf"):
            fig.savefig(root/f"cross-pmr-latency.{suffix}",dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("choose","budget","latency","cross","cross-historical"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--policy",type=Path)
    args=parser.parse_args()
    if args.task=="choose": choose(args.root,args.policy)
    elif args.task=="budget": budget(args.root)
    elif args.task=="latency": latency(args.root)
    else: cross(args.root,args.task=="cross-historical")
