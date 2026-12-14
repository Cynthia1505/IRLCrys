"""Audit phase timings and compute per-attempt and per-hit costs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crystal import read_rows, write_rows
from evaluate_study import candidate_key

PHASES = ("preparation_seconds", "geometry_seconds", "detection_seconds", "llm_seconds",
          "validation_seconds", "output_serialization_seconds", "required_io_seconds")


def read_json(path):
    return json.loads(Path(path).read_text())


def audit_components(total, parts, key):
    if not np.isfinite([total, *parts]).all() or min([total, *parts]) < -1e-6:
        raise ValueError(f"Invalid timing components for {key}")
    if not np.isclose(total, sum(parts), atol=1e-5):
        raise ValueError(f"Timing components do not add up for {key}")


def plot_costs(output, costs, phases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [row["method"] + (" (mixed load)" if row["measurement_scope"] == "mixed GPU load" else "")
             for row in costs]
    positions = np.arange(len(names))
    fig, panels = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    raw = np.array([row["raw_wall_seconds"] for row in costs])
    refine = np.array([row["refinement_wall_seconds"] for row in costs])
    ax = panels[0]
    ax.barh(positions, raw/60, color="#718095", label="Shared Raw")
    ax.barh(positions, refine/60, left=raw/60, color="#137b78", label="Refinement")
    ax.set(title="End-to-end throughput timing", xlabel="Elapsed minutes")
    ax.legend(frameon=False)

    ax = panels[1]
    left = np.zeros(len(names))
    categories = (
        ("Geometry", ("geometry_seconds",), "#137b78"),
        ("Detection", ("detection_seconds",), "#a57032"),
        ("LLM call", ("llm_seconds",), "#2876a5"),
        ("Validation", ("validation_seconds",), "#79549b"),
        ("Preparation, I/O and overhead", ("preparation_seconds", "output_serialization_seconds",
                                           "required_io_seconds", "run_overhead"), "#9aa7b5"),
    )
    lookup = {(row["method"],row["phase"]):row["total_seconds"] for row in phases}
    for label, keys, color in categories:
        vals = np.array([sum(lookup[row["method"],key] for key in keys)/60 for row in costs])
        ax.barh(positions, vals, left=left, color=color, label=label)
        left += vals
    ax.set(title="Refinement time breakdown", xlabel="Elapsed minutes")
    ax.legend(frameon=False, fontsize=8)

    ax = panels[2]
    rates = [row["seconds_per_confirmed_hit"] for row in costs]
    shown = [(i,value) for i,value in enumerate(rates) if value is not None]
    if shown:
        ax.barh([i for i,_ in shown], [value for _,value in shown], color="#137b78")
    for i, value in enumerate(rates):
        if value is None:
            ax.text(0,i,"N/A",va="center")
    ax.set(title="Cost per joint match", xlabel="Seconds per confirmed match")
    for ax in panels:
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    for ext in ("png","pdf"):
        fig.savefig(output/f"timing-overview.{ext}",dpi=175)
    plt.close(fig)


def run(args):
    raw = read_rows(args.proposals)
    raw_keys = [candidate_key(row) for row in raw]
    keys = set(raw_keys)
    if len(keys) != len(raw) or not keys:
        raise ValueError("Expected unique, nonempty shared proposals")
    raw_wall, raw_tokens, load_seconds, raw_by_key, gpu_raw = None, None, None, {}, None
    if args.raw_timing:
        metadata = read_json(args.raw_timing)
        raw_wall, load_seconds = metadata["wall_seconds"], metadata["model_load_seconds"]
        raw_tokens = 0
        gpu_raw = metadata["device"].startswith("cuda")
        seen = set()
        for batch in metadata["batches"]:
            parts = [batch[col] for col in ("preparation_seconds", "decode_seconds", "postprocess_seconds", "io_seconds")]
            audit_components(batch["wall_seconds"], parts, batch["batch_start_index"])
            if batch["batch_size"] != len(batch["candidates"]):
                raise ValueError("Incorrect timing batch size")
            for row in batch["candidates"]:
                identity = (row["target_id"], str(row["sample_id"]))
                if identity in seen:
                    raise ValueError(f"Duplicate Raw timing for {identity}")
                seen.add(identity)
                raw_tokens += row["input_tokens"] + row["output_tokens"]
                if batch["batch_size"] == 1:
                    raw_by_key[identity] = batch["wall_seconds"]
        if seen != keys or metadata["attempts"] != len(keys):
            raise ValueError("Raw timing does not match the shared candidates")
        if raw_wall is not None and raw_wall + 1e-5 < sum(row["wall_seconds"] for row in metadata["batches"]):
            raise ValueError("Raw wall clock is shorter than the timed batches")

    scores = {}
    if args.scores:
        for row in read_rows(args.scores):
            state = scores.setdefault(row["method"], {})
            key = candidate_key(row)
            if key in state:
                raise ValueError(f"Duplicate score for {row['method']} and {key}")
            state[key] = row["Complex"] == "True"

    summary, phases, detail = [], [], []
    rng = np.random.default_rng(4317)
    timed = {}
    for name, results_path, timing_path in args.method:
        rows = read_rows(results_path)
        if len(rows) != len(keys) or {candidate_key(row) for row in rows} != keys:
            raise ValueError(f"Candidate mismatch for {name}")
        manifest = read_json(timing_path)
        elapsed = float(manifest["wall_seconds"])
        if manifest["attempts"] != len(keys):
            raise ValueError(f"Attempt count mismatch for {name}")
        vals = [float(row["candidate_wall_seconds"]) for row in rows]
        for row, total in zip(rows, vals):
            parts = [float(row[col]) for col in PHASES]
            key = candidate_key(row)
            audit_components(total, parts, key)
            detail.append(dict(method=name, target_id=key[0], sample_id=key[1], refine_seconds=total,
                               raw_seconds=raw_by_key.get(key),
                               total_seconds=raw_by_key[key]+total if key in raw_by_key else None,
                               success=scores[name][key] if name in scores else None))
        if sum(vals) > elapsed + 1e-5:
            raise ValueError(f"Candidate wall-times exceed branch wall-time for {name}")
        valid = sum(bool(row["refined_cif"]) for row in rows)
        if name in scores and set(scores[name]) != keys:
            raise ValueError(f"Score keys differ for {name}")
        hits = sum(scores[name].values()) if name in scores else None
        correction_tokens = sum(int(row.get(key,0)) for row in rows
                                for key in ("correction_input_tokens","correction_output_tokens"))
        duration = elapsed + raw_wall if raw_wall is not None else None
        gpu_h = ((elapsed if manifest["device"].startswith("cuda") else 0.) + (raw_wall if gpu_raw else 0.))/3600 if duration is not None else None
        success_latencies = [raw_by_key[candidate_key(row)]+sec for row,sec in zip(rows,vals)
                             if raw_by_key.keys() == keys and name in scores and scores[name][candidate_key(row)]]
        timing_scope = "mixed GPU load" if Path(results_path).parent.joinpath(".mixed").is_file() else "as recorded"
        summary.append(dict(method=name, measurement_scope=timing_scope, attempts=len(rows), valid=valid, confirmed_joint_hits=hits,
                            raw_wall_seconds=raw_wall, refinement_wall_seconds=elapsed,
                            end_to_end_wall_seconds=duration, raw_model_load_seconds=load_seconds,
                            refinement_model_load_seconds=manifest["model_load_seconds"],
                            candidate_refine_p50=float(np.median(vals)), candidate_refine_p90=float(np.quantile(vals,.9)),
                            attempts_per_second=len(rows)/duration if duration else None,
                            valid_per_minute=60*valid/duration if duration else None,
                            correction_tokens=correction_tokens,
                            correction_decode_seconds=sum(float(row.get("llm_decode_seconds",0.)) for row in rows),
                            raw_tokens=raw_tokens, gpu_slot_hours=gpu_h,
                            peak_allocated_bytes=manifest.get("peak_allocated_bytes"),
                            peak_reserved_bytes=manifest.get("peak_reserved_bytes"),
                            seconds_per_confirmed_hit=duration/hits if duration and hits else None,
                            gpu_slot_hours_per_confirmed_hit=gpu_h/hits if gpu_h is not None and hits else None,
                            tokens_per_confirmed_hit=(raw_tokens+correction_tokens)/hits if raw_tokens is not None and hits else None,
                            successful_end_to_end_p50=float(np.median(success_latencies)) if success_latencies else None,
                            successful_end_to_end_p90=float(np.quantile(success_latencies,.9)) if success_latencies else None))
        for phase in PHASES:
            values = [float(row[phase]) for row in rows]
            phases.append(dict(method=name, phase=phase, total_seconds=sum(values), mean_seconds=np.mean(values),
                               p50_seconds=np.median(values), p90_seconds=np.quantile(values,.9)))
        phases.append(dict(method=name, phase="run_overhead", total_seconds=elapsed-sum(vals),
                           mean_seconds=None,p50_seconds=None,p90_seconds=None))
        timed[name] = {candidate_key(row):total for row,total in zip(rows,vals)}
    args.output.mkdir(parents=True,exist_ok=True)
    for filename,data in (("costs.csv",summary),("phases.csv",phases),("per-candidate.csv",detail)):
        write_rows(args.output/filename,data,data[0].keys())
    if keys == raw_by_key.keys() and len(timed) > 1:
        selected = rng.integers(0,len(raw_keys),size=(5000,len(raw_keys)))
        reference = next(iter(timed))
        base = np.array([raw_by_key[k]+timed[reference][k] for k in raw_keys])
        contrasts = []
        for name, values in timed.items():
            lat = np.array([raw_by_key[k]+values[k] for k in raw_keys])
            delta = lat-base
            lower, upper = np.quantile(delta[selected].mean(axis=1), [.025,.975])
            contrasts.append(dict(method=name,reference=reference,mean_seconds=lat.mean(),p50_seconds=np.median(lat),
                                  p90_seconds=np.quantile(lat,.9),mean_difference_seconds=delta.mean(),
                                  lower95_seconds=lower,upper95_seconds=upper,time_ratio=lat.mean()/base.mean()))
        write_rows(args.output/"latency-contrasts.csv",contrasts,contrasts[0].keys())
    if args.plot:
        if raw_wall is None:
            raise ValueError("The end-to-end plot requires a continuous profiled Raw run")
        plot_costs(args.output,summary,phases)
    print(f"Verified {len(keys)} paired targets across {len(summary)} timed refinement methods")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--raw-timing", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--method", action="append", nargs=3, metavar=("NAME","RESULTS","TIMING"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
