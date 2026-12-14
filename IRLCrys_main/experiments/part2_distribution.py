"""Compare saved real training frames, original synthetic controls and held-out diffusion frames."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from evaluate_study import candidate_key
from correction import Evidence, PROPERTIES, state_structure
from correction_data import align, cell_vector, periodic
from crystal import parse_cif, parse_text, read_rows, write_rows
from pipeline import load_predictor, save_json

IDENTITY = ("target_id", "sample_id", "solver_step")
REAL = "Archived real training"
SYNTH = "Original synthetic training"
VALIDATION = "Held-out validation"


def main(root, part0, training_provenance):
    root.mkdir(parents=True, exist_ok=True)
    policy = json.loads((part0 / "frozen-policy.json").read_text())
    args = SimpleNamespace(**policy["correction"])
    evidence = Evidence(args, load_predictor(args.predictor))
    project = Path(__file__).resolve().parents[1]
    archives = json.loads(training_provenance.read_text())
    source, synthetic_source = (Path(archives[k]) for k in ("real_path", "synthetic_path"))

    def read_archive(path, checksum):
        content = path.read_bytes()
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"Training archive checksum differs: {path}")
        return [json.loads(line) for line in content.splitlines()]

    real_pool = read_archive(source, archives["real_sha256"])
    synthetic_pool = read_archive(synthetic_source, archives["synthetic_sha256"])
    match_fields = (*IDENTITY, "noise_timestep", "conditions", "corrected")
    if len(real_pool) != 3000 or len(synthetic_pool) != 3000 or any(
        any(real[k] != control[k] for k in match_fields) for real, control in zip(real_pool, synthetic_pool)
    ):
        raise ValueError("Expected 3000 row-aligned training pairs with common targets")
    selected = Random(2345).sample(range(len(real_pool)), 300)
    pair_ids = [{key:real_pool[i][key] for key in IDENTITY} for i in selected]
    metrics = ["fractional_rms", "cell_strain", "spacegroup_hit", *[f"{k}_error" for k in PROPERTIES]]
    checks = []

    def record(name, row, current, target, conditions):
        signals, _ = evidence(current, conditions)
        values = [np.sqrt(np.mean(periodic(current.frac_coords-target.frac_coords)**2)),
                  np.linalg.norm(cell_vector(current.lattice)-cell_vector(target.lattice)),
                  1-signals["spacegroup"].error if "spacegroup" in signals else None,
                  *[signals[key].error if key in signals else None for key in PROPERTIES]]
        checks.append(dict(source=name, **{k:row[k] for k in IDENTITY}, **dict(zip(metrics, values))))

    for n,i in enumerate(selected,1):
        real, control = real_pool[i], synthetic_pool[i]
        target = parse_text(real["corrected"])
        for name, row in ((REAL, real), (SYNTH, control)):
            record(name, row, parse_text(row["current"]), target, row["conditions"])
        if n % 50 == 0:
            print(f"Scored {n}/300 original training frame pairs", flush=True)

    proposals = {candidate_key(r):json.loads(r["conditions_json"]) for r in read_rows(part0/"raw/proposals.csv")}
    refs = {r["material_id"]:r["cif"] for r in read_rows(project.parent / "mp_20/val.csv")
            if (r["material_id"], "0") in proposals}
    rejected = defaultdict(int)
    for line in (part0/"diffusion/trajectory.jsonl").open():
        frame = json.loads(line)
        if frame["solver_step"] not in args.check_steps:
            continue
        try:
            structure = state_structure(frame["atomic_numbers"],frame["frac_coords"],frame["lattice_matrix_angstrom"])
            target = align(structure, parse_cif(refs[frame["target_id"]]))
            record(VALIDATION, frame, structure, target, proposals[candidate_key(frame)])
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            rejected[str(exc)] += 1

    write_rows(root/"frames.csv", checks, checks[0].keys())
    result = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    plot_colors = ["#247087","#b45d22","#087858"]
    titles = ["Fractional coordinate RMS", "Lattice strain", "Space-group match rate",
              "Formation energy error (eV/atom)", "Band gap error (eV)"]
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for source_name,color in zip((REAL,SYNTH,VALIDATION),plot_colors):
            for step in args.check_steps:
                group = [row for row in checks if row["source"] == source_name and int(row["solver_step"]) == step and row[metric] is not None]
                values = [row[metric] for row in group]
                if not values:
                    continue
                target_counts = defaultdict(int)
                for row in group:
                    target_counts[row["target_id"]] += 1
                weights = [1/target_counts[row["target_id"]] for row in group]
                val = [row[metric] for row in checks if row["source"] == VALIDATION and
                       int(row["solver_step"]) == step and row[metric] is not None]
                result.append(dict(source=source_name, solver_step=step, metric=metric, frames=len(group),
                                   targets=len(target_counts), mean=np.mean(values), q10=np.quantile(values,.1), median=np.median(values),
                                   q90=np.quantile(values,.9), distance_to_validation=wasserstein_distance(values,val,u_weights=weights) if val else ""))
            series=[r for r in result if r["source"]==source_name and r["metric"]==metric]
            steps = [r["solver_step"] for r in series]
            if metric == "spacegroup_hit":
                ax.plot(steps,[100*r["mean"] for r in series],"o-",color=color,label=source_name)
            else:
                ax.plot(steps,[r["median"] for r in series],"o-",color=color,label=source_name)
                ax.fill_between(steps, [r["q10"] for r in series], [r["q90"] for r in series], color=color, alpha=.10)
        ax.set(title=title, xlabel="Solver step", ylabel="Match rate (%)" if metric == "spacegroup_hit" else "Median")
        ax.set_xticks(args.check_steps)
    axes.flat[0].legend(frameon=False, fontsize=8)
    axes.flat[-1].axis("off")
    write_rows(root/"summary.csv",result,result[0].keys())
    for suffix in ("png","pdf"):
        fig.savefig(root/f"distribution.{suffix}",dpi=175)
    write_rows(root/"selected-pairs.csv", pair_ids, IDENTITY)
    validation = [row for row in checks if row["source"] == VALIDATION]
    save_json(root/"provenance.json",dict(real_archive=str(source), synthetic_archive=str(synthetic_source),
              real_sha256=archives["real_sha256"], synthetic_sha256=archives["synthetic_sha256"],
              matched_training_pairs=len(real_pool), real_frames_sampled=300, sample_seed=2345,
              synthetic_status="Original archived training input, verified by checksum and paired IDs",
              held_out_frames=len(validation), held_out_targets=len({r["target_id"] for r in validation}),
              historical_training_config="checkpoint/llama-3.1-8b-stage2/synthetic-adapter/training_config.json",
              validation_exclusions=dict(rejected)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("part0",type=Path)
    parser.add_argument("--training-provenance", type=Path, required=True)
    args=parser.parse_args()
    main(args.output,args.part0,args.training_provenance)
