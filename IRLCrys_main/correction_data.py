"""Construct matched real-trajectory and synthetic correction training data."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pymatgen.core import Lattice, Structure
from scipy.optimize import linear_sum_assignment

from correction import Evidence, correction_text, describe, evaluate, state_structure
from crystal import DEFAULT_FIELDS, parse_cif, parse_text, read_rows
from pipeline import add_evidence_arguments, load_predictor, refinement_seed, save_json


def periodic(delta):
    return (delta + 0.5) % 1.0 - 0.5


def align(current, target):
    source_elements = [s.Z for s in current.species]
    target_elements = [s.Z for s in target.species]
    allowed = np.equal.outer(source_elements, target_elements)
    if Counter(source_elements) != Counter(target_elements):
        raise ValueError("different_atom_counts")
    best_cost, best = np.inf, None
    for anchor in np.flatnonzero(allowed[0]):
        shifted = target.frac_coords + current.frac_coords[0] - target.frac_coords[anchor]
        delta = periodic(current.frac_coords[:, None, :] - shifted[None, :, :])
        cost = np.where(allowed, np.sum(delta**2, axis=-1), np.inf)
        sites, columns = linear_sum_assignment(cost)
        total = cost[sites, columns].sum()
        if total < best_cost:
            best_cost, best = total, shifted[columns] % 1
    return Structure(target.lattice, current.species, best)


def cell_vector(lattice):
    lower = np.linalg.cholesky(lattice.metric_tensor)
    return np.r_[np.log(np.diag(lower)), lower[(1, 2, 2), (0, 0, 1)] / 5]


def synthetic(current, target, rng):
    displacement = periodic(current.frac_coords - target.frac_coords)
    randomized = displacement[rng.permutation(len(displacement))] * rng.choice(
        [-1, 1], size=displacement.shape,
    )
    cell = cell_vector(target.lattice)
    scale = np.linalg.norm(cell_vector(current.lattice) - cell)
    direction = rng.normal(size=6)
    noisy = cell + scale * direction / np.linalg.norm(direction)
    matrix = np.diag(np.exp(noisy[:3]))
    matrix[(1, 2, 2), (0, 0, 1)] = noisy[3:] * 5
    return Structure(Lattice(matrix), target.species, (target.frac_coords + randomized) % 1)


def training_row(current, label, conditions, evidence, after):
    before = evidence(current, conditions)
    if evaluate(before, after) != "accepted":
        raise ValueError("label_does_not_improve_active_constraint")
    coords = np.max(np.abs(periodic(current.frac_coords - label.frac_coords))) > 1e-6
    cell = not np.allclose(current.lattice.parameters, label.lattice.parameters, atol=1e-6, rtol=0)
    action = "coordinates_and_lattice" if coords and cell else "coordinates" if coords else "lattice"
    gains = [key for key, signal in before[0].items()
             if signal.triggered and after[0][key].error < signal.error - 1e-8]
    return {
        "current": correction_text(current), "corrected": correction_text(label),
        "conditions": conditions, "evidence": describe(before),
        "diagnosis": {"evidence_ids": gains, "action": action,
                      "expected_effect": "Reduce deviations for " + ", ".join(gains)},
    }


def make_data(args):
    run = Path(args.run)
    manifest = json.loads((run / "run.json").read_text())
    if manifest["mode"] != "no_intervention":
        raise ValueError("Use trajectories collected with no intervention")
    records = read_rows(args.train_csv, required=("material_id", "cif", *args.fields))
    ids = [r["material_id"] for r in records]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Training material IDs must be unique and nonempty")
    excluded = {r["material_id"] for file in args.exclude_csv
                for r in read_rows(file, required=("material_id",))}
    if excluded.intersection(ids):
        raise ValueError("Training and held-out CSVs overlap in material ID")
    targets = {r["material_id"]: r for r in records}
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    evidence = Evidence(args, load_predictor(args.predictor))
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory) / "pairs"
        work.mkdir()
        with (
            (run / "trajectory.jsonl").open(encoding="utf-8") as trace,
            (work / "trajectory.jsonl").open("w", encoding="utf-8") as real,
            (work / "synthetic.jsonl").open("w", encoding="utf-8") as fake,
            (work / "rejected.jsonl").open("w", encoding="utf-8") as rejected,
        ):
            for line in trace:
                frame = json.loads(line)
                step = frame["solver_step"]
                if not step or not frame["noise_timestep"] or step % args.every:
                    continue
                identity = {key: frame[key] for key in
                            ("target_id", "sample_id", "solver_step", "noise_timestep")}
                if frame["target_id"] not in targets:
                    raise ValueError(f"Trajectory target outside the training split: {identity}")
                row = targets[frame["target_id"]]
                conditions = {key: row[key] for key in args.fields}
                try:
                    current = state_structure(frame["atomic_numbers"], frame["frac_coords"],
                                              frame["lattice_matrix_angstrom"])
                    label = align(current, parse_cif(row["cif"]))
                    seed = refinement_seed(args.seed, row["material_id"], f'{frame["sample_id"]}:{step}')
                    noisy = synthetic(current, label, np.random.default_rng(seed))
                    # Score exactly the representation given to the model.
                    current, label, noisy = (parse_text(correction_text(s)) for s in (current, label, noisy))
                    after = evidence(label, conditions)
                    trajectory = training_row(current, label, conditions, evidence, after)
                    control = training_row(noisy, label, conditions, evidence, after)
                except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                    counts["rejected"] += 1
                    rejected.write(json.dumps({**identity, "reason": str(exc)}) + "\n")
                    continue
                for stream, example in ((real, trajectory), (fake, control)):
                    stream.write(json.dumps({**identity, **example}, allow_nan=False) + "\n")
                counts["accepted"] += 1
                if args.limit is not None and counts["accepted"] >= args.limit:
                    break
        save_json(work / "manifest.json", {
            "run": str(run.resolve()), "training_csv": str(Path(args.train_csv).resolve()),
            "excluded_csvs": [str(Path(file).resolve()) for file in args.exclude_csv],
            "accepted": counts["accepted"], "rejected": counts["rejected"],
            "fields": args.fields, "seed": args.seed, "every": args.every, "limit": args.limit,
            "evidence_config": {key: getattr(args, key) for key in (
                "predictor", "symprec", "angle_tolerance", "energy_trigger", "energy_tolerance",
                "gap_trigger", "gap_tolerance",
            )},
        })
        work.rename(output)
    print(f"{output}: {counts['accepted']} paired examples; {counts['rejected']} rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--exclude-csv", nargs="+", required=True, help="Held-out CSVs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fields", nargs="+", default=DEFAULT_FIELDS)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=1234)
    add_evidence_arguments(parser)
    args = parser.parse_args()
    if args.every < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--every and --limit must be positive")
    make_data(args)


if __name__ == "__main__":
    main()
