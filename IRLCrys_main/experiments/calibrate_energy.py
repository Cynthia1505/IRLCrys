"""Fit CHGNet composition offsets using only MP-20 training targets."""
import argparse
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crystal import parse_cif, read_rows
from pipeline import save_json
from study_properties import total_energy


def collect(path, count, seed):
    rows = read_rows(path, required=("cif", "material_id", "formation_energy_per_atom"))
    data, failed = [], 0
    for row in random.Random(seed).sample(rows, count):
        try:
            structure = parse_cif(row["cif"])
            fractions = structure.composition.fractional_composition.get_el_amt_dict()
            difference = total_energy(structure) - float(row["formation_energy_per_atom"])
            if not np.isfinite(difference):
                raise ValueError("Nonfinite difference")
            data.append((row["material_id"], fractions, difference))
        except (ValueError, RuntimeError, TypeError):
            failed += 1
    return data, failed


def design(data, elements):
    return np.asarray([[x[1].get(el, 0.0) for el in elements] for x in data]), np.asarray([x[2] for x in data])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--val-count", type=int, default=128)
    args = parser.parse_args()

    train, train_failed = collect(args.train, args.train_count, 8231)
    validation, val_failed = collect(args.validation, args.val_count, 9054)
    elements = sorted({el for _, comp, _ in train for el in comp})
    x, y = design(train, elements)
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    val_covered = [row for row in validation if row[1].keys() <= set(elements)]
    vx, vy = design(val_covered, elements)
    if rank != len(elements) or not val_covered:
        raise ValueError(f"Calibration not identifiable: rank {rank}/{len(elements)} or no validation coverage")
    errors = np.abs(vx @ coeff - vy)
    save_json(args.output, {
        "offsets": dict(zip(elements, map(float, coeff))),
        "train_ids": [row[0] for row in train], "train_failures": train_failed,
        "validation_covered": len(val_covered), "validation_failures": val_failed,
        "validation_total": args.val_count, "validation_mae": float(errors.mean()),
        "validation_within_0.1": float((errors <= .1).mean()),
    })


if __name__ == "__main__":
    main()
