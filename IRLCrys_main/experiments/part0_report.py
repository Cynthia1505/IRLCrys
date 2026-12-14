"""Validation-only threshold selection, property checks and pipeline acceptance."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from evaluate_study import PROPERTIES, candidate_key, cumulative, spacegroup, summarize
from crystal import parse_cif, read_rows, write_rows
from pipeline import save_json


def marked(text):
    return {"True": True, "False": False, "": None}[text]


def score_index(path):
    data = {}
    for row in read_rows(path / "candidates.csv"):
        data.setdefault(row["method"], {})[candidate_key(row)] = row
    return data


def select(folder, output, baseline, names):
    data = score_index(folder)
    summary = json.loads((folder / "summary.json").read_text())["methods"]
    keys = sorted(data["Raw LLM"])
    flags = {name: np.array([data[name][key]["Complex"] == "True" for key in keys], dtype=float)
             for name in names}
    def cost(name):
        return (summary[name]["llm_calls"], summary[name]["refinement_seconds"], name != baseline, name)

    best = min(names, key=lambda name: (-flags[name].sum(), *cost(name)))
    samples = np.random.default_rng(4317).integers(0, len(keys), size=(5000, len(keys)))
    report = {}
    for name in names:
        delta = flags[best] - flags[name]
        bootstrap = delta[samples].mean(axis=1)
        report[name] = {**summary[name]["pmr"]["Complex"], "attempts": len(keys),
                        "llm_calls": cost(name)[0], "refinement_seconds": cost(name)[1],
                        "rejected": summary[name]["rejected"],
                        "accepted": summary[name]["accepted"],
                        "paired_gap_from_best": float(delta.mean()),
                        "paired_bootstrap_se": float(bootstrap.std(ddof=1))}
    eligible = [name for name in names if report[name]["paired_gap_from_best"] <= report[name]["paired_bootstrap_se"]]
    low_success = report[best]["matched"] < 5
    chosen = baseline if low_success else min(eligible, key=cost)
    save_json(output, {"selected": chosen, "best_observed": best, "baseline": baseline,
                       "reason": "fewer_than_five_successes" if low_success else "one_paired_standard_error",
                       "eligible": eligible, "candidates": report})
    print(chosen)


def property_checks(root):
    from study_properties import evaluate, feedback

    selected = {r["material_id"]: r for r in read_rows(root / "conditions.csv")}
    train_ids = {r["material_id"] for r in read_rows("../mp_20/train.csv")}
    props = root / "properties"
    calibration = json.loads((props / "chgnet_calibration.json").read_text())
    if not calibration["train_ids"] or not set(calibration["train_ids"]) <= train_ids:
        raise ValueError("CHGNet calibration contains IDs outside the training split")
    metrics = {"formation_energy_per_atom": .1, "band_gap": .3}
    rows, references = [], []
    for row in read_rows("../mp_20/val.csv"):
        key = row["material_id"]
        if key not in selected:
            continue
        structure = parse_cif(row["cif"])
        references.append(structure)
        online, terminal = feedback(structure), evaluate(structure)
        for name, predictions in (("feedback", online), ("terminal", terminal)):
            for metric, tolerance in metrics.items():
                target = float(row[metric])
                value = predictions.get(metric)
                error = None if value is None else abs(value - target)
                rows.append(dict(target_id=key, role=name, property=metric, reference=target, predicted=value,
                                 absolute_error=error, within_tolerance=None if error is None else error <= tolerance))
    if len(references) != 50:
        raise ValueError("Expected exactly 50 property-validation reference structures")
    write_rows(root / "property-validation.csv", rows, rows[0].keys())
    report = {}
    for key in sorted({(r["role"], r["property"]) for r in rows}):
        subset = [r for r in rows if (r["role"], r["property"]) == key]
        errors = [r["absolute_error"] for r in subset if r["absolute_error"] is not None]
        tolerance = metrics[key[1]]
        margin = .02 if key[1] == "formation_energy_per_atom" else .05
        report["/".join(key)] = {**summarize([r["within_tolerance"] for r in subset]),
                                "mae": float(np.mean(errors)) if errors else None,
                                "near_tolerance": sum(abs(error - tolerance) <= margin for error in errors),
                                "near_tolerance_margin": margin}
    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    files = sorted(p for p in props.iterdir() if p.suffix in (".pt", ".zip", ".json"))
    files.extend(Path(path) for path in ("checkpoint/llama-3.1-8b/adapter_model.safetensors",
                  "checkpoint/llama-3.1-8b-stage2/trajectory-adapter/adapter_model.safetensors",
                  "checkpoint/diffusion/best.pt", "checkpoint/flowllm/llama-3.1-8b/best.pt",
                  "pipeline.py", "correction.py", "models_ddpm/diffusion.py", "study_properties.py",
                  "experiments/evaluate_study.py", "experiments/part0_cohort.py", "experiments/run_part0.sh",
                  "experiments/part0_report.py", "experiments/sample_stage1.py"))
    save_json(root / "property-validation.json", {
        "targets": len(references), "metrics": report, "feedback_gap_shared_with_terminal": True,
        "terminal_formation_energy_model": "ALIGNN mp_e_form", "feedback_formation_energy_model": "CHGNet with train-only offsets",
        "versions": {name: importlib.metadata.version(name) for name in ("pymatgen", "chgnet", "alignn", "torch", "transformers")},
        "sha256": {str(path): sha(path) for path in files},
        "coordinate_checks": coordinate_checks(references[:5]),
    })
    print(f"Checked proxy scoring on {len(references)} labeled validation references")


def coordinate_checks(structures):
    from correction import state_structure

    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    counts = 0
    for structure in structures:
        coords = structure.frac_coords
        lattice = structure.lattice.matrix
        atomic_numbers = [species.Z for species in structure.species]
        if not np.allclose(coords @ lattice, structure.cart_coords, atol=1e-7, rtol=0):
            raise ValueError("Fractional-to-Cartesian coordinate mismatch")
        wrapped = state_structure(atomic_numbers, coords + np.array([1, -2, 3]), lattice @ rotation)
        if not np.allclose(wrapped.lattice.metric_tensor, structure.lattice.metric_tensor, atol=1e-7, rtol=0):
            raise ValueError("Rotation changed the lattice metric")
        original = SpacegroupAnalyzer(structure, symprec=.2, angle_tolerance=5).get_space_group_number()
        transformed = SpacegroupAnalyzer(wrapped, symprec=.2, angle_tolerance=5).get_space_group_number()
        if original != transformed or wrapped.composition != structure.composition:
            raise ValueError("Periodicity or rotation changed composition or symmetry")
        counts += 1
    return {"passed_structures": counts, "symprec_angstrom": .2}


def audit(root, raw, names):
    keys = set(raw)
    results = {}
    for name in names:
        rows = read_rows(root / name / "results.csv")
        if {candidate_key(row) for row in rows} != keys or len(rows) != len(keys):
            raise ValueError(f"Unpaired refinement outputs: {name}")
        trace, interventions = {}, {}
        for key, path in ((trace, "trajectory.jsonl"), (interventions, "interventions.jsonl")):
            for line in (root / name / path).read_text().splitlines():
                record = json.loads(line)
                key.setdefault(candidate_key(record), []).append(record)
        reasons = Counter()
        serialization_failed = 0
        for row in rows:
            key = candidate_key(row)
            events = interventions.get(key, [])
            if sum(e["called_llm"] for e in events) != int(row["llm_calls"]) or int(row["llm_calls"]) > 3:
                raise ValueError("LLM call count mismatch or exceeded budget")
            if sum(e["accepted"] for e in events) != int(row["accepted_corrections"]):
                raise ValueError("Accepted corrections disagree with the trace")
            reasons.update(e["reason"] for e in events)
            if row["status"] != "ok":
                continue
            if [r["solver_step"] for r in trace[key]] != [0, 40, 80, 120, 160, 200]:
                raise ValueError("Completed diffusion trace has missing steps")
            if name != "diffusion" and [e["solver_step"] for e in events] != [40, 80, 120, 160]:
                raise ValueError("Missing check opportunities")
            source = parse_cif(raw[key]["cif"])
            if any(frame["atomic_numbers"] != [species.Z for species in source.species] for frame in trace[key]):
                raise ValueError("Refinement changed fixed atom types or site order")
            try:
                final = parse_cif(row["refined_cif"])
            except (ValueError, TypeError, RuntimeError):
                serialization_failed += 1
                continue
            if source.composition != final.composition:
                serialization_failed += 1
        results[name] = {"status": dict(Counter(r["status"] for r in rows)),
                         "intervention_reasons": dict(reasons), "cif_roundtrip_failures": serialization_failed}
    flow = read_rows(root / "flow-smoke.csv")
    if [candidate_key(row) for row in flow] != list(raw)[:5] or not any(r["refined_cif"] for r in flow):
        raise ValueError("Flow smoke did not preserve candidate alignment or produce a CIF")
    results["flow_smoke"] = {"attempts": len(flow), "valid": sum(bool(row["refined_cif"]) for row in flow)}
    return results


def sensitivity(root, raw, name, scores):
    branches = {"Raw LLM": raw, "diffusion": {candidate_key(r): r for r in read_rows(root / "diffusion/results.csv")},
                name: {candidate_key(r): r for r in read_rows(root / name / "results.csv")}}
    scenarios = [(.1, .3, .2), (.05, .3, .2), (.15, .3, .2), (.1, .2, .2), (.1, .5, .2),
                 (.1, .3, .1), (.1, .3, .3)]
    rows = []
    for method, candidates in branches.items():
        symmetries = {}
        for key, row in candidates.items():
            fixed = scores[method][key]
            if fixed["valid"] != "True":
                continue
            structure = parse_cif(row["cif" if method == "Raw LLM" else "refined_cif"])
            conditions = json.loads(raw[key]["conditions_json"])
            symmetries[key] = {value: spacegroup(structure, conditions, value) for value in (.1, .2, .3)}
        for energy, gap, symprec in scenarios:
            flags = []
            for key, fixed in scores[method].items():
                if key not in symmetries:
                    flags.append(False)
                    continue
                conditions = json.loads(raw[key]["conditions_json"])
                properties = [None if not fixed[k] else abs(float(fixed[k]) - float(conditions[k])) <= eps
                              for k, eps in zip(PROPERTIES, (energy, gap))]
                flags.append(cumulative([marked(fixed["composition_hit"]), symmetries[key][symprec], *properties])[-1])
            rows.append({"method": method, "energy_tolerance": energy, "gap_tolerance": gap, "symprec": symprec,
                         **summarize(flags)})
    write_rows(root / "sensitivity-validation.csv", rows, rows[0].keys())


def verify(root, final, selected):
    raw = {candidate_key(row): row for row in read_rows(root / "raw/proposals.csv")}
    if len(raw) != 50:
        raise ValueError("Expected 50 shared Raw proposals")
    scores = score_index(root / "acceptance-scores")
    branches = ("diffusion", selected, "minimum-gain")
    report = audit(root, raw, branches)
    sensitivity(root, raw, final, scores)

    base = score_index(root / "trigger-scores")["e010-g050"]
    eligible = set()
    for line in (root / "e010-g050/interventions.jsonl").read_text().splitlines():
        event = json.loads(line)
        signals = event.get("before", {}).get("signals", {})
        band = signals.get("band_gap")
        if band and .3 < band["absolute_error"] <= .5 and not any(s["triggered"] for s in signals.values()):
            eligible.add(candidate_key(event))
    deadband = summarize([marked(base[key]["Complex"]) for key in eligible]) if eligible else None
    config = json.loads((root / final / "run.json").read_text())
    save_json(root / "frozen-policy.json", {"validation_only": True, "targets": len(raw), "run": final,
                                           "steps": config["steps"], "seed": config["seed"],
                                           "correction": config["correction"],
                                           "band_gap_deadband": {"targets": len(eligible), "final_pmr": deadband},
                                           "checks": report,
                                           "scores": "acceptance-scores/summary.json",
                                           "sensitivity_smoke": "sensitivity-validation.csv"})


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "select":
        select(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif command == "properties":
        property_checks(Path(sys.argv[2]))
    elif command == "verify":
        verify(Path(sys.argv[2]), *sys.argv[3:])
    else:
        raise SystemExit(f"Unknown report command: {command}")
