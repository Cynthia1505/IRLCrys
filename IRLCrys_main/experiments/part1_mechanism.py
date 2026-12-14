"""Replay a single archived correction with the same future diffusion noise."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch
from torch_geometric.data import Batch

from evaluate_study import candidate_key
from geometry import build
from crystal import graph, output_cif, parse_cif, read_rows, write_rows
from pipeline import refinement_seed, save_json

SAMPLE_SEED = 4317
CASE_SEED = 6724


def archive(path, targets):
    events = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["target_id"] in targets:
                events[candidate_key(record)].append(record)
    return events


def tensors(frame, device):
    return (torch.tensor(frame["frac_coords"], device=device).reshape(-1, 3),
            torch.tensor(frame["lattice_matrix_angstrom"], device=device).reshape(1, 3, 3))


def state_distance(state, expected):
    coords, cell = state
    ref_coords, ref_cell = expected
    periodic = (coords - ref_coords + .5).remainder(1.) - .5
    return float(periodic.abs().max()), float((cell - ref_cell).abs().max())


def random_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def stages(model, batch, cutoff, state, rng, selected, step_lr, steps):
    torch.set_rng_state(rng["cpu"])
    if batch.frac_coords.is_cuda:
        torch.cuda.set_rng_state(rng["cuda"], batch.frac_coords.device)
    return {steps - t: (x, lattice) for t, x, lattice in
            model.iter_sample(batch, step_lr, cutoff, initial_state=state) if steps - t in selected}


def replay(group, output, device):
    raw = {candidate_key(row): row for row in read_rows(group / "raw/proposals.csv")}
    keys = sorted(random.Random(SAMPLE_SEED).sample(sorted(raw), 100))
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "cohort.json", {"sampling_seed": SAMPLE_SEED, "case_seed": CASE_SEED,
                                      "candidates": [list(key) for key in keys]})
    run = json.loads((group / "full/run.json").read_text())
    steps, seed, step_lr = run["steps"], run["seed"], run["step_lr"]
    targets = {key[0] for key in keys}
    all_events = archive(group / "full/interventions.jsonl", targets)
    retained = archive(group / "diffusion/trajectory.jsonl", targets)
    corrected = archive(group / "full/trajectory.jsonl", targets)
    checkpoint = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
    model = build(checkpoint["config"]).to(device).eval()
    model.load_state_dict(checkpoint["state"])
    snapshots = output / "states"
    snapshots.mkdir(exist_ok=True)
    status, observations, case_events = [], [], {}
    for n, key in enumerate(keys, 1):
        row = raw[key]
        tag = dict(target_id=key[0], sample_id=key[1])
        events = all_events.get(key, [])
        event = next((event for event in events if event["called_llm"]), None)
        initial_status = "invalid_raw" if not row["cif"] else "never_triggered"
        prefix = [e for e in events if event is None or e["solver_step"] <= event["solver_step"]]
        missing = sorted({name for e in prefix for name in e.get("missing_evidence", [])})
        detail = dict(**tag, status=initial_status, trigger_step="", accepted=False, reason="",
                      missing_evidence=";".join(missing), prefix_replay_frac_max="", prefix_replay_cell_max="",
                      invalid_evidence_checks=sum(e["reason"] == "invalid_evidence" for e in prefix))
        status.append(detail)
        if event is None:
            continue
        step = event["solver_step"]
        detail.update(status="triggered", trigger_step=step, accepted=event["accepted"], reason=event["reason"])
        case_events[key[0]] = event
        batch = Batch.from_data_list([graph(parse_cif(row["cif"]))]).to(device)
        torch.manual_seed(refinement_seed(seed, **tag))
        for t, x, lattice in model.iter_sample(batch, step_lr, steps):
            if steps - t == step:
                reconstructed = (x.clone(), lattice.clone())
                break
        rng = random_state(device)
        old_frames = {r["solver_step"]: r for r in retained[key]}
        full_frames = {r["solver_step"]: r for r in corrected[key]}
        before = tensors(old_frames[step], device)
        prefix_coords, prefix_cell = state_distance(reconstructed, before)
        detail.update(prefix_replay_frac_max=prefix_coords, prefix_replay_cell_max=prefix_cell)
        after = tensors(full_frames[step], device) if event["accepted"] else before
        torch.save({"before": tuple(x.cpu() for x in before), "after": tuple(x.cpu() for x in after),
                    "rng": rng, "solver_step": step, "refinement_seed": refinement_seed(seed, **tag)},
                   snapshots / f"{key[0]}.pt")
        next_step = min([point for point in run["correction"]["check_steps"] + [steps] if point > step])
        selected = {step, next_step, steps}
        keep = stages(model, batch, steps-step, before, rng, selected, step_lr, steps)
        end_rng = random_state(device)
        applied = stages(model, batch, steps-step, after, rng, selected, step_lr, steps) if event["accepted"] else keep
        if any(not torch.equal(value, end_rng[key]) for key, value in random_state(device).items()):
            raise AssertionError("Paired branches consumed different diffusion randomness")
        atoms = batch.atom_types.tolist()
        for recorded in sorted(selected):
            control_coords, control_cell = state_distance(keep[recorded], tensors(old_frames[recorded], device))
            moment = "immediate" if recorded == step else "next_and_final" if recorded == next_step == steps else (
                "next" if recorded == next_step else "final"
            )
            records = []
            for branch in (keep, applied):
                coords, cell = branch[recorded]
                try:
                    records.append(output_cif(cell[0].cpu(), atoms, coords.cpu()))
                except (ValueError, RuntimeError):
                    records.append("")
            observations.append(dict(**tag, trigger_step=step, solver_step=recorded, steps_after=recorded-step,
                                     moment=moment, accepted=event["accepted"], keep_cif=records[0],
                                     archived_control_frac_max=control_coords, archived_control_cell_max=control_cell,
                                     applied_cif=records[1], conditions_json=row["conditions_json"],
                                     triggered=";".join(name for name, value in event["before"]["signals"].items()
                                                        if value["triggered"])))
        if n % 10 == 0:
            print(f"Processed {n}/{len(keys)} selected targets", flush=True)
    write_rows(output / "status.csv", status, status[0].keys())
    write_rows(output / "branches.csv", observations, observations[0].keys())
    save_json(output / "events.json", case_events)
    print(Counter(row["status"] for row in status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    replay(args.group, args.output, torch.device(args.device))
