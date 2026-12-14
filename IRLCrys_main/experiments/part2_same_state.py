"""Evaluate direct, structured and verified proposals on the same first-trigger states."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate_study import candidate_key
from crystal import parse_text, read_rows, write_rows
from correction import Controller, Evidence, Signal, propose_with_llm
from pipeline import load_predictor, save_json

METHODS = ("Direct + common", "Structured + common", "Structured + verification")


def main(root, group, policy_path):
    root.mkdir(parents=True, exist_ok=True)
    policy = json.loads(policy_path.read_text())
    args = SimpleNamespace(**policy["correction"], steps=policy["steps"], mode="feedback_direct")
    evidence = Evidence(args, load_predictor(args.predictor))
    propose = propose_with_llm(args)
    first = {}
    with (group / "full/interventions.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["called_llm"]:
                first.setdefault(candidate_key(event), event)
    frames = {}
    with (group / "diffusion/trajectory.jsonl").open() as stream:
        for line in stream:
            frame = json.loads(line)
            key = candidate_key(frame)
            if key in first and frame["solver_step"] == first[key]["solver_step"]:
                frames[key] = frame
    raw = read_rows(group / "raw/proposals.csv")
    if len(raw) != 300 or frames.keys() != first.keys():
        raise ValueError("Expected 300 targets and one archived frame per first trigger")
    details = []
    for n, row in enumerate(raw, 1):
        key = candidate_key(row)
        identity = dict(target_id=key[0], sample_id=key[1])
        if key not in first:
            details.append(dict(**identity, status="untriggered" if row["cif"] else "invalid_raw", results={}))
        else:
            frame, archived = frames[key], first[key]
            conditions = json.loads(row["conditions_json"])
            coords = torch.tensor(frame["frac_coords"], dtype=torch.float32)
            cell = torch.tensor(frame["lattice_matrix_angstrom"], dtype=torch.float32).unsqueeze(0)
            saved = archived["before"]
            signals = {name: Signal(**{k: values[k] for k in ("current", "target", "trigger", "tolerance")})
                       for name, values in saved["signals"].items()}
            notes = {k: v for k, v in saved.items() if k != "signals"}
            results = {}
            for method, mode, llm, check in (
                (METHODS[0], "feedback_direct", propose, True),
                (METHODS[1], "feedback_structured", lambda _: (archived["raw_output"], archived["output_tokens"],
                                                               archived["input_tokens"]), False),
            ):
                args.mode = mode
                events = []
                calls = iter([(signals, notes)])
                def score(structure, targets):
                    before = next(calls, None)
                    return before if before is not None else evidence(structure, targets)
                controller = Controller(args, score, llm, conditions, identity, events.append, check_diagnosis=check)
                controller(frame["noise_timestep"], coords, cell, frame["atomic_numbers"])
                if not events[0]["called_llm"]:
                    raise ValueError(f"Archived trigger did not reproduce for {key}")
                results[method] = events[0]
            results[METHODS[2]] = archived
            details.append(dict(**identity, status="triggered", results=results))
        if n % 10 == 0:
            print(f"Processed {n}/300 targets", flush=True)
    save_json(root / "details.json", details)
    rows = []
    for item in details:
        for method, event in item["results"].items():
            raw = event.get("raw_output", "")
            structural = raw
            if method != METHODS[0] and raw.lstrip().startswith("{"):
                structural = raw.strip().partition("\n")[2]
            try:
                parse_text(structural)
                parsed = True
            except (ValueError, TypeError):
                parsed = False
            rows.append(dict(target_id=item["target_id"], method=method, solver_step=event["solver_step"],
                             parsed=parsed, accepted=event["accepted"], reason=event["reason"],
                             input_tokens=event.get("input_tokens", ""), output_tokens=event.get("output_tokens", "")))
    write_rows(root / "proposals.csv", rows, rows[0].keys())
    save_json(root / "screening.json", dict(Counter(item["status"] for item in details)))
    print(f"Completed 300 targets with {len(first)} first-trigger states", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    main(args.output, args.group, args.policy)
