"""Run LLM proposals through diffusion and record replayable crystal states."""
import argparse
import hashlib
import fcntl
from importlib import import_module
from io import StringIO
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch_geometric.data import Batch

from correction import Controller, Evidence, MODES, propose_with_llm
from crystal import DEFAULT_FIELDS, graph, output_cif, parse_cif, read_rows, write_rows
from geometry import build
from experiments.timing import boundary, peak, reset_peak

CORRECTION_SETTINGS = ("check_every", "check_steps", "max_interventions", "correction_max_tokens",
                       "predictor", "symprec", "angle_tolerance", "energy_trigger", "energy_tolerance",
                       "gap_trigger", "gap_tolerance", "energy_min_gain", "gap_min_gain", "nf4")
EXTRA_DEFAULTS = {"check_steps": None, "energy_min_gain": 0., "gap_min_gain": 0.}

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def refinement_seed(seed, target_id, sample_id):
    key = json.dumps([seed, target_id, sample_id], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)


def run_candidate(model, row, device, args, trace, evidence=None, propose=None, events=None):
    profiling = getattr(args, "profile", False)
    captured = boundary(torch, device) if profiling else None
    identity = {key: row[key] for key in ("target_id", "sample_id")}
    seed = refinement_seed(args.seed, **identity)
    result = {
        **row, "refinement_seed": seed, "refined_cif": "", "refinement_seconds": "",
        "solver_steps": 0, "status": "invalid_proposal",
        "llm_calls": 0, "accepted_corrections": 0, "rejected_corrections": 0,
        "correction_input_tokens": 0, "correction_output_tokens": 0, "intervention_seconds": 0.0,
    }
    if profiling:
        result.update(candidate_wall_seconds=0., preparation_seconds=0., geometry_seconds=0.,
                      detection_seconds=0., llm_seconds=0., llm_decode_seconds=0., validation_seconds=0.,
                      required_io_seconds=0., output_serialization_seconds=0., check_opportunities=0, resets=0)
    if not row["cif"].strip():
        result["error"] = row.get("error") or "Empty proposal CIF"
        if profiling:
            result["candidate_wall_seconds"] = result["preparation_seconds"] = perf_counter() - captured
        return result

    try:
        data = graph(parse_cif(row["cif"]))
    except (ValueError, TypeError) as exc:
        result["error"] = f"Invalid proposal: {exc}"
        if profiling:
            result["candidate_wall_seconds"] = result["preparation_seconds"] = perf_counter() - captured
        return result

    torch.manual_seed(seed)
    batch = Batch.from_data_list([data]).to(device)
    atoms = data.atom_types.tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    controller = None
    if propose is not None:
        conditions = json.loads(row.get("conditions_json") or "{}")
        if not isinstance(conditions, dict) or not conditions:
            raise ValueError(f"Missing conditions_json for {identity}")
        controller = Controller(args, evidence, propose, conditions, identity,
                                lambda event: events.write(json.dumps(event, allow_nan=False) + "\n"))
    started = perf_counter()
    if profiling:
        result["preparation_seconds"] = started - captured
    result["status"] = "invalid_refinement"
    for t, coords, lattices in model.iter_sample(batch, args.step_lr, args.steps, intervene=(
        (lambda t, x, l: controller(t, x, l, atoms)) if controller else None
    )):
        step = args.steps - t
        result["solver_steps"] = step
        if step % args.record_every and t != 0:
            continue
        coords, lattice = coords.cpu(), lattices[0].cpu()
        if not (torch.isfinite(coords).all() and torch.isfinite(lattice).all()):
            result["error"] = f"Nonfinite refinement state at noise timestep {t}"
            break
        frame = {
            **identity, "noise_timestep": t, "solver_step": step,
            "elapsed_seconds": perf_counter() - started, "atomic_numbers": atoms,
            "frac_coords": coords.tolist(), "lattice_matrix_angstrom": lattice.tolist(),
        }
        if profiling:
            io_start = perf_counter()
        trace.write(json.dumps(frame, allow_nan=False) + "\n")
        if profiling:
            result["required_io_seconds"] += perf_counter() - io_start
        if t == 0:
            if profiling:
                cif_start = perf_counter()
            try:
                result["refined_cif"] = output_cif(lattice, atoms, coords)
                result.update(status="ok", error="")
            except ValueError as exc:
                result["error"] = str(exc)
            if profiling:
                result["output_serialization_seconds"] = perf_counter() - cif_start
    finish = boundary(torch, device) if profiling else perf_counter()
    result["refinement_seconds"] = finish - started
    if controller:
        result.update(llm_calls=controller.calls, accepted_corrections=controller.accepted,
                      rejected_corrections=controller.calls - controller.accepted,
                      correction_input_tokens=controller.input_tokens,
                      correction_output_tokens=controller.output_tokens,
                      intervention_seconds=controller.seconds)
        if profiling:
            result.update({stage: controller.timing[stage] for stage in
                           ("detection_seconds", "llm_seconds", "llm_decode_seconds", "validation_seconds")})
            result["required_io_seconds"] += controller.timing["event_io_seconds"]
            result["check_opportunities"] = controller.checks
    if profiling:
        result["candidate_wall_seconds"] = finish - captured
        # Residual includes solver work, solver bookkeeping and trajectory materialization.
        result["geometry_seconds"] = (finish - started) - sum(result[key] for key in
            ("required_io_seconds", "output_serialization_seconds", "detection_seconds",
             "llm_seconds", "validation_seconds"))
    return result


def run(args):
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(f".{output.name}.lock")
    had_lock = lock_path.exists()
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            waited = False
        except BlockingIOError:
            print(f"Waiting for the in-progress refinement at {output}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            waited = True
        if (waited or had_lock) and (output / "run.json").is_file():
            existing = json.loads((output / "run.json").read_text())
            source = Path(args.proposals or args.conditions).resolve()
            same_config = (
                existing["source_csv"] == str(source)
                and existing["checkpoint"] == str(Path(args.checkpoint).resolve())
                and all(existing[key] == getattr(args, key) for key in
                        ("mode", "seed", "steps", "record_every", "step_lr", "limit", "device"))
            )
            if args.mode != "no_intervention":
                actual = existing["correction"]
                same_config = (
                    same_config and actual is not None
                    and actual["model"] == str(Path(args.model).resolve())
                    and actual["adapter"] == str(Path(args.correction_adapter).resolve())
                    and all(actual.get(key, EXTRA_DEFAULTS.get(key)) == getattr(args, key)
                            for key in CORRECTION_SETTINGS)
                )
            if args.profile:
                same_config = same_config and (output / "timing.json").is_file()
            if args.proposals and not existing.get("generation") and same_config:
                print(f"Reused the completed refinement at {output}", flush=True)
                return
        if output.exists():
            raise FileExistsError(f"Choose a new output directory: {output}")
        run_refinement(args, output)


def run_refinement(args, output):
    device = torch.device(args.device)
    if args.profile:
        reset_peak(torch, device)
    load_start = perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_seconds = perf_counter() - load_start
    if args.steps > checkpoint["config"]["timesteps"]:
        raise ValueError("--steps exceeds the checkpoint diffusion schedule")

    with TemporaryDirectory(prefix=".irlcrys-", dir=output.parent) as temp:
        work = Path(temp) / "run"
        work.mkdir()
        proposals = work / "proposals.csv"
        started = perf_counter()
        generation_seconds = None
        if args.proposals:
            copyfile(args.proposals, proposals)
        else:
            from llm import sample

            conditions = read_rows(args.conditions, args.limit, required=args.fields)
            if not conditions:
                raise ValueError("Empty conditions CSV")
            sample(argparse.Namespace(**{**vars(args), "output": str(proposals)}), conditions)
            generation_seconds = perf_counter() - started
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        rows = read_rows(proposals, args.limit if args.proposals else None,
                         required=("target_id", "sample_id", "cif"))
        if not rows:
            raise ValueError("Empty proposals CSV")
        keys = [(row["target_id"], row["sample_id"]) for row in rows]
        if len(set(keys)) != len(keys) or any(not all(key) for key in keys):
            raise ValueError("Every proposal needs a unique nonempty (target_id, sample_id)")

        load_start = perf_counter()
        model = build(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state"])
        model.eval()
        evidence = None
        propose = None
        if args.mode != "no_intervention":
            predictor = load_predictor(args.predictor)
            if any(row["cif"] and not row.get("conditions_json") for row in rows):
                raise ValueError("Intervention requires conditions_json in proposals.csv")
            evidence = Evidence(args, predictor)
            propose = propose_with_llm(argparse.Namespace(
                **{**vars(args), "adapter": args.correction_adapter},
            ))
        ready = boundary(torch, device) if args.profile else None
        warmup = []
        if args.warmup_proposals:
            for row in read_rows(args.warmup_proposals, required=("cif", "target_id", "sample_id")):
                warmup_start = boundary(torch, device)
                run_candidate(model, row, device, args, StringIO(), evidence, propose, StringIO())
                warmup.append(boundary(torch, device) - warmup_start)
        if args.profile:
            compute_start = boundary(torch, device)
        with (
            (work / "trajectory.jsonl").open("w", encoding="utf-8") as trace,
            (work / "interventions.jsonl").open("w", encoding="utf-8") as events,
        ):
            results = [run_candidate(model, row, device, args, trace, evidence, propose, events)
                       for row in rows]
        fields = list(dict.fromkeys(key for result in results for key in result))
        write_rows(work / "results.csv", results, fields)
        if args.profile:
            compute_end = boundary(torch, device)
            save_json(work / "timing.json", dict(
                attempts=len(results), batch_size=1, device=str(device),
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                model_load_seconds=checkpoint_seconds + ready - load_start, warmup_seconds=warmup,
                first_request_seconds=warmup[0] if warmup else results[0]["candidate_wall_seconds"],
                wall_seconds=compute_end - compute_start, **peak(torch, device)))
        counts = {status: sum(row["status"] == status for row in results)
                  for status in ("ok", "invalid_proposal", "invalid_refinement")}
        source = args.proposals or args.conditions
        generation = None if args.proposals else {
            **{key: getattr(args, key) for key in
               ("fields", "nf4", "max_length", "samples", "temperature", "top_p")},
            "model": str(Path(args.model).resolve()), "adapter": str(Path(args.adapter).resolve()),
        }
        save_json(work / "run.json", {
            "schema_version": 2, "mode": args.mode, "seed": args.seed,
            "correction": None if propose is None else {
                **{key: getattr(args, key) for key in CORRECTION_SETTINGS},
                "model": str(Path(args.model).resolve()),
                "adapter": str(Path(args.correction_adapter).resolve()),
                "active_metrics": "space group and available configured predictions",
            },
            "source_csv": str(Path(source).resolve()), "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_config": checkpoint["config"], "device": str(device),
            "steps": args.steps, "record_every": args.record_every, "step_lr": args.step_lr,
            "limit": args.limit, "generation": generation, "proposal_phase_seconds": generation_seconds,
            "elapsed_seconds": perf_counter() - started, "counts": counts,
        })
        work.rename(output)
    print(f"{output}: {counts}")


def replay(args):
    with open(args.trajectory, encoding="utf-8") as trace:
        for line in trace:
            frame = json.loads(line)
            if (frame["target_id"], frame["sample_id"], frame["solver_step"]) != (
                args.target_id, args.sample_id, args.solver_step
            ):
                continue
            cif = output_cif(torch.tensor(frame["lattice_matrix_angstrom"]), frame["atomic_numbers"],
                             torch.tensor(frame["frac_coords"]))
            with open(args.output, "x", encoding="utf-8") as handle:
                handle.write(cif)
            return
    raise ValueError("No recorded frame for that target, sample and solver step")


def load_predictor(spec):
    if spec is None:
        return None
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("--predictor expects module:function")
    predictor = getattr(import_module(module), name)
    if not callable(predictor):
        raise ValueError("--predictor must resolve to a callable")
    return predictor


def add_evidence_arguments(parser):
    parser.add_argument("--predictor", help="Optional module:function returning calibrated properties")
    parser.add_argument("--symprec", type=float, default=0.1)
    parser.add_argument("--angle-tolerance", type=float, default=5.0)
    parser.add_argument("--energy-trigger", type=float, default=0.10)
    parser.add_argument("--energy-tolerance", type=float, default=0.05)
    parser.add_argument("--gap-trigger", type=float, default=0.5)
    parser.add_argument("--gap-tolerance", type=float, default=0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    source = launch.add_mutually_exclusive_group(required=True)
    source.add_argument("--proposals", help="Existing proposal CSV for matched comparisons")
    source.add_argument("--conditions", help="Generate proposals from this conditions CSV")
    launch.add_argument("--model")
    launch.add_argument("--adapter")
    launch.add_argument("--checkpoint", required=True)
    launch.add_argument("--output", required=True)
    launch.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    launch.add_argument("--warmup-proposals", help="Optional held-out, unscored warm-up proposals")
    launch.add_argument("--profile", action="store_true", help="Record disjoint candidate timings")
    launch.add_argument("--steps", type=int, default=200, help="Starting diffusion timestep")
    launch.add_argument("--record-every", type=int, default=10)
    launch.add_argument("--step-lr", type=float, default=1e-5)
    launch.add_argument("--seed", type=int, default=1234)
    launch.add_argument("--limit", type=int)
    launch.add_argument("--fields", nargs="+", default=DEFAULT_FIELDS)
    launch.add_argument("--nf4", action="store_true")
    launch.add_argument("--max-length", type=int, default=2048)
    launch.add_argument("--samples", type=int, default=1)
    launch.add_argument("--temperature", type=float, default=0.9)
    launch.add_argument("--top-p", type=float, default=0.9)
    launch.add_argument("--mode", choices=MODES, default="no_intervention")
    launch.add_argument("--correction-adapter")
    launch.add_argument("--check-every", type=int, default=20)
    launch.add_argument("--check-steps", type=int, nargs="+", help="Explicit solver steps for intervention checks")
    launch.add_argument("--energy-min-gain", type=float, default=0.)
    launch.add_argument("--gap-min-gain", type=float, default=0.)
    launch.add_argument("--max-interventions", type=int, default=3)
    launch.add_argument("--correction-max-tokens", type=int, default=2048)
    add_evidence_arguments(launch)
    export = commands.add_parser("replay")
    export.add_argument("--trajectory", required=True)
    export.add_argument("--target-id", required=True)
    export.add_argument("--sample-id", required=True)
    export.add_argument("--solver-step", type=int, required=True)
    export.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "replay":
        replay(args)
    else:
        if args.conditions and not (args.model and args.adapter):
            parser.error("--conditions requires --model and --adapter")
        if args.mode != "no_intervention" and not (args.model and args.correction_adapter):
            parser.error("Intervention requires --model and --correction-adapter")
        if min(args.check_every, args.max_interventions, args.correction_max_tokens) < 1:
            parser.error("Intervention interval, budget and token limit must be positive")
        if (args.conditions or args.mode != "no_intervention") and torch.cuda.device_count() > 1:
            parser.error("Expose one GPU with CUDA_VISIBLE_DEVICES for LLM proposal generation")
        if min(args.steps, args.record_every, args.samples, args.max_length) < 1:
            parser.error("Steps, recording interval, samples and maximum length must be positive")
        if args.check_steps and (args.check_steps != sorted(set(args.check_steps)) or
                                 not all(0 < step < args.steps for step in args.check_steps)):
            parser.error("--check-steps must be increasing, unique and inside the solver schedule")
        if not all(math.isfinite(gain) and gain >= 0 for gain in (args.energy_min_gain, args.gap_min_gain)):
            parser.error("Minimum improvements must be finite and nonnegative")
        if not 0 < args.step_lr < float("inf") or (args.limit is not None and args.limit < 1):
            parser.error("--step-lr and --limit must be positive")
        run(args)


if __name__ == "__main__":
    main()
