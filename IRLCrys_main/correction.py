"""Shared evidence, proposal and acceptance contract for fixed-species corrections."""
from dataclasses import dataclass
import json
import math
import os
from time import perf_counter

import numpy as np
import torch
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from crystal import parse_text

MODES = ("no_intervention", "scheduled_direct", "feedback_direct", "feedback_structured")
ACTIONS = ("coordinates", "lattice", "coordinates_and_lattice")
PROPERTIES = ("formation_energy_per_atom", "band_gap")


@dataclass(frozen=True)
class Signal:
    current: float
    target: float
    trigger: float
    tolerance: float

    @property
    def error(self):
        return abs(self.current - self.target)

    @property
    def triggered(self):
        return self.error > self.trigger


def state_structure(atoms, coords, lattice):
    coords, lattice = np.asarray(coords), np.asarray(lattice)
    if not np.isfinite(coords).all() or not np.isfinite(lattice).all():
        raise ValueError("Nonfinite geometry")
    if abs(np.linalg.det(lattice)) <= 1e-6:
        raise ValueError("Degenerate lattice")
    return Structure(Lattice(lattice), [Element.from_Z(int(z)) for z in atoms], coords % 1)


def correction_text(structure):
    params = [structure.lattice.lengths, structure.lattice.angles]
    lines = [" ".join(f"{x:.10f}" for x in values) for values in params]
    for species, coords in zip(structure.species, structure.frac_coords % 1):
        lines.extend([Element.from_Z(species.Z).symbol, " ".join(f"{x:.10f}" for x in coords)])
    return "\n".join(lines)


class Evidence:
    def __init__(self, args, predictor=None):
        self.args = args
        self.predictor = predictor
        if not math.isfinite(args.symprec) or args.symprec <= 0:
            raise ValueError("symprec must be positive and finite")
        for key in ("angle_tolerance", "energy_trigger", "energy_tolerance",
                    "gap_trigger", "gap_tolerance"):
            value = getattr(args, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")

    def __call__(self, structure, conditions):
        signals = {}
        notes = {}
        formula = conditions.get("pretty_formula")
        if formula:
            notes["composition_matches"] = (
                structure.composition.reduced_composition == Composition(formula).reduced_composition
            )
        group = conditions.get("spacegroup.number")
        if group not in (None, ""):
            target = float(group)
            if not target.is_integer() or not 1 <= target <= 230:
                raise ValueError("Target space group must be an integer from 1 to 230")
            current = SpacegroupAnalyzer(
                structure, symprec=self.args.symprec, angle_tolerance=self.args.angle_tolerance,
            ).get_space_group_number()
            # Space group numbers are labels, so distance is binary.
            signals["spacegroup"] = Signal(int(current != target), 0, 0, 0)
            notes["spacegroup_numbers"] = {"current": current, "target": int(target)}
        predicted = self.predictor(structure) if self.predictor else {}
        for name, prefix in zip(PROPERTIES, ("energy", "gap")):
            if name not in predicted or conditions.get(name) in (None, ""):
                continue
            value, target = float(predicted[name]), float(conditions[name])
            if not (math.isfinite(value) and math.isfinite(target)):
                raise ValueError(f"Nonfinite {name} prediction or target")
            signals[name] = Signal(value, target, getattr(self.args, f"{prefix}_trigger"),
                                   getattr(self.args, f"{prefix}_tolerance"))
        return signals, notes


def describe(evidence):
    signals, notes = evidence
    return {
        "signals": {
            key: {**vars(signal), "absolute_error": signal.error, "triggered": signal.triggered}
            for key, signal in signals.items()
        },
        **notes,
    }


def prompt(structure, conditions, evidence, structured):
    rule = (
        'First emit one JSON line with keys "evidence_ids" (list), "action" '
        '("coordinates", "lattice", or "coordinates_and_lattice"), and '
        '"expected_effect" (brief string). Then emit the corrected structure. '
        if structured else "Emit only the corrected structure. "
    )
    return (
        "Correct this crystal. Preserve the exact species and site order. "
        "Crystal format: one line of three lengths, one of three angles, followed by "
        "alternating element and fractional coordinate lines. " + rule
        + "\nTargets: " + json.dumps(conditions, sort_keys=True)
        + "\nEvidence: " + json.dumps(evidence, sort_keys=True)
        + "\nCurrent structure:\n" + correction_text(structure)
        + "\nResponse:\n"
    )


def parse_proposal(response, structured, before):
    response = response.strip()
    diagnosis = None
    if structured:
        header, _, response = response.partition("\n")
        diagnosis = json.loads(header)
        if not isinstance(diagnosis, dict):
            raise ValueError("Expected a JSON diagnosis object")
        ids, action = diagnosis.get("evidence_ids"), diagnosis.get("action")
        active = {name for name, value in before[0].items() if value.triggered}
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(i, str) or i not in active for i in ids)):
            raise ValueError("Diagnosis must cite triggered evidence IDs")
        if action not in ACTIONS or not isinstance(diagnosis.get("expected_effect"), str):
            raise ValueError("Invalid correction action or expected effect")
    return parse_text(response), diagnosis


def evaluate(before, after, diagnosis=None, min_improvements=None):
    """Require active gains and prevent loss of already satisfied constraints."""
    old, new = before[0], after[0]
    if old.keys() != new.keys():
        return "changed_evidence_set"
    if any(s.error <= s.tolerance and new[key].error > s.tolerance for key, s in old.items()):
        return "broke_satisfied_constraint"
    minimum = min_improvements or {}
    gains = {key for key, s in old.items() if s.triggered
             and new[key].error < s.error - 1e-8
             and s.error - new[key].error >= minimum.get(key, 0.)}
    if not gains:
        return "no_triggered_improvement"
    if diagnosis and not (gains & set(diagnosis["evidence_ids"])):
        return "no_cited_improvement"
    return "accepted"


def propose_with_llm(args):
    if os.getenv("IRLCRYS_LLM_WORKER_PY"):
        from experiments.part2_llm_worker import load_worker
        return load_worker(args)
    from llm import load

    model, tokenizer = load(args, training=False)

    @torch.inference_mode()
    def propose(text):
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        profiled = getattr(args, "profile", False)
        if profiled:
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            decode_start = perf_counter()
        tokens = model.generate(
            **inputs, do_sample=False, max_new_tokens=args.correction_max_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )[0, inputs.input_ids.size(1):]
        if profiled:
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            propose.last_decode_seconds = perf_counter() - decode_start
        return tokenizer.decode(tokens, skip_special_tokens=True), len(tokens), inputs.input_ids.size(1)

    return propose


class Controller:
    def __init__(self, args, evidence, propose, conditions, identity, write_event, *, check_diagnosis=True):
        self.args, self.evidence, self.propose = args, evidence, propose
        self.conditions, self.identity, self.write_event = conditions, identity, write_event
        self.check_diagnosis = check_diagnosis
        self.calls = self.accepted = self.input_tokens = self.output_tokens = 0
        self.seconds = 0.0
        self.timing = dict(detection_seconds=0., llm_seconds=0., validation_seconds=0.,
                           llm_decode_seconds=0., event_io_seconds=0.)
        self.checks = 0
        self.check_steps = args.check_steps or range(args.check_every, args.steps, args.check_every)
        self.min_improvements = dict(zip(PROPERTIES, (args.energy_min_gain, args.gap_min_gain)))

    def __call__(self, timestep, coords, lattices, atoms):
        step = self.args.steps - timestep
        if step not in self.check_steps:
            return None
        start = perf_counter()
        event = {**self.identity, "solver_step": step, "noise_timestep": timestep,
                 "called_llm": False, "accepted": False}
        updated = None
        stage_start = start
        stage = "detection_seconds"
        self.checks += 1
        try:
            if self.calls >= self.args.max_interventions:
                event["reason"] = "budget_exhausted"
                return None
            current = state_structure(atoms, coords.cpu().numpy(), lattices[0].cpu().numpy())
            before = self.evidence(current, self.conditions)
            event["before"] = describe(before)
            event["missing_evidence"] = [key for key in PROPERTIES if key in self.conditions and key not in before[0]]
            if self.args.mode != "scheduled_direct" and not any(s.triggered for s in before[0].values()):
                event["reason"] = "no_trigger"
                return None
            structured = self.args.mode == "feedback_structured"
            self.calls += 1
            event["called_llm"] = True
            event["current_structure"] = correction_text(current)
            now = perf_counter()
            event[stage] = now - stage_start
            stage, stage_start = "llm_seconds", now
            text, output_tokens, input_tokens = self.propose(
                prompt(current, self.conditions, event["before"], structured)
            )
            now = perf_counter()
            event[stage] = now - stage_start
            stage, stage_start = "validation_seconds", now
            if getattr(self.args, "profile", False):
                decode = getattr(self.propose, "last_decode_seconds", None)
                if decode is not None:
                    event["llm_decode_seconds"] = decode
                    self.timing["llm_decode_seconds"] += decode
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            event.update(raw_output=text, input_tokens=input_tokens, output_tokens=output_tokens)
            proposal_text = text
            if structured and not self.check_diagnosis and text.lstrip().startswith("{"):
                _, _, proposal_text = text.strip().partition("\n")
            candidate, diagnosis = parse_proposal(proposal_text, structured and self.check_diagnosis, before)
            event["parsed_structure"] = True
            event["diagnosis"] = diagnosis
            if [s.Z for s in candidate.species] != list(atoms):
                raise ValueError("Changed species or site order")
            displacement = (candidate.frac_coords - current.frac_coords + .5) % 1 - .5
            coords_changed = np.max(np.abs(displacement)) > 1e-6
            cell_changed = not np.allclose(
                candidate.lattice.parameters, current.lattice.parameters, atol=1e-6, rtol=0,
            )
            event["actual_edits"] = {"coordinates": bool(coords_changed), "lattice": bool(cell_changed)}
            if not (coords_changed or cell_changed):
                event["reason"] = "no_geometry_change"
                return None
            if diagnosis and (coords_changed, cell_changed) != {
                "coordinates": (True, False), "lattice": (False, True),
                "coordinates_and_lattice": (True, True),
            }[diagnosis["action"]]:
                raise ValueError("Declared action disagrees with the actual edit")
            # Preserve the current Cartesian orientation for coordinate-only edits.
            if cell_changed:
                cell = np.linalg.cholesky(candidate.lattice.metric_tensor)
                old_cell = np.linalg.cholesky(current.lattice.metric_tensor)
                matrix = cell @ np.linalg.solve(old_cell, current.lattice.matrix)
            else:
                matrix = current.lattice.matrix
            proposed_coords = coords.new_tensor(candidate.frac_coords) if coords_changed else coords
            proposed_cell = lattices.new_tensor(matrix).unsqueeze(0) if cell_changed else lattices
            candidate = state_structure(atoms, proposed_coords.cpu().numpy(),
                                        proposed_cell[0].cpu().numpy())
            after = self.evidence(candidate, self.conditions)
            event["after"] = describe(after)
            event["reason"] = evaluate(before, after, diagnosis, self.min_improvements)
            if event["reason"] == "accepted":
                updated = proposed_coords, proposed_cell
                self.accepted += 1
                event["accepted"] = True
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            event["reason"] = "invalid_proposal" if event["called_llm"] else "invalid_evidence"
            event["error"] = str(exc)
        finally:
            io_start = perf_counter()
            event[stage] = io_start - stage_start
            event["elapsed_seconds"] = io_start - start
            self.seconds += event["elapsed_seconds"]
            self.write_event(event)
            if getattr(self.args, "profile", False):
                for key in ("detection_seconds", "llm_seconds", "validation_seconds"):
                    self.timing[key] += event.get(key, 0.)
                self.timing["event_io_seconds"] += perf_counter() - io_start
        return updated
