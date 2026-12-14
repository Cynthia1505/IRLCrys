"""CPU property predictors for the MP-20 study."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


def valid_cell(structure):
    singular = np.linalg.svd(structure.lattice.matrix, compute_uv=False)
    if singular.min() < 0.5 or structure.volume / len(structure) < 2:
        raise ValueError("Cell is too compressed for a reliable neighbor graph")


@lru_cache(maxsize=1)
def chgnet():
    from chgnet.model.model import CHGNet

    return CHGNet.load().to("cpu").eval()


def total_energy(structure):
    valid_cell(structure)
    return float(chgnet().predict_structure(structure, task="e")["e"])


@lru_cache(maxsize=2)
def alignn_model(name):
    from alignn.models.alignn import ALIGNN, ALIGNNConfig

    root = Path(os.environ["IRLCRYS_PROPERTY_DIR"])
    with ZipFile(root / f"{name}.zip") as bundle:
        config = next(key for key in bundle.namelist() if key.endswith("/config.json") or key == "config.json")
        candidates = [key for key in bundle.namelist() if key.endswith((".pt", ".pth"))]
        weights = next((key for key in candidates if "best_model" in key), None)
        if weights is None and len(candidates) == 1:
            weights = candidates[0]
        if weights is None:
            raise ValueError(f"Could not identify the checkpoint in {name}")
        settings = json.loads(bundle.read(config))
        network = ALIGNN(ALIGNNConfig(**settings["model"]))
        # The published archive contains an old optimizer/scheduler object alongside
        # the model. A verified conversion stores only the tensors used in inference.
        state = torch.load(root / f"{name}.weights.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(state)
    return network.eval()


def alignn_score(name, structure):
    from alignn.graphs import Graph
    from jarvis.core.atoms import Atoms

    valid_cell(structure)
    atoms = Atoms(lattice_mat=structure.lattice.matrix, coords=structure.frac_coords,
                  elements=[site.specie.symbol for site in structure], cartesian=False)
    graph, line_graph = Graph.atom_dgl_multigraph(atoms, cutoff=8, max_neighbors=12)
    with torch.inference_mode():
        out = alignn_model(name)([graph, line_graph, torch.tensor(atoms.lattice_mat)])
    value = float(out.reshape(-1)[0])
    if not math.isfinite(value):
        raise ValueError("Nonfinite ALIGNN output")
    return value


@lru_cache(maxsize=1)
def energy_offsets():
    path = Path(os.environ["IRLCRYS_PROPERTY_DIR"]) / "chgnet_calibration.json"
    return json.loads(path.read_text())["offsets"]


def feedback(structure):
    values = {}
    offsets = energy_offsets()
    composition = structure.composition.fractional_composition.get_el_amt_dict()
    if set(composition) <= offsets.keys():
        try:
            values["formation_energy_per_atom"] = total_energy(structure) - sum(
                fraction * offsets[element] for element, fraction in composition.items()
            )
        except (ValueError, RuntimeError):
            pass
    try:
        values["band_gap"] = max(0.0, alignn_score("mp_gappbe", structure))
    except (ValueError, RuntimeError):
        pass
    return values


def evaluate(structure):
    values = {}
    for key, name in (("formation_energy_per_atom", "mp_e_form"), ("band_gap", "mp_gappbe")):
        try:
            value = alignn_score(name, structure)
            values[key] = max(0.0, value) if key == "band_gap" else value
        except (ValueError, RuntimeError):
            pass
    return values
