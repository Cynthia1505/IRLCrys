"""CSV and crystal-text interfaces for conditional generation and refinement."""
import csv
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Element, Lattice, Structure
from torch_geometric.data import Data

DEFAULT_FIELDS = ("pretty_formula", "spacegroup.number", "formation_energy_per_atom", "band_gap")


def read_rows(path, limit=None, required=()):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}; check for Git LFS pointers")
        return list(islice(reader, limit))


def write_rows(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_cif(text):
    structure = Structure.from_str(text, fmt="cif")
    if not structure.is_ordered or not len(structure):
        raise ValueError("Expected a nonempty ordered crystal")
    return structure


def crystal_text(structure):
    """Adapted from CrysLLMGen get_crystal_string."""
    lengths, angles = structure.lattice.lengths, structure.lattice.angles
    lines = [" ".join(f"{x:.1f}" for x in lengths), " ".join(str(int(x)) for x in angles)]
    for species, coords in zip(structure.species, structure.frac_coords % 1):
        lines.extend([Element.from_Z(species.Z).symbol, " ".join(f"{x:.2f}" for x in coords)])
    return "\n".join(lines)


def parse_text(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 4 or len(lines) % 2:
        raise ValueError("Expected cell lengths, cell angles, and species/coordinate pairs")
    lengths, angles = [list(map(float, line.split())) for line in lines[:2]]
    coords = np.asarray([list(map(float, line.split())) for line in lines[3::2]])
    if len(lengths) != 3 or len(angles) != 3 or coords.shape != (len(lines[2::2]), 3):
        raise ValueError("Expected three lengths, angles, and fractional coordinates")
    if not np.isfinite(coords).all() or not np.isfinite(lengths + angles).all():
        raise ValueError("Nonfinite crystal data")
    if min(lengths) <= 0 or min(angles) <= 0 or max(angles) >= 180:
        raise ValueError("Invalid lattice parameters")
    lattice = Lattice.from_parameters(*lengths, *angles)
    if not np.isfinite(lattice.volume) or lattice.volume <= 1e-6:
        raise ValueError("Degenerate lattice")
    return Structure(lattice, [Element(s) for s in lines[2::2]], coords % 1)


def graph(structure):
    atoms = [species.Z for species in structure.species]
    if max(atoms) > 100:
        raise ValueError("CSPNet supports atomic numbers up to 100")
    return Data(
        num_nodes=len(atoms),
        num_atoms=torch.tensor([len(atoms)]),
        atom_types=torch.tensor(atoms),
        frac_coords=torch.tensor(structure.frac_coords % 1, dtype=torch.float32),
        lengths=torch.tensor([structure.lattice.lengths], dtype=torch.float32),
        angles=torch.tensor([structure.lattice.angles], dtype=torch.float32),
        lattice=torch.tensor(structure.lattice.matrix[None], dtype=torch.float32),
    )


def output_cif(matrix, atoms, coords):
    matrix, coords = matrix.detach().cpu().numpy(), coords.detach().cpu().numpy()
    if not np.isfinite(matrix).all() or not np.isfinite(coords).all():
        raise ValueError("Nonfinite refinement output")
    if abs(np.linalg.det(matrix)) <= 1e-6:
        raise ValueError("Degenerate refined lattice")
    return Structure(Lattice(matrix), [Element.from_Z(int(z)) for z in atoms], coords % 1).to(fmt="cif")
