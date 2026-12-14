"""Convert the two official Figshare ALIGNN checkpoints to tensor-only files."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile
import io

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crystal import parse_cif, read_rows
from study_properties import alignn_score

root = Path(sys.argv[1])
sources = {"mp_e_form": "31458811", "mp_gappbe": "31458814"}
target_structure = parse_cif(read_rows("../mp_20/val.csv", 1)[0]["cif"])
report = {}
for name, publication_id in sources.items():
    source = root / f"{name}.zip"
    artifact = root / f"{name}.weights.pt"
    if not artifact.is_file():
        with ZipFile(source) as bundle:
            names = [key for key in bundle.namelist() if key.endswith((".pt", ".pth"))]
            best = next((key for key in names if "best_model" in key), None)
            if best is None and len(names) == 1:
                best = names[0]
            if best is None:
                raise ValueError(f"Ambiguous checkpoint: {names}")
            # Only the official publisher's archives enter this conversion.
            checkpoint = torch.load(io.BytesIO(bundle.read(best)), map_location="cpu", weights_only=False)
            state = checkpoint.get("model", checkpoint)
            if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
                raise TypeError("Expected a model state dictionary containing tensors")
            temporary = artifact.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(artifact)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    value = alignn_score(name, target_structure)
    report[name] = f"Figshare {publication_id} · sha256 {checksum} · smoke value {value:.6f}"
    print(report[name], flush=True)
(root / "ready").write_text("\n".join(report.values()) + "\n")
