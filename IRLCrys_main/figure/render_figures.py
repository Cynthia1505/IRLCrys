"""Export the figures indexed by figure-index.json to a separate directory."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

PAPER = Path(__file__).resolve().parent


def render(entry, output):
    folder = PAPER / entry["folder"]
    destination = output / entry["figure"]
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix="irlcrys-figure-") as directory:
        work = Path(directory)
        if entry["engine"] == "python":
            result = work / "export.pdf"
            subprocess.run([sys.executable, str(folder / "export.py"), str(result)], check=True)
        else:
            for source in (*folder.glob("*.pdf"), folder / "export.tex"):
                shutil.copyfile(source, work / source.name)
            result = work / "export.pdf"
            subprocess.run(
                [entry["engine"], "-halt-on-error", "-interaction=batchmode", "export.tex"],
                cwd=work, check=True, capture_output=True,
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream, result.open("rb") as source:
            shutil.copyfileobj(source, stream)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the generated PDFs")
    parser.add_argument("--figure", action="append", help="Figure path from the index, repeatable")
    args = parser.parse_args()
    entries = json.loads((PAPER / "figure-index.json").read_text())
    requested = set(args.figure or ())
    unknown = requested - {entry["figure"] for entry in entries}
    if unknown:
        parser.error(f"Unknown figure(s): {sorted(unknown)}")
    for entry in entries:
        if not requested or entry["figure"] in requested:
            try:
                render(entry, args.output.resolve())
            except subprocess.CalledProcessError as exc:
                if exc.stdout:
                    print(exc.stdout.decode(errors="replace"), file=sys.stderr)
                raise


if __name__ == "__main__":
    main()
