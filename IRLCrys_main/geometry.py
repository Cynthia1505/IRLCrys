"""Train the geometry model or refine LLM proposals in CSV format."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from crystal import graph, output_cif, parse_cif, read_rows, write_rows
from models_ddpm.diffusion import CSPDiffusion


def build(config):
    return CSPDiffusion(run_type="train", **config)


def training_data(path, limit=None, *, random_seed=None):
    rows = read_rows(path, None if random_seed is not None else limit, required=("cif",))
    if random_seed is not None and limit and len(rows) > limit:
        from random import Random

        rows = Random(random_seed).sample(rows, limit)
    data = [graph(parse_cif(row["cif"])) for row in rows]
    print(f"Loaded {len(data)} structures from {path}", flush=True)
    return data


def loss_fn(model, batch):
    return model(batch)[0]


def refine_batch(model, batch, steps):
    if steps > model.beta_scheduler.timesteps:
        raise ValueError("--steps exceeds the checkpoint diffusion schedule")
    refined, _ = model.sample(batch, diff_steps=steps)
    return refined["lattices"], refined["frac_coords"]


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args, device):
    data = training_data(args.csv, args.limit)
    if not data:
        raise ValueError("No training structures")
    config = {key: getattr(args, key) for key in ("timesteps", "hidden_dim", "num_layers", "num_freqs")}
    model = build(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    validation = (DataLoader(training_data(args.val_csv, args.val_limit, random_seed=args.seed),
                             batch_size=args.batch_size) if args.val_csv else None)
    output = Path(args.output)
    latest = output.with_name(output.stem + ".latest.pt")
    first_epoch, step, best_loss, stale = 0, 0, float("inf"), 0
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["training_args"] != schedule_args(args):
            raise ValueError("Incompatible diffusion resume configuration")
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch, step = saved["epoch"], saved["step"]
        best_loss, stale = saved["best_loss"], saved["stale"]
    completed = first_epoch
    for epoch in range(first_epoch, args.epochs):
        torch.manual_seed(args.seed + epoch)
        np.random.seed(args.seed + epoch)
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader):
            group_start = index - index % args.grad_accum
            group_size = min(args.grad_accum, len(loader) - group_start)
            loss = loss_fn(model, batch.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            total_loss += loss.detach().item()
            (loss / group_size).backward()
            if (index - group_start + 1) != group_size:
                continue
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch + 1} step={step} loss={loss.item():.6f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        completed = epoch + 1
        weights = {"config": config, "state": model.state_dict()}
        if validation is not None:
            model.eval()
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            with torch.no_grad():
                val_loss = sum(loss_fn(model, batch.to(device)).item()
                               for batch in validation) / len(validation)
            if not np.isfinite(val_loss):
                raise FloatingPointError("Nonfinite validation loss")
            print(f"epoch={completed} validation_loss={val_loss:.6f}", flush=True)
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                atomic_save(weights, output)
            else:
                stale += 1
        else:
            atomic_save(weights, output)
        atomic_save({**weights, "optimizer": optimizer.state_dict(), "epoch": completed,
                     "step": step, "best_loss": best_loss, "stale": stale,
                     "training_args": schedule_args(args)}, latest)
        if (args.patience and stale >= args.patience) or (args.max_steps and step >= args.max_steps):
            break
    print(f"Finished {completed} epochs and {step} updates. Weights: {output}", flush=True)


def schedule_args(args):
    return {key: getattr(args, key) for key in (
        "csv", "val_csv", "val_limit", "seed", "batch_size", "grad_accum", "lr", "limit", "max_steps",
    )}


@torch.inference_mode()
def refine(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    rows = read_rows(args.csv, args.limit, required=("cif",))
    outputs = []
    for row in rows:
        error, refined = row.get("error", ""), ""
        if row["cif"]:
            try:
                batch = Batch.from_data_list([graph(parse_cif(row["cif"]))]).to(device)
            except (ValueError, TypeError) as exc:
                error = str(exc)
            else:
                lattices, coords = refine_batch(model, batch, args.steps)
                try:
                    refined = output_cif(lattices[0], batch.atom_types.tolist(), coords)
                except ValueError as exc:
                    error = str(exc)
        outputs.append({**row, "refined_cif": refined, "error": error})
    fields = list(dict.fromkeys([*rows[0], "refined_cif", "error"])) if rows else ["cif", "refined_cif", "error"]
    write_rows(args.output, outputs, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "refine"))
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--val-csv")
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-freqs", type=int, default=128)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--checkpoint")
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    if min(args.batch_size, args.grad_accum, args.epochs) < 1:
        parser.error("Batch size, gradient accumulation and epochs must be positive")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.command == "refine" and not args.checkpoint:
        parser.error("refine requires --checkpoint")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    (train if args.command == "train" else refine)(args, torch.device(args.device))


if __name__ == "__main__":
    main()
