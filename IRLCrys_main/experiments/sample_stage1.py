"""Batched, restartable sampling for the shared MP-20 cohorts."""
import argparse
import fcntl
import json
from pathlib import Path
import random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crystal import DEFAULT_FIELDS, parse_cif, parse_text, read_rows, write_rows

FIELDS = ("material_id", *DEFAULT_FIELDS)
OUTPUT = ("target_id", "sample_id", "cif", "raw_text", "error", "conditions_json")


def cohort(source, path, count, seed):
    if not path.exists():
        rows = sorted(read_rows(source, required=FIELDS), key=lambda row: row["material_id"])
        selected = random.Random(seed).sample(rows, count)
        write_rows(path, ({key: r[key] for key in FIELDS} for r in selected), FIELDS)


def generate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".sampling.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        jobs = [(r, sample_id) for r in read_rows(args.conditions, required=FIELDS)
                for sample_id in range(args.samples)]
        completed = args.output / "proposals.csv"
        if completed.exists():
            verify(read_rows(completed, required=OUTPUT), jobs)
            if args.profile and not (args.output / "timing.json").is_file():
                raise ValueError("Use a fresh output directory for timing an existing cohort")
            return
        generate_batches(args, jobs)


def generate_batches(args, jobs):
    import torch
    from llm import load, prompt
    from experiments.timing import boundary, peak, reset_peak

    torch.cuda.set_per_process_memory_fraction(0.26)
    if args.profile:
        reset_peak(torch, "cuda")
    load_start = perf_counter()
    model, tokenizer = load(args, training=False)
    tokenizer.padding_side = "left"
    ready = boundary(torch, model.device) if args.profile else None
    warmup_seconds = []
    if args.warmup_conditions:
        for row in read_rows(args.warmup_conditions, required=FIELDS):
            started = boundary(torch, model.device)
            inputs = tokenizer([prompt(row, DEFAULT_FIELDS)], padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                model.generate(**inputs, do_sample=True, temperature=.8, top_p=.9,
                               max_new_tokens=768, pad_token_id=tokenizer.pad_token_id)
            warmup_seconds.append(boundary(torch, model.device)-started)
    wall_start = boundary(torch, model.device) if args.profile else None
    timing_rows = []
    resumed = False
    for start in range(0, len(jobs), args.batch_size):
        shard = args.output / f"batch-{start:06d}.csv"
        timing_path = shard.with_suffix(".timing.json")
        if shard.exists() and (not args.profile or timing_path.is_file()):
            if args.profile:
                timing_rows.append(json.loads(timing_path.read_text()))
                resumed = True
            continue
        batch = jobs[start:start + args.batch_size]
        if args.profile:
            batch_start = boundary(torch, model.device)
        torch.manual_seed(args.seed + start)
        inputs = tokenizer([prompt(r, DEFAULT_FIELDS) for r, _ in batch], padding=True,
                           return_tensors="pt").to(model.device)
        if args.profile:
            decode_start = boundary(torch, model.device)
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=True, temperature=.8, top_p=.9,
                                    max_new_tokens=768, pad_token_id=tokenizer.pad_token_id)
        if args.profile:
            decode_end = boundary(torch, model.device)
            input_tokens = inputs.attention_mask.sum(dim=1).tolist()
            generated_tokens = tokens[:, inputs.input_ids.shape[1]:].tolist()
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
            lengths = [next((i+1 for i,t in enumerate(seq) if t in eos), len(seq)) for seq in generated_tokens]
        records = []
        for (row, sample_id), generated in zip(batch, tokens):
            raw = tokenizer.decode(generated[inputs.input_ids.size(1):], skip_special_tokens=True)
            try:
                structure = parse_text(raw)
                cif = structure.to(fmt="cif")
                recovered = parse_cif(cif)
                if len(recovered) != len(structure) or recovered.composition != structure.composition:
                    raise ValueError("CIF round-trip changed the sites")
                error = ""
            except (ValueError, TypeError) as exc:
                cif, error = "", str(exc)
            records.append(dict(target_id=row["material_id"], sample_id=sample_id, cif=cif,
                                raw_text=raw, error=error,
                                conditions_json=json.dumps({key: row[key] for key in DEFAULT_FIELDS})))
        if args.profile:
            io_start = perf_counter()
        write_rows(shard, records, OUTPUT)
        if args.profile:
            end = perf_counter()
            timing = dict(batch_start_index=start, batch_size=len(batch), wall_seconds=end-batch_start,
                          preparation_seconds=decode_start-batch_start, decode_seconds=decode_end-decode_start,
                          postprocess_seconds=io_start-decode_end, io_seconds=end-io_start,
                          candidates=[dict(target_id=row["material_id"],sample_id=i,input_tokens=ni,
                                           output_tokens=no,valid=bool(record["cif"]))
                                      for (row,i),ni,no,record in zip(batch,input_tokens,lengths,records)])
            tmp = timing_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(timing,allow_nan=False))
            tmp.replace(timing_path)
            timing_rows.append(timing)
        print(f"{args.conditions.name}: {start+len(batch)}/{len(jobs)} generated", flush=True)
    records = [row for shard in sorted(args.output.glob("batch-*.csv"))
               for row in read_rows(shard, required=OUTPUT)]
    verify(records, jobs)
    write_rows(args.output / "proposals.csv", records, OUTPUT)
    if args.profile:
        wall_end = boundary(torch, model.device)
        (args.output / "timing.json").write_text(json.dumps(dict(
            attempts=len(records), wall_seconds=None if resumed else wall_end-wall_start,
            model_load_seconds=ready-load_start, warmup_seconds=warmup_seconds,
            first_request_seconds=warmup_seconds[0] if warmup_seconds else timing_rows[0]["wall_seconds"],
            resumed=resumed, seed=args.seed,
            device=str(model.device), device_name=torch.cuda.get_device_name(model.device),
            batch_size=args.batch_size, source=str(args.conditions.resolve()), model=str(args.model),
            **peak(torch, model.device), batches=timing_rows), indent=2, allow_nan=False)+"\n")


def verify(records, jobs):
    expected = {(row["material_id"], str(i)) for row, i in jobs}
    if len(records) != len(expected) or {(r["target_id"], r["sample_id"]) for r in records} != expected:
        raise ValueError("Proposal files do not match the expected cohort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-source")
    parser.add_argument("--count", type=int)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--nf4", action="store_true", default=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup-conditions", type=Path, help="Optional held-out, unscored warm-up targets")
    parser.add_argument("--profile", action="store_true", help="Record timing and token counts by batch")
    args = parser.parse_args()
    if args.cohort_source:
        cohort(args.cohort_source, args.conditions, args.count, args.seed)
    else:
        generate(args)


if __name__ == "__main__":
    main()
