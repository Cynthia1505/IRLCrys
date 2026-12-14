#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="$HOME/.conda/envs/crysllm/bin/python"
model=/mnt/raid_storage/wx/modelscope/LLM-Research/Meta-Llama-3.1-8B-Instruct
adapter=checkpoint/llama-3.1-8b
run="$PWD/runs/flowllm/llama-3.1-8b"
output="$PWD/checkpoint/flowllm/llama-3.1-8b"
train=../mp_20/train.csv
val=../mp_20/val.csv
mkdir -p "$run" checkpoint/.gpu-locks

"$py" - "$run" "$train" "$val" <<'PY'
from pathlib import Path
import sys

from experiments.sample_stage1 import FIELDS, cohort, read_rows

run, train, val = map(Path, sys.argv[1:])
all_train = read_rows(train, required=FIELDS)
train_ids = {row['material_id'] for row in all_train}
assert len(train_ids) == len(all_train) == 27136 and all(train_ids)
for held_out in (val, val.with_name('test.csv')):
    assert train_ids.isdisjoint(row['material_id'] for row in read_rows(held_out, required=('material_id',)))
for name, source, count, seed in (('training', train, len(all_train), 4321), ('validation', val, 300, 1234)):
    path = run / name / 'conditions.csv'
    cohort(source, path, count, seed)
    rows = read_rows(path, required=FIELDS)
    source_rows = read_rows(source, required=FIELDS)
    by_id = {row['material_id']: tuple(row[key] for key in FIELDS) for row in source_rows}
    assert len(rows) == len({row['material_id'] for row in rows}) == count
    assert all(tuple(row[key] for key in FIELDS) == by_id[row['material_id']] for row in rows)
    print(f'{name}: {count} conditions, one proposal per condition', flush=True)
PY

if [[ ! -s "$run/training/proposals.csv" || ! -s "$run/validation/proposals.csv" || ! -s "$output/complete" ]]; then
    gpu=1
    printf '%s Waiting for GPU %s to become available\n' "$(date -Is)" "$gpu"
    exec 9>"checkpoint/.gpu-locks/$gpu"
    while :; do
        flock 9
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( free >= 14500 )); then break; fi
        flock -u 9
        sleep 20
    done
    export CUDA_VISIBLE_DEVICES="$gpu"
    printf '%s Using GPU %s\n' "$(date -Is)" "$gpu"

    for split in training validation; do
        "$py" -u experiments/sample_stage1.py --conditions "$run/$split/conditions.csv" \
            --output "$run/$split" --model "$model" --adapter "$adapter" --samples 1 \
            --seed 4321 --batch-size 16
    done
    if [[ ! -s "$output/complete" ]]; then
        "$py" -u ../REflowllm/geometry.py train --device cuda \
            --csv "$run/training/proposals.csv" --targets-csv "$train" \
            --full-pairs-report "$run/training/pairs.csv" \
            --val-csv "$run/validation/proposals.csv" --val-targets-csv "$val" \
            --epochs 100 --batch-size 16 --lr .001 --validate-every 5 --output "$output/best.pt"
        printf '%s\n' "$(date -Is)" > "$output/complete"
    fi
fi
printf 'Frozen Flow checkpoint: %s\n' "$output/best.pt"
