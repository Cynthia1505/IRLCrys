#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
py="$HOME/.conda/envs/irlcrys-qwen-cu128/bin/python"
case "$1" in
    qwen3.5-9b)
        name=qwen3.5-9b
        model=/mnt/raid_storage/wx/modelscope/Qwen/Qwen3.5-9B
        run="$PWD/runs/qwen35-9b-stage2-trajectory"
        gpus=(3)
        min_free=31500
        memory_limit=30000
        stage1_unit=irlcrys-stage1-qwen35-9b
        ;;
    qwen3.8-27b)
        name=qwen3.8-27b
        model=/mnt/raid_storage/wx/modelscope/greghavens/Qwen3.8-27B-bnb-4bit
        run="$PWD/runs/qwen38-27b-stage2-trajectory"
        gpus=(3 0 1 2)
        min_free=43000
        memory_limit=42000
        stage1_unit=irlcrys-stage1-qwen38-27b
        ;;
    *) exit 2 ;;
esac
adapter="$PWD/checkpoint/$name"
data="$PWD/runs/llama31-8b-stage2-scale/reference-trajectory-3000.jsonl"
output="$PWD/checkpoint/$name-stage2/trajectory-3000-adapter"
mkdir -p "$run" checkpoint/.gpu-locks

# The separate GPU watcher and the existing serial queue may reach this job
# at different times. Only one is allowed to write these checkpoints.
exec 10>"$run/.training.lock"
flock 10
if [[ -s "$output/complete" ]]; then
    printf 'Verified final adapter at %s after 1500 updates\n' "$output"
    exit 0
fi

CUDA_VISIBLE_DEVICES= "$py" - "$data" "$model" "$run/preflight.jsonl" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from transformers import AutoTokenizer
from llm import encode_rows

source, model, preflight = map(Path, sys.argv[1:])
digest = hashlib.sha256(source.read_bytes()).hexdigest()
reference = json.loads(source.with_name('trajectory-1000.json').read_text())['original_sha256']
assert digest == reference, 'Reference dataset checksum differs'
rows = [json.loads(line) for line in source.read_text().splitlines()]
assert len(rows) == 3000
assert len({(r['target_id'], r['sample_id'], r['solver_step']) for r in rows}) == len(rows)
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
sequences = encode_rows(SimpleNamespace(command='train-correction', max_length=3072), rows, tokenizer)
longest = sorted(range(len(rows)), key=lambda i: max(len(e['input_ids']) for e in sequences[2*i:2*i+2]),
                 reverse=True)[:8]
path = preflight.with_suffix('.tmp')
path.write_text(''.join(json.dumps(rows[i], allow_nan=False) + '\n' for i in longest))
path.replace(preflight)
print(f'Validated {len(rows)} training rows, SHA256={digest}; longest sequence = '
      f'{max(len(e["input_ids"]) for e in sequences)} tokens', flush=True)
PY

claim_gpu() {
    local candidate index free
    local -A free_by_gpu=()
    while IFS=, read -r index free; do
        free_by_gpu[$index]=${free//[[:space:]]/}
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
    for candidate in "${gpus[@]}"; do
        (( ${free_by_gpu[$candidate]:-0} >= min_free )) || continue
        exec 9>"checkpoint/.gpu-locks/$candidate"
        if flock -n 9; then
            gpu=$candidate
            return 0
        fi
    done
    return 1
}

if [[ ! -s "$output/complete" ]]; then
    next_report=0
    while :; do
        if systemctl --user is-active --quiet "$stage1_unit" ||
            [[ ! -s "$adapter/adapter_model.safetensors" || ! -s "$adapter/adapter_config.json" ]]; then
            if systemctl --user is-failed --quiet "$stage1_unit"; then
                echo "Stage-one service failed: $stage1_unit" >&2
                exit 1
            fi
            message="Waiting for the final $name stage-one adapter"
        else
            if claim_gpu; then break; fi
            message="Waiting for at least $min_free MiB free on one GPU (${gpus[*]})"
        fi
        if (( SECONDS >= next_report )); then
            printf '%s %s\n' "$(date -Is)" "$message"
            next_report=$((SECONDS + 300))
        fi
        sleep 5
    done
    "$py" - "$adapter/adapter_config.json" "$model" <<'PY'
import json
from pathlib import Path
import sys

assert json.loads(Path(sys.argv[1]).read_text())['base_model_name_or_path'] == sys.argv[2]
PY
    export CUDA_VISIBLE_DEVICES="$gpu"
    printf '%s Starting %s QLoRA on GPU %s\n' "$(date -Is)" "$name" "$gpu"
    base=(llm.py train-correction --model "$model" --adapter "$adapter"
          --cuda-memory-limit-mib "$memory_limit" --max-length 3072 --epochs 2
          --batch-size 1 --grad-accum 8 --lr .00005)
    if [[ $name == qwen3.5-9b ]]; then base+=(--nf4); fi
    resume=()
    if [[ -d "$output" ]]; then
        while IFS= read -r checkpoint; do
            if [[ -s "$checkpoint/optimizer.pt" && -s "$checkpoint/scheduler.pt" &&
                  -s "$checkpoint/trainer_state.json" && -s "$checkpoint/adapter_model.safetensors" &&
                  -s "$checkpoint/rng_state.pth" ]]; then
                resume=(--resume-from-checkpoint "$checkpoint")
                break
            fi
        done < <(find "$output" -maxdepth 1 -type d -name 'checkpoint-*' | sort -Vr)
    fi
    preflight="$run/preflight-gpu$gpu"
    if (( ${#resume[@]} )); then
        printf '%s Resuming from %s\n' "$(date -Is)" "${resume[1]}"
    elif [[ ! -s "$preflight/adapter_model.safetensors" ]]; then
        "$py" -u "${base[@]}" --csv "$run/preflight.jsonl" --max-steps 2 \
            --warmup-steps 0 --logging-steps 1 --save-steps 2 --output "$preflight"
    fi
    "$py" -u "${base[@]}" --csv "$data" --output "$output" \
        --warmup-steps 40 --save-steps 100 "${resume[@]}"

    "$py" - "$output" <<'PY'
import json
from pathlib import Path
import sys

from safetensors import safe_open

output = Path(sys.argv[1])
state = json.loads((output / 'checkpoint-1500/trainer_state.json').read_text())
assert state['global_step'] == 1500 and state['epoch'] == 2.0, state
with safe_open(output / 'adapter_model.safetensors', framework='np') as weights:
    assert weights.keys()
PY
    printf '%s\n' "$(date -Is)" > "$output/complete"
fi
printf 'Verified final adapter at %s after 1500 updates\n' "$output"
