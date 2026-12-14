#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="$HOME/.conda/envs/crysllm/bin/python"
props="$HOME/.conda/envs/irlcrys-properties/bin/python"
model=/mnt/raid_storage/wx/modelscope/LLM-Research/Meta-Llama-3.1-8B-Instruct
run="$PWD/runs/llama31-8b-stage2-scale"
original="$run/reference-trajectory-3000.jsonl"
export IRLCRYS_PROPERTY_DIR="$run/properties"
scale=$1
case "$scale" in
    1000) gpu_order=(1 0) ;;
    9000) gpu_order=(0 1) ;;
    *) exit 2 ;;
esac
mkdir -p "$run" checkpoint/.gpu-locks

on_gpu() {
    local gpu free status
    while :; do
        mapfile -t free < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
        for gpu in "${gpu_order[@]}"; do
            (( ${free[gpu]:-0} >= 14500 )) || continue
            if (
                flock -n 9 || exit 75
                export CUDA_VISIBLE_DEVICES="$gpu"
                printf '%s GPU %s: %s\n' "$(date -Is)" "$gpu" "$*"
                exec "$@"
            ) 9>"checkpoint/.gpu-locks/$gpu"; then
                return 0
            else
                status=$?
                (( status == 75 )) || return "$status"
            fi
        done
        sleep 15
    done
}

dataset="$run/trajectory-$scale.jsonl"
output="$PWD/checkpoint/llama-3.1-8b-stage2/trajectory-$scale-adapter"
if [[ ! -s "$dataset" && $scale == 9000 ]]; then
    extra=()
    accepted=0
    for ((wave=1; accepted<6000; wave++)); do
        printf -v dir '%s/wave-%02d' "$run" "$wave"
        "$py" experiments/stage2_scale_data.py cohorts --train ../mp_20/train.csv \
            --previous "$run/reference-conditions.csv" --wave "$wave" --output "$dir/conditions.csv"
        if [[ ! -s "$dir/proposals.csv" ]]; then
            on_gpu "$py" -u experiments/sample_stage1.py --conditions "$dir/conditions.csv" \
                --output "$dir" --model "$model" --adapter checkpoint/llama-3.1-8b \
                --samples 2 --seed "$((8765 + wave))" --batch-size 16
        fi
        if [[ ! -s "$dir/diffusion/run.json" ]]; then
            on_gpu "$py" -u pipeline.py run --proposals "$dir/proposals.csv" \
                --checkpoint checkpoint/diffusion/best.pt --output "$dir/diffusion" \
                --steps 200 --record-every 40 --device cuda --mode no_intervention
        fi
        if [[ ! -s "$dir/correction-pairs/manifest.json" ]]; then
            printf '%s Scoring matched frames from wave %s\n' "$(date -Is)" "$wave"
            CUDA_VISIBLE_DEVICES= "$props" -u correction_data.py --run "$dir/diffusion" \
                --train-csv ../mp_20/train.csv --exclude-csv ../mp_20/val.csv ../mp_20/test.csv \
                --predictor study_properties:feedback --symprec .2 --energy-tolerance .1 \
                --gap-tolerance .3 --every 40 --output "$dir/correction-pairs"
        fi
        source="$dir/correction-pairs/trajectory.jsonl"
        extra+=("$source")
        accepted=$((accepted + $(wc -l < "$source")))
        printf '%s Eligible new samples: %d/6000\n' "$(date -Is)" "$accepted"
    done
    "$py" experiments/stage2_scale_data.py subset --original "$original" \
        --extra "${extra[@]}" --count 9000 --output "$dataset"
fi
if [[ ! -s "$dataset" ]]; then
    "$py" experiments/stage2_scale_data.py subset --original "$original" \
        --count 1000 --output "$dataset"
fi

if [[ ! -s "$output/adapter_model.safetensors" || ! -s "$output/adapter_config.json" ]]; then
    resume=()
    if [[ -d "$output" ]]; then
        while IFS= read -r checkpoint; do
            if [[ -s "$checkpoint/optimizer.pt" && -s "$checkpoint/scheduler.pt" &&
                  -s "$checkpoint/trainer_state.json" && -s "$checkpoint/adapter_model.safetensors" ]]; then
                resume=(--resume-from-checkpoint "$checkpoint")
                break
            fi
        done < <(find "$output" -maxdepth 1 -type d -name 'checkpoint-*' | sort -Vr)
    fi
    on_gpu "$py" -u llm.py train-correction --model "$model" --adapter checkpoint/llama-3.1-8b \
        --nf4 --csv "$dataset" --output "$output" --cuda-memory-limit-mib 13824 \
        --max-length 3072 --epochs 2 --grad-accum 8 --lr .00005 --warmup-steps 40 \
        --save-steps 100 "${resume[@]}"
fi
"$py" - "$output" "$((scale / 2))" <<'PY'
import json
from pathlib import Path
import sys

from safetensors import safe_open

output = Path(sys.argv[1])
steps = int(sys.argv[2])
state = json.loads((output / f"checkpoint-{steps}/trainer_state.json").read_text())
assert state["global_step"] == steps and state["epoch"] == 2.0, state
with safe_open(output / "adapter_model.safetensors", framework="np") as adapter:
    assert adapter.keys(), output
print(f"Verified final adapter at {output} after {steps} updates")
PY
