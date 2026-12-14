#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="$HOME/.conda/envs/crysllm/bin/python"
props="$HOME/.conda/envs/irlcrys-properties/bin/python"
model=/mnt/raid_storage/wx/modelscope/LLM-Research/Meta-Llama-3.1-8B-Instruct
adapter=checkpoint/llama-3.1-8b
diffusion=checkpoint/diffusion/best.pt
flow="$PWD/checkpoint/flowllm/llama-3.1-8b/best.pt"
run="$PWD/runs/llama31-8b-study"
export IRLCRYS_PROPERTY_DIR="$run/properties"
if [[ ! -s "$flow" || ! -s "$(dirname "$flow")/complete" ]]; then
    printf 'Missing completed Flow checkpoint: %s\n' "$flow" >&2
    exit 1
fi
mkdir -p "$run"/{training,validation,test}

gpu_run() {
    local gpu free status
    while :; do
        while IFS=',' read -r gpu free; do
            gpu=${gpu//[[:space:]]/}
            free=${free//[[:space:]]/}
            if (( free < 14500 )); then continue; fi
            # Yield the paired cards when both Qwen adapters are ready for Scout.
            if [[ $gpu == 2 || $gpu == 3 ]]; then
                if systemctl --user is-active --quiet irlcrys-stage1-llama4-scout &&
                   [[ -s checkpoint/qwen3.5-9b/adapter_model.safetensors &&
                      -s checkpoint/qwen3.8-27b/adapter_model.safetensors ]]; then
                    continue
                fi
            fi
            if [[ $gpu == 2 ]] && systemctl --user is-active --quiet irlcrys-stage1-qwen35-9b; then
                CUDA_VISIBLE_DEVICES="$gpu" "$@"
                return
            fi
            if (
                exec 9>"checkpoint/.gpu-locks/$gpu"
                flock -n 9 || exit 75
                CUDA_VISIBLE_DEVICES="$gpu" "$@"
            ); then
                return 0
            else
                status=$?
                if (( status != 75 )); then return "$status"; fi
            fi
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
        printf '%s Waiting for sufficient study GPU memory\n' "$(date -Is)"
        sleep 30
    done
}

sample_cohort() {
    local split=$1 source=$2 count=$3 samples=$4 seed=$5
    local path="$run/$split"
    "$py" experiments/sample_stage1.py --cohort-source "$source" --count "$count"         --seed "$seed" --conditions "$path/conditions.csv"
    if [[ ! -s "$path/proposals.csv" ]]; then
        gpu_run "$py" -u experiments/sample_stage1.py --conditions "$path/conditions.csv"             --output "$path" --model "$model" --adapter "$adapter" --samples "$samples"             --seed "$seed" --batch-size 16
    fi
}

refine() {
    local split=$1 name=$2 mode=$3 correction=${4:-}
    local location="$run/$split"
    if [[ -d "$location/$name" ]]; then return; fi
    local -a args=(--proposals "$location/proposals.csv" --checkpoint "$diffusion"
                  --output "$location/$name" --steps 200 --record-every 40 --device cuda
                  --mode "$mode")
    if [[ -n $correction ]]; then
        args+=(--model "$model" --correction-adapter "$correction" --nf4
               --predictor study_properties:feedback --check-every 40
               --max-interventions 3 --symprec .2 --energy-tolerance .1 --gap-tolerance .3
               --correction-max-tokens 768)
    fi
    gpu_run "$props" -u pipeline.py run "${args[@]}"
}

score_split() {
    local split=$1 location="$run/$1"
    refine "$split" diffusion no_intervention
    if [[ ! -s "$location/flowllm.csv" ]]; then
        gpu_run "$py" -u ../REflowllm/geometry.py refine --csv "$location/proposals.csv"             --checkpoint "$flow" --output "$location/flowllm.csv" --device cuda --steps 200
    fi
    refine "$split" scheduled scheduled_direct "$run/training/synthetic-adapter"
    refine "$split" feedback feedback_direct "$run/training/synthetic-adapter"
    refine "$split" structured-synthetic feedback_structured "$run/training/synthetic-adapter"
    refine "$split" irlcrys feedback_structured "$run/training/trajectory-adapter"
    CUDA_VISIBLE_DEVICES= "$props" -u experiments/evaluate_study.py --properties         --proposals "$location/proposals.csv" --output "$location/evaluation" --caption "$split"         --method "REcrysllmgen=$location/diffusion/results.csv"         --method "REflowllm=$location/flowllm.csv"         --method "Scheduled direct=$location/scheduled/results.csv"         --method "Feedback direct=$location/feedback/results.csv"         --method "Structured (synthetic)=$location/structured-synthetic/results.csv"         --method "IRLCrys (trajectory)=$location/irlcrys/results.csv"
}

while [[ ! -s "$run/validation/proposals.csv" ]] &&
      systemctl --user is-active --quiet irlcrys-8b-validation-proposals; do sleep 10; done
sample_cohort validation ../mp_20/val.csv 100 5 1234
CUDA_VISIBLE_DEVICES= "$py" experiments/evaluate_study.py --proposals "$run/validation/proposals.csv"     --output "$run/validation/stage1" --caption "stage-one validation"
refine validation diffusion no_intervention
sample_cohort training ../mp_20/train.csv 600 2 4321
refine training diffusion no_intervention
if [[ ! -s "$run/validation/flowllm.csv" ]]; then
    gpu_run "$py" -u ../REflowllm/geometry.py refine --csv "$run/validation/proposals.csv"         --checkpoint "$flow" --output "$run/validation/flowllm.csv" --device cuda --steps 200
fi
CUDA_VISIBLE_DEVICES= "$py" experiments/evaluate_study.py --proposals "$run/validation/proposals.csv"     --output "$run/validation/baselines" --caption "validation baselines"     --method "REcrysllmgen=$run/validation/diffusion/results.csv"     --method "REflowllm=$run/validation/flowllm.csv"
until [[ -s "$IRLCRYS_PROPERTY_DIR/ready" && -s "$IRLCRYS_PROPERTY_DIR/chgnet_calibration.json" ]]; do
    printf '%s Waiting for verified property models and calibration\n' "$(date -Is)"
    sleep 60
done
if [[ ! -d "$run/training/correction-pairs" ]]; then
    CUDA_VISIBLE_DEVICES= "$props" -u correction_data.py         --run "$run/training/diffusion" --train-csv ../mp_20/train.csv --exclude-csv ../mp_20/val.csv ../mp_20/test.csv         --predictor study_properties:feedback --symprec .2 --energy-tolerance .1 --gap-tolerance .3         --every 40 --limit 3000 --output "$run/training/correction-pairs"
fi
for source in synthetic trajectory; do
    if [[ ! -s "$run/training/$source-adapter/adapter_model.safetensors" ]]; then
        gpu_run "$py" -u llm.py train-correction --model "$model" --adapter "$adapter" --nf4             --csv "$run/training/correction-pairs/$source.jsonl" --output "$run/training/$source-adapter"             --cuda-memory-limit-mib 13824 --max-length 3072 --epochs 2 --grad-accum 8             --lr .00005 --warmup-steps 40 --save-steps 100
    fi
done
score_split validation
sample_cohort test ../mp_20/test.csv 500 20 2345
score_split test
printf '%s Study finished\n' "$(date -Is)"
