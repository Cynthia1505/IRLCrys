#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
part1="$root"
root="$PWD/runs/llama31-8b-part2"
run_raw="$part1/group_01/raw/proposals.csv"
mkdir -p "$root/logs"
export TOKENIZERS_PARALLELISM=false
test -s "$run_raw"
runner=$py
common_checks=("${policy[@]:15}")
mode=feedback_structured
nf4=(--nf4)
minimum=13000
predictor=${policy[4]}
case "$1" in
    same-state)
        exec 8>"$root/.$1.scheduler.lock"
        flock -n 8
        [[ ! -s "$root/$1/screening.json" ]] || exit 0
        printf '%s %s queued on GPUs 0–3\n' "$(date -Is)" "$1"
        gpu_run 13000 "$runner" -u experiments/part2_same_state.py "$root/$1" "$part1/group_01" "$part0/frozen-policy.json"
        exit
        ;;
    scheduled-direct) mode=scheduled_direct; common_checks=(40 80 120) ;;
    feedback-direct) mode=feedback_direct; common_checks=(40 80 120) ;;
    structured-three) common_checks=(40 80 120) ;;
    synthetic-3000) correction="$PWD/checkpoint/llama-3.1-8b-stage2/synthetic-adapter" ;;
    trajectory-1000|trajectory-9000) correction="$PWD/checkpoint/llama-3.1-8b-stage2/$1-adapter" ;;
    qwen35|qwen38)
        export IRLCRYS_GPU_NO_SHARED=1
        export IRLCRYS_LLM_WORKER_PY="$HOME/.conda/envs/irlcrys-qwen-cu128/bin/python"
        if [[ $1 == qwen35 ]]; then
            model=/mnt/raid_storage/wx/modelscope/Qwen/Qwen3.5-9B
            correction="$PWD/checkpoint/qwen3.5-9b-stage2/trajectory-3000-adapter"
            minimum=32000
        else
            model=/mnt/raid_storage/wx/modelscope/greghavens/Qwen3.8-27B-bnb-4bit
            correction="$PWD/checkpoint/qwen3.8-27b-stage2/trajectory-3000-adapter"
            nf4=()
            minimum=38000
        fi
        ;;
    *) exit 2 ;;
esac
test -s "$correction/adapter_model.safetensors"
exec 8>"$root/.$1.scheduler.lock"
flock -n 8
if [[ -s "$root/$1/run.json" ]]; then exit 0; fi
printf '%s %s queued on GPUs 0–3 (minimum %s MiB)\n' "$(date -Is)" "$1" "$minimum"
gpu_run "$minimum" "$runner" -u pipeline.py run --proposals "$run_raw" --checkpoint "$diffusion" \
    --output "$root/$1" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
    --mode "$mode" --model "$model" --correction-adapter "$correction" "${nf4[@]}" \
    --predictor "$predictor" --max-interventions "${policy[5]}" --correction-max-tokens "${policy[6]}" \
    --symprec "${policy[7]}" --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" \
    --energy-tolerance "${policy[10]}" --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}" \
    --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps "${common_checks[@]}"
