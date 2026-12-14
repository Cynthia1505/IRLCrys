#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
part3="$PWD/runs/llama31-8b-part3"
root="$part3/remaining"
shared="$part3/shared-300"
part0="$PWD/runs/llama31-8b-part0"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 IRLCRYS_PROPERTY_DIR="$part0/properties" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

wait_for() {
    local task=$1
    until [[ -s "$root/$task/complete" ]]; do
        if ! systemctl --user is-active --quiet "irlcrys-part3-$task"; then
            [[ -s "$root/$task/complete" ]] && return
            printf '%s %s stopped without completing; see logs/%s.log\n' "$(date -Is)" "$task" "$task" >&2
            return 1
        fi
        sleep 20
    done
}

budget() {
    for task in budget-1 budget-2 resample-1 resample-2 resample-3; do wait_for "$task"; done
    "$py" -u experiments/part3_remaining_report.py choose "$root" --policy "$part0/frozen-policy.json"
    methods=(--method "Budget 0=$shared/diffusion/results.csv" --method "Budget 1=$root/budget-1/refine/results.csv"
             --method "Budget 2=$root/budget-2/refine/results.csv" --method "Budget 3=$shared/full/results.csv"
             --method "Scheduled direct=$shared/scheduled-direct/results.csv" --method "Feedback direct=$shared/feedback-direct/results.csv")
    for k in 1 2 3 4; do methods+=(--method "Resample $k=$root/select-$k.csv"); done
    "$py" -u experiments/evaluate_study.py --properties --profile --references ../mp_20/test.csv \
        --proposals "$shared/raw/proposals.csv" --output "$root/budget-scores" --caption "Part 3 budget comparison" "${methods[@]}"
    "$py" -u experiments/part3_remaining_report.py budget "$root"
    printf '%s Budget and resampling reports complete\n' "$(date -Is)"
}

latency() {
    wait_for latency
    "$py" -u experiments/part3_remaining_report.py latency "$root"
    for round in 1 2 3; do
        path="$root/latency/round-$round"
        "$py" -u experiments/evaluate_study.py --properties --profile --references ../mp_20/test.csv \
            --proposals "$path/raw/proposals.csv" --output "$path/scores" --caption "Part 3 latency round $round" \
            --method "Diffusion=$path/diffusion/results.csv" --method "Flow=$path/flow.csv" --method "Full=$path/full/results.csv"
    done
    printf '%s Three-round latency report complete\n' "$(date -Is)"
}

cross() {
    for task in cross-llama cross-qwen35 cross-qwen38; do wait_for "$task"; done
    for task in cross-qwen35 cross-qwen38; do cmp "$root/cross-llama/proposals.csv" "$root/$task/proposals.csv"; done
    "$py" -u experiments/evaluate_study.py --properties --profile --references ../mp_20/test.csv \
        --proposals "$root/cross-llama/proposals.csv" --output "$root/cross-scores" --caption "Part 3 cross-model timing" \
        --method "Llama 3.1 8B=$root/cross-llama/refine/results.csv" \
        --method "Qwen3.5-9B=$root/cross-qwen35/refine/results.csv" --method "Qwen3.8-27B=$root/cross-qwen38/refine/results.csv"
    "$py" -u experiments/part3_remaining_report.py cross "$root"
    printf '%s Cross-model timing report complete\n' "$(date -Is)"
}

if [[ ${1:-} == budget ]]; then
    budget >> "$root/logs/budget-report.log" 2>&1
    exit
fi

budget > "$root/logs/budget-report.log" 2>&1 &
jobs=("$!")
latency > "$root/logs/latency-report.log" 2>&1 &
jobs+=("$!")
cross > "$root/logs/cross-report.log" 2>&1 &
jobs+=("$!")
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
printf '%s Part 3 remaining experiments complete\n' "$(date -Is)"
