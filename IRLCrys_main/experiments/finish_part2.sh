#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
root="$PWD/runs/llama31-8b-part2"
group="$PWD/runs/llama31-8b-part1/group_01"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export IRLCRYS_PROPERTY_DIR="$PWD/runs/llama31-8b-part0/properties"
wait_for() {
    local task=$1 artifact=$2
    until [[ -s "$artifact" ]]; do
        if ! systemctl --user is-active --quiet "irlcrys-part2-$task"; then
            [[ -s "$artifact" ]] && return 0
            echo "Task $task stopped without $artifact"
            return 1
        fi
        sleep 25
    done
}
score() {
    local name=$1 task
    [[ ! -s "$root/report/$name/contrasts.csv" ]] || return 0
    shift
    for task in "$@"; do wait_for "$task" "$root/$task/results.csv"; done
    local -a methods=()
    case "$name" in
        feedback) methods=("A0 diffusion=$group/diffusion/results.csv" "A1 scheduled=$root/scheduled-direct/results.csv"
            "A2 feedback direct=$root/feedback-direct/results.csv" "A3 prime structured=$root/structured-three/results.csv"
            "Full four opportunities=$group/full/results.csv") ;;
        data) methods=("Synthetic 3000=$root/synthetic-3000/results.csv" "Real 3000=$group/full/results.csv") ;;
        scale) methods=("Real 1000=$root/trajectory-1000/results.csv" "Real 3000=$group/full/results.csv"
            "Real 9000=$root/trajectory-9000/results.csv") ;;
        cross) methods=("Llama 3.1 8B=$group/full/results.csv" "Qwen3.5-9B=$root/qwen35/results.csv"
            "Qwen3.8-27B=$root/qwen38/results.csv") ;;
    esac
    local -a args=()
    local entry
    for entry in "${methods[@]}"; do args+=(--method "$entry"); done
    "$py" -u experiments/evaluate_study.py --properties --references ../mp_20/test.csv \
        --proposals "$group/raw/proposals.csv" --output "$root/report/$name" --caption "Part 2 - $name" "${args[@]}"
    "$py" experiments/part2_report.py "$root/report/$name" "$name"
}
score feedback scheduled-direct feedback-direct structured-three &
jobs=("$!")
score data synthetic-3000 &
jobs+=("$!")
score scale trajectory-1000 trajectory-9000 &
jobs+=("$!")
score cross qwen35 qwen38 &
jobs+=("$!")
(
    [[ ! -s "$root/same-state/contrasts.csv" ]] || exit 0
    wait_for same-state "$root/same-state/screening.json"
    "$py" experiments/part2_report.py "$root/same-state" same-state
) &
jobs+=("$!")
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
printf '%s Part 2 inference comparisons and reports complete\n' "$(date -Is)"
