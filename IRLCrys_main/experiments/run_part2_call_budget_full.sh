#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
group="$root/group_01"
archive="$group/raw/proposals.csv"
part2="$PWD/runs/llama31-8b-part2"
pilot="$part2/call-budget-pilot"
root="$part2/call-budget-300"
mkdir -p "$root/logs" "$root/remaining"
export IRLCRYS_GPU_NO_SHARED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec 8>"$root/.controller.lock"
flock -n 8
"$py" experiments/part2_call_budget_full.py prepare "$root" "$pilot" "$archive"
refine() {
    local cap=$1 dest="$root/remaining/cap-$1"
    [[ ! -s "$dest/run.json" ]] || return 0
    printf '%s Budget %s queued for remaining 250 targets on GPUs 0–3\n' "$(date -Is)" "$cap"
    gpu_run 17000 "$py" -u pipeline.py run --proposals "$root/remaining/raw.csv" --checkpoint "$diffusion" \
        --output "$dest" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
        --mode feedback_structured --model "$model" --correction-adapter "$correction" --nf4 \
        --predictor "${policy[4]}" --max-interventions "$cap" --correction-max-tokens "${policy[6]}" \
        --symprec "${policy[7]}" --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" \
        --energy-tolerance "${policy[10]}" --gap-trigger "${policy[11]}" \
        --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps 20 40 60 80 100 120 140 160 180
}
jobs=()
for cap in 3 6 9; do
    refine "$cap" >> "$root/logs/cap-$cap.log" 2>&1 &
    jobs+=("$!")
done
wait_jobs "${jobs[@]}"
while [[ ! -s "$pilot/cap-3/run.json" ]]; do
    systemctl --user is-active --quiet irlcrys-part2-call-budget-pilot-cap3 || {
        echo "Pilot cap 3 stopped without producing results"
        exit 1
    }
    sleep 15
done
"$py" experiments/part2_call_budget_full.py merge "$root" "$pilot" "$archive"
args=(--method "REcrysllmgen=$group/diffusion/results.csv")
for cap in 3 6 9; do args+=(--method "Cap $cap=$root/cap-$cap/results.csv"); done
CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --properties --references ../mp_20/test.csv \
    --proposals "$root/raw.csv" --output "$root/scores" --caption "300-target correction-budget comparison" \
    "${args[@]}" >> "$root/logs/scoring.log" 2>&1
"$py" experiments/part2_call_budget_pilot.py "$root"
printf '%s 300-target correction-budget comparison complete\n' "$(date -Is)"
