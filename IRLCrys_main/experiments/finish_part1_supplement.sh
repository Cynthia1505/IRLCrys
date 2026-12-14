#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
root="$PWD/runs/llama31-8b-part1"
supp="$root/supplement"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export IRLCRYS_PROPERTY_DIR="$PWD/runs/llama31-8b-part0/properties"

wait_for() {
    local unit=$1 artifact=$2
    while [[ ! -s "$artifact" ]]; do
        if ! systemctl --user is-active --quiet "$unit"; then
            [[ -s "$artifact" ]] && return 0
            printf '%s %s stopped before producing %s\n' "$(date -Is)" "$unit" "$artifact" >&2
            return 1
        fi
        sleep 15
    done
}
mechanism() {
    wait_for irlcrys-part1-mechanism-paired "$supp/mechanism/events.json"
    "$py" -u experiments/part1_supplement_report.py mechanism "$root"
    printf '%s Mechanism and case analysis complete\n' "$(date -Is)"
}
seeds() {
    for n in 3456 4567; do
        wait_for "irlcrys-part1-seed-$n" "$supp/seed_$n/paired/paired-differences.csv"
    done
    "$py" -u experiments/part1_supplement_report.py seeds "$root"
    printf '%s Seed comparison complete\n' "$(date -Is)"
}
mechanism > "$supp/mechanism-score.log" 2>&1 &
mechanism_pid=$!
seeds > "$supp/seed-comparison.log" 2>&1 &
seed_pid=$!
status=0
wait "$mechanism_pid" || status=1
wait "$seed_pid" || status=1
(( status == 0 ))
for path in sensitivity.png retention-rescue.png seed-paired.csv mechanism/mechanism.png mechanism/case-trajectories.png; do
    test -s "$supp/$path"
done
printf '%s Part 1 supplemental experiments and analyses complete\n' "$(date -Is)"
