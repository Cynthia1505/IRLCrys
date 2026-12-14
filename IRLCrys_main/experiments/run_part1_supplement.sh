#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
supp="$root/supplement"
mkdir -p "$supp"
case "$1" in
    mechanism)
        exec 8>"$supp/.mechanism.lock"
        flock -n 8
        gpu_run 5500 "$py" -u experiments/part1_mechanism.py "$root/group_01" "$supp/mechanism"
        ;;
    seed)
        gen=$2
        [[ $gen == 3456 || $gen == 4567 ]]
        exec 8>"$supp/.seed-$gen.lock"
        flock -n 8
        dest="$supp/seed_$gen"
        run_task raw 01 "$gen" "$dest"
        jobs=()
        for method in diffusion flow full; do
            run_task "$method" 01 "$gen" "$dest" &
            jobs+=("$!")
        done
        wait_jobs "${jobs[@]}"
        CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --properties --references ../mp_20/test.csv \
            --proposals "$dest/raw/proposals.csv" --output "$dest/evaluation" --caption "Group 01 - seed $gen" \
            --method "REcrysllmgen=$dest/diffusion/results.csv" --method "REflowllm=$dest/flow.csv" \
            --method "IRLCrys=$dest/full/results.csv" >> "$dest/logs/score.log" 2>&1
        "$py" experiments/part1_report.py "$dest/paired" "$dest/evaluation/candidates.csv"
        ;;
esac
