#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
part1="$root"
root="$PWD/runs/llama31-8b-part3"
shared="$root/shared-300"
formal="$conditions/conditions_01.csv"
export IRLCRYS_GPU_NO_SHARED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
task=${1:?Specify a task}
mkdir -p "$root/remaining/logs"
dest="$root/remaining/$task"
mkdir -p "$dest"
if [[ ${2:-} != assigned ]]; then
    exec 8>"$dest/.scheduler.lock"
    flock -n 8
    if [[ -f "$dest/complete" ]]; then exit 0; fi
    printf '%s %s queued across GPUs 0–3\n' "$(date -Is)" "$task"
    min=17000
    case "$task" in
        cross-qwen35) min=32000 ;;
        cross-qwen38) min=38000 ;;
        latency|resample-2|resample-3)
            if [[ $task == latency ]]; then
                printf '%s Latency prefers exclusive GPUs and allows shared GPUs with at least 22000 MiB free\n' "$(date -Is)"
            else
                printf '%s %s allows shared GPUs with at least 17000 MiB free\n' "$(date -Is)" "$task"
            fi
            while :; do
                for preference in exclusive shared; do
                    min=22000
                    if [[ $task != latency ]]; then min=17000; fi
                    if [[ $preference == exclusive ]]; then min=40000; fi
                    while IFS=, read -r gpu free; do
                        gpu=${gpu//[[:space:]]/}
                        free=${free//[[:space:]]/}
                        (( free >= min )) || continue
                        if (
                            if ! flock -n 9; then
                                [[ $preference == shared ]] || exit 75
                                exec 9>"checkpoint/.gpu-locks/$gpu-part1-extra"
                                flock -n 9 || exit 75
                            fi
                            available=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || exit 75
                            (( available >= min )) || exit 75
                            if [[ $preference == exclusive ]]; then
                                apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || exit 75
                                [[ -z $apps ]] || exit 75
                            fi
                            printf '%s %s selected GPU %s (%s MiB free, %s scheduling pass)\n' "$(date -Is)" "$task" "$gpu" "$available" "$preference"
                            export CUDA_VISIBLE_DEVICES="$gpu"
                            exec bash "$PWD/experiments/run_part3_remaining.sh" "$task" assigned
                        ) 9>"checkpoint/.gpu-locks/$gpu"; then
                            exit 0
                        else
                            code=$?
                            (( code == 75 )) || exit "$code"
                        fi
                    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
                done
                sleep 15
            done ;;
        budget-1|budget-2|resample-1|cross-llama) ;;
        *) exit 2 ;;
    esac
    gpu_run "$min" bash "$PWD/experiments/run_part3_remaining.sh" "$task" assigned
    exit 0
fi

gpu=$CUDA_VISIBLE_DEVICES
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,driver_version,power.limit,clocks.current.sm --format=csv > "$dest/device.csv"
printf '%s %s started on GPU %s\n' "$(date -Is)" "$task" "$gpu"
owner_cgroup=$(cat "/proc/$$/cgroup")
watch_gpu() {
    local pid mib owned processes sampled_at foreign
    while :; do
        nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,power.draw,clocks.current.sm,utilization.gpu --format=csv,noheader,nounits >> "$dest/telemetry.csv"
        owned=0
        foreign=0
        sampled_at=$(date -Is)
        if ! processes=$(nvidia-smi -i "$gpu" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits); then
            printf '%s,unknown\n' "$sampled_at" >> "$dest/gpu-load.csv"
            sleep 10
            continue
        fi
        while IFS=, read -r pid mib; do
            [[ $pid =~ ^[0-9]+$ ]] || continue
            if [[ $(cat "/proc/$pid/cgroup" 2>/dev/null || true) != "$owner_cgroup" ]]; then
                foreign=$((foreign + 1))
                printf '%s %s\n' "$sampled_at" "$pid" >> "$dest/foreign-pids.log"
            else
                mib=${mib//[[:space:]]/}
                if [[ $mib =~ ^[0-9]+$ ]]; then owned=$((owned + mib)); fi
            fi
        done <<< "$processes"
        printf '%s,%s\n' "$sampled_at" "$owned" >> "$dest/owned-gpu-memory.csv"
        printf '%s,%s\n' "$sampled_at" "$foreign" >> "$dest/gpu-load.csv"
        sleep 10
    done
}
watch_gpu &
watch=$!
trap 'kill "$watch" 2>/dev/null || true; wait "$watch" 2>/dev/null || true' EXIT

sample_raw() {
    "$py" -u experiments/sample_stage1.py --conditions "$1" --output "$2" --seed "$3" --batch-size "$4" \
        --model "$model" --adapter "$stage1" --nf4 --samples 1 --profile --warmup-conditions "$shared/warmup-conditions.csv"
}

refine() {
    local raw=$1 out=$2 cap=$3
    local mode=feedback_structured
    local -a extra=() nf4=(--nf4)
    if [[ $cap == 0 ]]; then
        mode=no_intervention
    else
        if [[ $task == cross-qwen38 ]]; then nf4=(); fi
        extra=(--model "$model" --correction-adapter "$correction" "${nf4[@]}" --predictor "${policy[4]}"
            --max-interventions "$cap" --correction-max-tokens "${policy[6]}" --symprec "${policy[7]}"
            --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" --energy-tolerance "${policy[10]}"
            --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}" --energy-min-gain "${policy[13]}"
            --gap-min-gain "${policy[14]}" --check-steps "${policy[@]:15}")
    fi
    "$py" -u pipeline.py run --proposals "$raw" --output "$out" --checkpoint "$diffusion" \
        --device cuda --steps "$steps" --record-every 40 --seed "$seed" --mode "$mode" --profile \
        --warmup-proposals "$shared/warmup-proposals.csv" "${extra[@]}"
}

case "$task" in
    budget-1|budget-2)
        refine "$shared/raw/proposals.csv" "$dest/refine" "${task#budget-}"
        ;;
    resample-1|resample-2|resample-3)
        slot=${task#resample-}
        sample_raw "$formal" "$dest/raw" "$((12001 * slot))" 16
        "$py" - "$dest/raw/proposals.csv" "$dest/proposals.csv" "$slot" <<'PY'
from pathlib import Path
import sys
from crystal import read_rows, write_rows

source, target = map(Path, sys.argv[1:3])
rows = [dict(row,sample_id=sys.argv[3]) for row in read_rows(source)]
if len(rows) != 300 or len({r["target_id"] for r in rows}) != 300:
    raise ValueError("Expected 300 independent Raw proposals")
write_rows(target, rows, rows[0].keys())
PY
        refine "$dest/proposals.csv" "$dest/refine" 0
        ;;
    latency)
        for round in 1 2 3; do
            location="$dest/round-$round"
            mkdir -p "$location"
            started=$(date -Is)
            sample_raw "$root/latency-conditions-50.csv" "$location/raw" 2345 1
            proposals="$location/raw/proposals.csv"
            cmp "$dest/round-1/raw/proposals.csv" "$proposals"
            refine "$proposals" "$location/diffusion" 0
            "$py" -u ../REflowllm/geometry.py refine --csv "$proposals" --checkpoint "$flow" --output "$location/flow.csv" \
                --device cuda --steps "$steps" --seed "$seed" --profile --warmup-proposals "$shared/warmup-proposals.csv"
            refine "$proposals" "$location/full" 3
            printf '%s,%s,%s\n' "$round" "$started" "$(date -Is)" >> "$dest/round-windows.csv"
            printf '%s Finished latency round %s\n' "$(date -Is)" "$round"
        done
        ;;
    cross-llama|cross-qwen35|cross-qwen38)
        "$py" - "$part1/group_01/raw/proposals.csv" "$root/latency-conditions-50.csv" "$dest/proposals.csv" <<'PY'
from pathlib import Path
import sys
from crystal import read_rows, write_rows

archive, conditions, output = map(Path, sys.argv[1:])
ids = {r["material_id"] for r in read_rows(conditions)}
rows = [r for r in read_rows(archive) if r["target_id"] in ids]
if len(rows) != 50 or {r["target_id"] for r in rows} != ids:
    raise ValueError("Cross-model cohort differs from the frozen 50 targets")
write_rows(output, rows, rows[0].keys())
PY
        if [[ $task == cross-qwen35 ]]; then
            model=/mnt/raid_storage/wx/modelscope/Qwen/Qwen3.5-9B
            correction="$PWD/checkpoint/qwen3.5-9b-stage2/trajectory-3000-adapter"
        elif [[ $task == cross-qwen38 ]]; then
            model=/mnt/raid_storage/wx/modelscope/greghavens/Qwen3.8-27B-bnb-4bit
            correction="$PWD/checkpoint/qwen3.8-27b-stage2/trajectory-3000-adapter"
        fi
        if [[ $task != cross-llama ]]; then
            export IRLCRYS_LLM_WORKER_PY="$HOME/.conda/envs/irlcrys-qwen-cu128/bin/python"
        fi
        refine "$dest/proposals.csv" "$dest/refine" 3
        ;;
esac
printf '%s\n' "$(date -Is)" > "$dest/complete"
printf '%s %s measurements complete\n' "$(date -Is)" "$task"
