#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
root="$PWD/runs/llama31-8b-part3"
run="$root/shared-300"
preflight="$root/preflight/cuda"
formal="$conditions/conditions_01.csv"
mkdir -p "$run/logs" "$run/attempts"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec 8>"$run/.controller.lock"
flock -n 8

while [[ ! -s "$preflight/report/costs.csv" ]]; do
    systemctl --user is-active --quiet irlcrys-part3-preflight-cuda || {
        echo "CUDA preflight stopped before writing its report"
        exit 1
    }
    sleep 10
done
"$py" - "$root" "$run" "$formal" "$part0" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

from crystal import read_rows, write_rows

root, run, formal, part0 = map(Path, sys.argv[1:])
protocol = json.loads((root / "timing-cohorts.json").read_text())
rows = read_rows(formal)
if sha256(formal.read_bytes()).hexdigest() != protocol["group_01_sha256"] or len(rows) != 300:
    raise ValueError("Expected frozen group_01 with 300 targets")
warmup = [row for row in read_rows(part0 / "raw/proposals.csv") if row["cif"]][:5]
keys = {row["target_id"] for row in warmup}
conditions = [row for row in read_rows(part0 / "conditions.csv") if row["material_id"] in keys]
if len(conditions) != 5 or any(row["material_id"] in keys for row in rows):
    raise ValueError("Warm-up requires five separate validation targets")
write_rows(run / "warmup-proposals.csv", warmup, warmup[0].keys())
write_rows(run / "warmup-conditions.csv", conditions, conditions[0].keys())
print("Verified frozen 300-target cohort and five independent warm-up targets", flush=True)
PY

owner_cgroup=$(cat "/proc/$$/cgroup")
external_pids() {
    local uuid=$1 device pid processes
    processes=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits) || return 1
    while IFS=, read -r device pid; do
        [[ $device == "$uuid" ]] || continue
        pid=${pid//[[:space:]]/}
        [[ -n $pid ]] || continue
        if [[ $(cat "/proc/$pid/cgroup" 2>/dev/null || true) != "$owner_cgroup" ]]; then
            printf '%s\n' "$pid"
        fi
    done <<< "$processes"
}

measure() {
    local phase=$1 attempt log foreign monitor status
    shift
    [[ ! -s "$run/$phase/.accepted" ]] || return 0
    if [[ -s "$run/$phase/.mixed" ]]; then
        printf '%s Retaining %s results with separately reported GPU load\n' "$(date -Is)" "$phase"
        return 0
    fi
    while :; do
        foreign=$(external_pids "$gpu_uuid") || return 1
        if [[ -n $foreign && $phase != feedback-direct ]]; then
            [[ $phase != raw ]] || return 75
            printf '%s %s waiting for the same A40 to clear\n' "$(date -Is)" "$phase"
            sleep 60
            continue
        fi
        attempt=$(mktemp -d "$run/attempts/$phase.XXXXXX") || return 1
        cp "$run/device.csv" "$attempt/device.csv" || return 1
        log="$run/logs/$phase.log"
        printf '%s %s started on GPU %s\n' "$(date -Is)" "$phase" "$gpu"
        (
            while [[ ! -f "$attempt/stopped" ]]; do
                foreign=$(external_pids "$gpu_uuid") || { touch "$attempt/telemetry-error"; exit 1; }
                if [[ -n $foreign ]]; then printf '%s %s\n' "$(date -Is)" "$foreign" >> "$attempt/foreign-pids.log"; fi
                nvidia-smi -i "$gpu_uuid" --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,power.draw,power.limit,clocks.current.sm,temperature.gpu,pstate \
                    --format=csv,noheader,nounits >> "$attempt/gpu-telemetry.csv" || { touch "$attempt/telemetry-error"; exit 1; }
                sleep 10
            done
        ) &
        monitor=$!
        status=0
        "$@" "$attempt" >> "$log" 2>&1 || status=$?
        touch "$attempt/stopped"
        wait "$monitor" || touch "$attempt/telemetry-error"
        foreign=$(external_pids "$gpu_uuid") || touch "$attempt/telemetry-error"
        if [[ -n $foreign ]]; then printf '%s %s\n' "$(date -Is)" "$foreign" >> "$attempt/foreign-pids.log"; fi
        if [[ $phase == feedback-direct && $status == 0 && -s "$attempt/foreign-pids.log" && ! -e "$attempt/telemetry-error" ]]; then
            "$py" experiments/part3_mixed_timing.py "$attempt" >> "$log" 2>&1 || return 1
            printf '%s\n' "$gpu_uuid" > "$attempt/output/.mixed" || return 1
            mv -T "$attempt/output" "$run/$phase" || return 1
            printf '%s %s completed with observed shared load; kept timing breakdown and results\n' "$(date -Is)" "$phase"
            return 0
        fi
        if [[ -s "$attempt/foreign-pids.log" || -e "$attempt/telemetry-error" ]]; then
            printf '%s %s timing excluded due to GPU contention or missing telemetry; kept %s\n' "$(date -Is)" "$phase" "$attempt"
            if [[ $phase == raw ]]; then return 75; fi
            sleep 20
            continue
        fi
        if (( status != 0 )); then
            printf '%s %s failed (exit %s); see %s\n' "$(date -Is)" "$phase" "$status" "$log" >&2
            return "$status"
        fi
        printf '%s\n' "$gpu_uuid" > "$attempt/output/.accepted" || return 1
        mv -T "$attempt/output" "$run/$phase" || return 1
        printf '%s %s timing accepted; telemetry in %s\n' "$(date -Is)" "$phase" "$attempt"
        return
    done
}

sample_raw() {
    local attempt=$1
    "$py" -u experiments/sample_stage1.py --conditions "$formal" --output "$attempt/output" \
        --model "$model" --adapter "$stage1" --nf4 --samples 1 --seed 2345 --batch-size 16 --profile \
        --warmup-conditions "$run/warmup-conditions.csv"
}

diffuse() {
    local mode=$1 attempt=$2
    local -a intervention=() check_steps
    if [[ $mode != no_intervention ]]; then
        check_steps=(40 80 120)
        if [[ $mode == feedback_structured ]]; then check_steps=("${policy[@]:15}"); fi
        intervention=(--model "$model" --correction-adapter "$correction" --nf4 --predictor "${policy[4]}"
            --max-interventions "${policy[5]}" --correction-max-tokens "${policy[6]}"
            --symprec "${policy[7]}" --angle-tolerance "${policy[8]}"
            --energy-trigger "${policy[9]}" --energy-tolerance "${policy[10]}"
            --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}"
            --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps "${check_steps[@]}")
    fi
    "$py" -u pipeline.py run --proposals "$run/raw/proposals.csv" --checkpoint "$diffusion" \
        --output "$attempt/output" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
        --mode "$mode" --profile --warmup-proposals "$run/warmup-proposals.csv" "${intervention[@]}"
}

run_flow() {
    local attempt=$1
    mkdir -p "$attempt/output"
    "$py" -u ../REflowllm/geometry.py refine --csv "$run/raw/proposals.csv" --checkpoint "$flow" \
        --output "$attempt/output/results.csv" --device cuda --steps "$steps" --seed "$seed" --profile \
        --warmup-proposals "$run/warmup-proposals.csv"
}

measure_all() {
    local pinned
    if [[ -s "$run/raw/.accepted" ]]; then
        pinned=$(cat "$run/raw/.accepted") || return 1
        [[ $gpu_uuid == "$pinned" ]] || return 75
    fi
    printf '%s\n' "$gpu_uuid" > "$run/gpu.uuid" || return 1
    export CUDA_VISIBLE_DEVICES="$gpu"
    nvidia-smi -i "$gpu_uuid" --query-gpu=index,uuid,name,driver_version,memory.total,power.limit,clocks.current.sm --format=csv > "$run/device.csv" || return 1
    printf '%s Acquired project GPU lock on GPU %s (%s)\n' "$(date -Is)" "$gpu" "$gpu_uuid"
    measure raw sample_raw || return "$?"
    measure diffusion diffuse no_intervention || return "$?"
    measure flow run_flow || return "$?"
    measure full diffuse feedback_structured || return "$?"
    measure scheduled-direct diffuse scheduled_direct || return "$?"
    measure feedback-direct diffuse feedback_direct || return "$?"
}

if [[ ! -s "$run/feedback-direct/.accepted" && ! -s "$run/feedback-direct/.mixed" ]]; then
    minimum=40000
    if [[ -s "$run/raw/.accepted" && -s "$run/diffusion/.accepted" && -s "$run/flow/.accepted" ]] &&
       [[ -s "$run/full/.accepted" || -s "$run/full/.mixed" ]] &&
       [[ -s "$run/scheduled-direct/.accepted" || -s "$run/scheduled-direct/.mixed" ]]; then
        minimum=17000
        printf '%s Waiting for feedback-direct resources on the same A40 (shared load allowed)\n' "$(date -Is)"
    else
        printf '%s Waiting for an idle A40 on any of GPUs 0–3\n' "$(date -Is)"
    fi
    while :; do
        acquired=0
        while IFS=, read -r gpu gpu_uuid name free; do
            gpu=${gpu//[[:space:]]/}
            gpu_uuid=${gpu_uuid//[[:space:]]/}
            free=${free//[[:space:]]/}
            [[ $name == *A40* ]] && (( free >= minimum )) || continue
            pinned=$(cat "$run/raw/.accepted" 2>/dev/null || true)
            [[ -z $pinned || $pinned == "$gpu_uuid" ]] || continue
            foreign=$(external_pids "$gpu_uuid") || continue
            [[ -z $foreign || $minimum == 17000 ]] || continue
            exec 9>"checkpoint/.gpu-locks/$gpu"
            if ! flock -n 9; then exec 9>&-; continue; fi
            if ! foreign=$(external_pids "$gpu_uuid") || [[ -n $foreign && $minimum != 17000 ]]; then exec 9>&-; continue; fi
            if measure_all; then
                exec 9>&-
                acquired=1
                break
            else
                status=$?
                exec 9>&-
                if (( status != 75 )); then exit "$status"; fi
                printf '%s Returning to the four-GPU queue before accepting any Raw timing\n' "$(date -Is)"
            fi
        done < <(nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv,noheader,nounits)
        (( acquired )) && break
        sleep 15
    done
fi

args=()
timings=()
for method in diffusion flow full scheduled-direct feedback-direct; do
    case "$method" in
        diffusion) label=REcrysllmgen ;;
        flow) label=REflowllm ;;
        full) label=IRLCrys ;;
        scheduled-direct) label="Scheduled direct" ;;
        feedback-direct) label="Feedback direct" ;;
    esac
    manifest="$run/$method/timing.json"
    [[ $method != flow ]] || manifest="$run/$method/results.timing.json"
    args+=(--method "$label=$run/$method/results.csv")
    timings+=(--method "$label" "$run/$method/results.csv" "$manifest")
done
CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --profile --properties --references ../mp_20/test.csv \
    --proposals "$run/raw/proposals.csv" --output "$run/scores" --caption "Part 3 shared timing cohort" "${args[@]}" >> "$run/logs/scoring.log" 2>&1
"$py" experiments/part3_timing_report.py --proposals "$run/raw/proposals.csv" --raw-timing "$run/raw/timing.json" \
    --scores "$run/scores/candidates.csv" --output "$run/report" --plot "${timings[@]}"
printf '%s Shared 300-target timing experiment complete\n' "$(date -Is)"
