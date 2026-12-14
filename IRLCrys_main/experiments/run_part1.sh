#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
root="$PWD/runs/llama31-8b-part1"
part0="$PWD/runs/llama31-8b-part0"
export IRLCRYS_PROPERTY_DIR="$part0/properties"
stage1="$PWD/checkpoint/llama-3.1-8b"
diffusion="$PWD/checkpoint/diffusion/best.pt"
flow="$PWD/checkpoint/flowllm/llama-3.1-8b/best.pt"
conditions="$PWD/mp20-test-cohorts/conditions"
mkdir -p "$root" checkpoint/.gpu-locks
test -s "$IRLCRYS_PROPERTY_DIR/ready"
test -s "$(dirname "$flow")/complete"
settings=$("$py" - "$part0" "$conditions" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

part0, conditions = map(Path, sys.argv[1:])
cohorts = json.loads((part0 / "cohorts.json").read_text())
for index in range(1, 6):
    path = conditions / f"conditions_{index:02}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != cohorts["test_cohort_sha256"][path.name]:
        raise ValueError(f"Condition file changed: {path}")
policy = json.loads((part0 / "frozen-policy.json").read_text())
correction = policy["correction"]
for key in ("steps", "seed"):
    print(policy[key])
for key in ("model", "adapter", "predictor", "max_interventions", "correction_max_tokens",
            "symprec", "angle_tolerance", "energy_trigger", "energy_tolerance", "gap_trigger",
            "gap_tolerance", "energy_min_gain", "gap_min_gain"):
    print(correction[key])
if not correction["nf4"] or not correction["check_steps"]:
    raise ValueError("Expected frozen NF4 and explicit intervention steps")
print(*correction["check_steps"], sep="\n")
PY
)
mapfile -t policy <<< "$settings"
steps=${policy[0]}
seed=${policy[1]}
model=${policy[2]}
correction=${policy[3]}
test -s "$stage1/adapter_model.safetensors"
test -s "$correction/adapter_model.safetensors"
test -s "$diffusion"
test -s "$flow"

gpu_run() {
    local minimum=$1 gpu free status slot floor
    local extra=part1-extra
    if [[ -s "$root/phased-adopted.json" ]]; then extra=part1-handoff; fi
    shift
    while :; do
        while IFS=, read -r gpu free; do
            gpu=${gpu//[[:space:]]/}
            free=${free//[[:space:]]/}
            (( free >= minimum )) || continue
            slot="checkpoint/.gpu-locks/$gpu"
            if (
                flock -n 9 || exit 75
                export CUDA_VISIBLE_DEVICES="$gpu"
                printf '%s GPU %s (%s MiB free)\n' "$(date -Is)" "$gpu" "$free"
                exec "$@"
            ) 9>"$slot"; then
                return 0
            else
                status=$?
                (( status == 75 )) || return "$status"
            fi
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
        if [[ ${IRLCRYS_GPU_NO_SHARED:-0} == 1 ]]; then
            sleep 8
            continue
        fi
        floor=$(( minimum > 22000 ? minimum : 22000 ))
        while IFS=, read -r gpu free; do
            gpu=${gpu//[[:space:]]/}
            free=${free//[[:space:]]/}
            (( free >= floor )) || continue
            if (
                flock -n 9 || exit 75
                export CUDA_VISIBLE_DEVICES="$gpu"
                printf '%s GPU %s (%s MiB free, shared slot)\n' "$(date -Is)" "$gpu" "$free"
                exec "$@"
            ) 9>"checkpoint/.gpu-locks/$gpu-$extra"; then
                return 0
            else
                status=$?
                (( status == 75 )) || return "$status"
            fi
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
        sleep 8
    done
}

wait_jobs() {
    local pid failed=0
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

resume_existing() {
    local group=$1 task=$2 output=$3
    "$py" - "$root/phased-adopted.json" "$group/$task" "$output" <<'PY'
import json
import os
from pathlib import Path
import signal
import sys
import time

adopted, key, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
job = json.loads(adopted.read_text()).get(key) if adopted.is_file() else None
if job is None:
    raise SystemExit(75)
pid = job["pid"]

def state():
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[19] == job["start_ticks"]:
            return fields[0]
    except FileNotFoundError:
        pass
    return None

if not output.is_file() and state() not in (None, "Z", "X"):
    print(f"Resuming {key} from PID {pid}", flush=True)
    try:
        os.kill(pid, signal.SIGCONT)
    except ProcessLookupError:
        pass
    while not output.is_file() and state() not in (None, "Z", "X"):
        time.sleep(4)
raise SystemExit(0 if output.is_file() else 75)
PY
}

run_task() {
    local task=$1 id=$2 group=${4:-"$root/group_$2"} raw status
    local generation_seed=${3:-2345}
    raw="$group/raw/proposals.csv"
    mkdir -p "$group/logs"
    local output
    case "$task" in
        raw) output="$raw" ;;
        flow) output="$group/flow.csv" ;;
        diffusion|full) output="$group/$task/run.json" ;;
    esac
    [[ ! -s "$output" ]] || return 0

    printf '%s group_%s/%s queued\n' "$(date -Is)" "$id" "$task"
    if resume_existing "group_$id" "$task" "$output"; then
        return 0
    else
        status=$?
        (( status == 75 )) || return "$status"
    fi
    case "$task" in
        raw)
            gpu_run 13000 "$py" -u experiments/sample_stage1.py \
                --conditions "$conditions/conditions_$id.csv" --output "$group/raw" \
                --model "$model" --adapter "$stage1" --nf4 --samples 1 --seed "$generation_seed" --batch-size 16
            ;;
        flow)
            gpu_run 5500 "$py" -u ../REflowllm/geometry.py refine --csv "$raw" \
                --checkpoint "$flow" --output "$group/.flow.csv" --device cuda --steps "$steps" --seed "$seed"
            mv "$group/.flow.csv" "$group/flow.csv"
            ;;
        diffusion)
            gpu_run 5500 "$py" -u pipeline.py run --proposals "$raw" --checkpoint "$diffusion" \
                --output "$group/diffusion" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
                --mode no_intervention
            ;;
        full)
            gpu_run 17000 "$py" -u pipeline.py run --proposals "$raw" --checkpoint "$diffusion" \
                --output "$group/full" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
                --mode feedback_structured --model "$model" --correction-adapter "$correction" --nf4 \
                --predictor "${policy[4]}" --max-interventions "${policy[5]}" --correction-max-tokens "${policy[6]}" \
                --symprec "${policy[7]}" --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" \
                --energy-tolerance "${policy[10]}" --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}" \
                --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps "${policy[@]:15}"
            ;;
    esac >> "$group/logs/$task.log" 2>&1
}

verify_phase() {
    "$py" - "$root" "$conditions" "$1" <<'PY'
import csv
from pathlib import Path
import sys

root, conditions = map(Path, sys.argv[1:3])
phase = sys.argv[3]

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def keys(path):
    data = rows(path)
    ids = {(row["target_id"], row["sample_id"]) for row in data}
    if len(data) != 300 or len(ids) != 300:
        raise ValueError(f"Expected exactly 300 distinct candidates: {path}")
    return ids

for n in range(1, 6):
    group = root / f"group_{n:02}"
    expected = {(row["material_id"], "0") for row in rows(conditions / f"conditions_{n:02}.csv")}
    files = [group / "raw/proposals.csv"]
    if phase in ("diffusion flow", "full"):
        files.extend((group / "diffusion/results.csv", group / "flow.csv"))
    if phase == "full":
        files.append(group / "full/results.csv")
    for path in files:
        if keys(path) != expected:
            raise ValueError(f"Candidate IDs differ: {path}")
print(f"Validated five groups for phase {phase}")
PY
}

ids=(01 02 03 04 05)
run_phase() {
    local id task
    local -a jobs=()
    printf '%s Phase %s started\n' "$(date -Is)" "$*"
    for id in "${ids[@]}"; do
        for task in "$@"; do
            run_task "$task" "$id" &
            jobs+=("$!")
        done
    done
    wait_jobs "${jobs[@]}"
    verify_phase "$*"
    printf '%s Phase %s complete\n' "$(date -Is)" "$*"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi
exec 8>"$root/.phased.lock"
flock -n 8

run_phase raw
run_phase diffusion flow
run_phase full

if [[ -f "$root/phased-adopted.json" ]]; then
    systemctl --user stop irlcrys-part1-primary.service irlcrys-part1-remaining.service
    printf '%s Legacy controllers stopped after their adopted jobs finished\n' "$(date -Is)"
fi

for id in "${ids[@]}"; do
    group="$root/group_$id"
    CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --properties --references ../mp_20/test.csv \
        --proposals "$group/raw/proposals.csv" --output "$group/evaluation" --caption "Part 1 - Group $id" \
        --method "REcrysllmgen=$group/diffusion/results.csv" --method "REflowllm=$group/flow.csv" \
        --method "IRLCrys=$group/full/results.csv" >> "$group/logs/score.log" 2>&1
    "$py" experiments/part1_report.py "$group/paired" "$group/evaluation/candidates.csv" \
        >> "$group/logs/score.log" 2>&1
done
"$py" experiments/part1_report.py "$root/paired" "$root"/group_*/evaluation/candidates.csv
printf '%s Part 1 primary five-group comparison complete\n' "$(date -Is)"
