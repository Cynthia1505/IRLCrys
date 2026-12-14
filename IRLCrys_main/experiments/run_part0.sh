#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
root="$PWD/runs/llama31-8b-part0"
raw="$root/raw/proposals.csv"
diffusion=checkpoint/diffusion/best.pt
flow=checkpoint/flowllm/llama-3.1-8b/best.pt
model=/mnt/raid_storage/wx/modelscope/LLM-Research/Meta-Llama-3.1-8B-Instruct
correction=checkpoint/llama-3.1-8b-stage2/trajectory-adapter
export IRLCRYS_PROPERTY_DIR="$root/properties"
mkdir -p "$root"/logs checkpoint/.gpu-locks

gpu_run() {
    local gpu status
    local -a free
    while :; do
        mapfile -t free < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
        for gpu in 1 3 0 2; do
            (( ${free[gpu]:-0} >= 17000 )) || continue
            if (
                flock -n 9 || exit 75
                export CUDA_VISIBLE_DEVICES="$gpu"
                printf '%s GPU %s: %s\n' "$(date -Is)" "$gpu" "$*"
                exec "$@"
            ) 9>"checkpoint/.gpu-locks/$gpu"; then
                return 0
            else
                status=$?
                (( status == 75 )) || return "$status"
            fi
        done
        if [[ ${PART0_FILL_GAPS:-0} == 1 ]]; then
            for gpu in 3 1 0 2; do
                (( ${free[gpu]:-0} >= 22000 )) || continue
                if (
                    flock -n 9 || exit 75
                    export CUDA_VISIBLE_DEVICES="$gpu"
                    printf '%s GPU %s: %s (shared GPU slot)\n' "$(date -Is)" "$gpu" "$*"
                    exec "$@"
                ) 9>"checkpoint/.gpu-locks/$gpu-part0-extra"; then
                    return 0
                else
                    status=$?
                    (( status == 75 )) || return "$status"
                fi
            done
        fi
        sleep 8
    done
}

refine() {
    local name=$1 mode=$2 energy=$3 gap=$4 energy_gain=${5:-0} gap_gain=${6:-0}
    local -a args=(--proposals "$raw" --checkpoint "$diffusion" --output "$root/$name"
                   --steps 200 --record-every 40 --seed 1234 --device cuda --mode "$mode")
    if [[ $mode != no_intervention ]]; then
        args+=(--model "$model" --correction-adapter "$correction" --nf4
               --predictor study_properties:feedback --check-steps 40 80 120 160
               --max-interventions 3 --correction-max-tokens 768 --symprec .2 --angle-tolerance 5
               --energy-trigger "$energy" --gap-trigger "$gap" --energy-tolerance .1 --gap-tolerance .3
               --energy-min-gain "$energy_gain" --gap-min-gain "$gap_gain")
    fi
    gpu_run "$py" -u pipeline.py run "${args[@]}" >> "$root/logs/$name.log" 2>&1
}

score() {
    local tag=$1
    shift
    local -a branches=()
    local name
    for name in "$@"; do branches+=(--method "$name=$root/$name/results.csv"); done
    CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --proposals "$raw" \
        --references ../mp_20/val.csv --properties --caption "$tag · validation" \
        --output "$root/$tag" "${branches[@]}"
}

while [[ ! -s "$raw" ]]; do
    systemctl --user is-active --quiet irlcrys-part0-raw || { echo 'Raw sampling did not finish' >&2; exit 1; }
    sleep 5
done
for file in chgnet_calibration.json mp_gappbe.weights.pt mp_gappbe.zip; do
    test -s "$IRLCRYS_PROPERTY_DIR/$file"
done

if [[ ${1:-} == --fill-gaps ]]; then
    PART0_FILL_GAPS=1
    # Preserve already-running workers and prioritize the short diffusion check.
    for task in diffusion e005-g050 e015-g050; do
        if [[ -s "$root/$task/run.json" || -s "$root/logs/$task.log" ]]; then
            continue
        fi
        printf '%s Checking all GPUs for queued branch %s\n' "$(date -Is)" "$task"
        case "$task" in
            diffusion) refine diffusion no_intervention 0 0 ;;
            e005-g050) refine e005-g050 feedback_structured .05 .50 ;;
            e015-g050) refine e015-g050 feedback_structured .15 .50 ;;
        esac
    done
    exit 0
fi

kids=()
names=(e010-g050 e005-g050 e015-g050 e010-g030 e010-g070)
energies=(.10 .05 .15 .10 .10)
gaps=(.50 .50 .50 .30 .70)
for i in "${!names[@]}"; do
    refine "${names[i]}" feedback_structured "${energies[i]}" "${gaps[i]}" &
    kids+=("$!")
done
refine diffusion no_intervention 0 0 &
kids+=("$!")
if [[ ! -s "$root/flow-smoke.csv" ]]; then
    gpu_run "$py" -u ../REflowllm/geometry.py refine --csv "$raw" --checkpoint "$flow" \
        --limit 5 --steps 200 --device cuda --output "$root/flow-smoke.csv" >> "$root/logs/flow-smoke.log" 2>&1 &
    kids+=("$!")
fi
printf '%s Started five thresholds plus the geometry pipeline checks\n' "$(date -Is)"

failed=0
for pid in "${kids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then echo "A validation branch failed; see $root/logs" >&2; exit 1; fi
while [[ ! -s "$IRLCRYS_PROPERTY_DIR/ready" ]]; do
    systemctl --user is-active --quiet irlcrys-part0-properties-retry || { echo 'Scoring models unavailable' >&2; exit 1; }
    sleep 5
done

score trigger-scores "${names[@]}" diffusion
selected=$(CUDA_VISIBLE_DEVICES= "$py" experiments/part0_report.py select \
    "$root/trigger-scores" "$root/trigger-selection.json" e010-g050 "${names[@]}")
for i in "${!names[@]}"; do
    if [[ ${names[i]} == "$selected" ]]; then
        refine minimum-gain feedback_structured "${energies[i]}" "${gaps[i]}" .01 .03
        break
    fi
done
score acceptance-scores "$selected" minimum-gain diffusion
final=$(CUDA_VISIBLE_DEVICES= "$py" experiments/part0_report.py select \
    "$root/acceptance-scores" "$root/acceptance-selection.json" "$selected" "$selected" minimum-gain)
CUDA_VISIBLE_DEVICES= "$py" -u experiments/part0_report.py verify "$root" "$final" "$selected"
printf '%s Part 0 complete; frozen validation policy: %s\n' "$(date -Is)" "$final"
