#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
root="$PWD/runs/llama31-8b-part3"
preflight="$root/preflight"
mkdir -p "$preflight"
backend=${1:?Specify cpu or cuda}
location="$preflight/$backend"
mkdir -p "$location"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$py" - "$part0" "$location" "$backend" <<'PY'
from pathlib import Path
import sys
from crystal import read_rows, write_rows

part0, dest, backend = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = read_rows(part0 / "raw/proposals.csv")
samples = [row for row in rows if row["cif"]][:4] + [next(row for row in rows if not row["cif"])]
assert len(samples) == 5
targets = {row["target_id"] for row in samples}
conditions = [row for row in read_rows(part0 / "conditions.csv") if row["material_id"] in targets]
assert len(conditions) == 5
write_rows(dest / "conditions.csv", conditions, conditions[0].keys())
if backend == "cpu":
    write_rows(dest / "archived-raw.csv", samples, samples[0].keys())
PY

if [[ $backend == cuda && ${2:-} != assigned ]]; then
    export IRLCRYS_GPU_NO_SHARED=1
    printf '%s Waiting for eligible GPU for five-target timing preflight\n' "$(date -Is)"
    gpu_run 17000 bash "$PWD/experiments/run_part3_preflight.sh" cuda assigned
    exit
fi

methods=()
raw_args=()
if [[ $backend == cuda ]]; then
    nvidia-smi --query-gpu=index,uuid,name,memory.free,power.limit,clocks.current.sm --format=csv > "$location/gpu-before.csv"
    "$py" -u experiments/sample_stage1.py --conditions "$location/conditions.csv" --output "$location/raw" \
        --model "$model" --adapter "$stage1" --nf4 --samples 1 --seed 2345 --batch-size 2 --profile
    raw="$location/raw/proposals.csv"
    raw_args=(--raw-timing "$location/raw/timing.json")
else
    raw="$location/archived-raw.csv"
    export CUDA_VISIBLE_DEVICES=
fi
"$py" -u pipeline.py run --proposals "$raw" --checkpoint "$diffusion" --output "$location/diffusion" \
    --device "$backend" --steps "$steps" --record-every 40 --seed "$seed" --mode no_intervention --profile
"$py" -u ../REflowllm/geometry.py refine --csv "$raw" --checkpoint "$flow" --output "$location/flow.csv" \
    --device "$backend" --steps "$steps" --seed "$seed" --profile
methods+=(--method "Diffusion=$location/diffusion/results.csv" --method "Flow=$location/flow.csv")
measured=(--method Diffusion "$location/diffusion/results.csv" "$location/diffusion/timing.json"
          --method Flow "$location/flow.csv" "$location/flow.timing.json")
if [[ $backend == cuda ]]; then
    "$py" -u pipeline.py run --proposals "$raw" --checkpoint "$diffusion" --output "$location/full" \
        --device cuda --steps "$steps" --record-every 40 --seed "$seed" --profile --mode feedback_structured \
        --model "$model" --correction-adapter "$correction" --nf4 --predictor "${policy[4]}" \
        --max-interventions "${policy[5]}" --correction-max-tokens "${policy[6]}" \
        --symprec "${policy[7]}" --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" \
        --energy-tolerance "${policy[10]}" --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}" \
        --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps "${policy[@]:15}"
    methods+=(--method "IRLCrys=$location/full/results.csv")
    measured+=(--method IRLCrys "$location/full/results.csv" "$location/full/timing.json")
fi
CUDA_VISIBLE_DEVICES= "$py" experiments/evaluate_study.py --profile --properties --proposals "$raw" \
    --references ../mp_20/val.csv --output "$location/scores" --caption "Part 3 timing preflight ($backend)" "${methods[@]}"
"$py" experiments/part3_timing_report.py --proposals "$raw" "${raw_args[@]}" --scores "$location/scores/candidates.csv" \
    --output "$location/report" "${measured[@]}"
printf '%s Five-target timing preflight complete (%s)\n' "$(date -Is)" "$backend"
