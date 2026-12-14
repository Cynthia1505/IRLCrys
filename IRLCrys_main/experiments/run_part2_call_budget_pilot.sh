#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/run_part1.sh"
part1="$root"
part3="$PWD/runs/llama31-8b-part3"
root="$PWD/runs/llama31-8b-part2/call-budget-pilot"
mkdir -p "$root/logs"
exec 8>"$root/.controller.lock"
flock -n 8
export IRLCRYS_GPU_NO_SHARED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$py" - "$part1/group_01/raw/proposals.csv" "$part3/latency-conditions-50.csv" "$part3/timing-cohorts.json" "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from crystal import DEFAULT_FIELDS, read_rows, write_rows

raw, conditions, protocol, root = map(Path,sys.argv[1:])
freeze = json.loads(protocol.read_text())
selection_hash = hashlib.sha256(conditions.read_bytes()).hexdigest()
if selection_hash != freeze["latency_sha256"]:
    raise ValueError("The previously frozen 50-target cohort has changed")
targets = {row["material_id"]: row for row in read_rows(conditions)}
rows = [row for row in read_rows(raw) if row["target_id"] in targets]
if len(rows) != 50 or len(targets) != 50 or {row["target_id"] for row in rows} != set(targets):
    raise ValueError("Expected the same 50 targets in the archived group_01 Raw")
for row in rows:
    expected = {key:targets[row["target_id"]][key] for key in DEFAULT_FIELDS}
    if row["sample_id"] != "0" or json.loads(row["conditions_json"]) != expected:
        raise ValueError(f"Inconsistent pilot candidate {row['target_id']}")
out = root/"raw.csv"
if out.exists():
    if read_rows(out) != rows:
        raise ValueError("Pilot Raw has already been frozen with different records")
else:
    write_rows(out, rows, rows[0].keys())
(root/"protocol.json").write_text(json.dumps({
    "pilot_only": True, "attempts_per_arm": 50, "caps": [3,6,9],
    "checks": list(range(20,200,20)), "steps": 200, "raw_archive": str(raw),
    "raw_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "cohort_sha256": selection_hash,
},indent=2)+"\n")
print("Froze 50 paired targets from group_01",flush=True)
PY
refine() {
    local cap=$1
    [[ ! -s "$root/cap-$cap/run.json" ]] || return 0
    printf '%s Budget %s queued on GPUs 0–3\n' "$(date -Is)" "$cap"
    gpu_run 17000 "$py" -u pipeline.py run --proposals "$root/raw.csv" --checkpoint "$diffusion" \
        --output "$root/cap-$cap" --device cuda --steps "$steps" --record-every 40 --seed "$seed" \
        --mode feedback_structured --model "$model" --correction-adapter "$correction" --nf4 \
        --predictor "${policy[4]}" --max-interventions "$cap" --correction-max-tokens "${policy[6]}" \
        --symprec "${policy[7]}" --angle-tolerance "${policy[8]}" --energy-trigger "${policy[9]}" \
        --energy-tolerance "${policy[10]}" --gap-trigger "${policy[11]}" --gap-tolerance "${policy[12]}" \
        --energy-min-gain "${policy[13]}" --gap-min-gain "${policy[14]}" --check-steps 20 40 60 80 100 120 140 160 180
}
jobs=()
methods=()
for cap in 3 6 9; do
    if [[ ! -s "$root/cap-$cap/run.json" ]]; then
        refine "$cap" >> "$root/logs/cap-$cap.log" 2>&1 &
        jobs+=("$!")
    fi
    methods+=(--method "Cap $cap=$root/cap-$cap/results.csv")
done
wait_jobs "${jobs[@]}"
CUDA_VISIBLE_DEVICES= "$py" -u experiments/evaluate_study.py --properties --references ../mp_20/test.csv \
    --proposals "$root/raw.csv" --output "$root/scores" --caption "50-target correction-budget pilot" \
    "${methods[@]}" >> "$root/logs/scoring.log" 2>&1
"$py" experiments/part2_call_budget_pilot.py "$root"
printf '%s 50-target correction-budget pilot complete\n' "$(date -Is)"
