#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
qwen35_unit=irlcrys-stage2-qwen35-9b-trajectory
qwen38_stage1_unit=irlcrys-stage1-qwen38-27b
qwen35_checkpoint=checkpoint/qwen3.5-9b-stage2/trajectory-3000-adapter/checkpoint-100
py="$HOME/.conda/envs/irlcrys-qwen-cu128/bin/python"

printf '%s Waiting for Qwen3.5-9B checkpoint-100 before releasing GPU 1\n' "$(date -Is)"
while systemctl --user is-active --quiet "$qwen35_unit"; do
    if [[ -s "$qwen35_checkpoint/trainer_state.json" ]]; then
        if CUDA_VISIBLE_DEVICES= "$py" - "$qwen35_checkpoint" <<'PY'
import json
from pathlib import Path
import sys

from safetensors import safe_open

checkpoint = Path(sys.argv[1])
state = json.loads((checkpoint / 'trainer_state.json').read_text())
assert state['global_step'] == 100
for filename in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'adapter_config.json'):
    assert (checkpoint / filename).stat().st_size > 0, filename
with safe_open(checkpoint / 'adapter_model.safetensors', framework='np') as weights:
    assert weights.keys()
PY
        then
            systemctl --user stop "$qwen35_unit"
            printf '%s Saved checkpoint-100 and released Qwen3.5-9B from GPU 1\n' "$(date -Is)"
            break
        fi
    fi
    sleep 4
done

printf '%s Waiting for the final Qwen3.8-27B stage-one adapter before using GPU 3\n' "$(date -Is)"
until [[ -s checkpoint/qwen3.8-27b/adapter_model.safetensors &&
         -s checkpoint/qwen3.8-27b/adapter_config.json ]] &&
      ! systemctl --user is-active --quiet "$qwen38_stage1_unit"; do
    if systemctl --user is-failed --quiet "$qwen38_stage1_unit"; then
        printf '%s Qwen3.8-27B stage one failed\n' "$(date -Is)" >&2
        exit 1
    fi
    sleep 5
done

printf '%s Starting or resuming Qwen3.5-9B stage two on GPU 3\n' "$(date -Is)"
bash experiments/run_qwen_stage2.sh qwen3.5-9b >> runs/qwen35-9b-stage2-trajectory/training.log 2>&1
printf '%s Qwen3.5-9B stage two complete. Starting Qwen3.8-27B stage two on GPU 3\n' "$(date -Is)"
bash experiments/run_qwen_stage2.sh qwen3.8-27b >> runs/qwen38-27b-stage2-trajectory/training.log 2>&1
printf '%s Both stage-two trainings complete\n' "$(date -Is)"
