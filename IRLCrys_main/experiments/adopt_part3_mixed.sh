#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run="$PWD/runs/llama31-8b-part3/shared-300"
attempt="$run/attempts/${1:?Specify a mixed-load Full attempt}"
py="$HOME/.conda/envs/irlcrys-properties/bin/python"
while [[ ! -e "$attempt/stopped" ]]; do
    systemctl --user is-active --quiet irlcrys-part3-shared-300 || exit 1
    sleep 2
done
test -s "$attempt/output/run.json"
test ! -e "$run/full"
# Stop the old controller after the Full process exits and before a retry can start.
systemctl --user stop irlcrys-part3-shared-300.service
"$py" experiments/part3_mixed_timing.py "$attempt"
printf '%s\n' "${attempt##*/}" > "$attempt/output/.mixed"
ln -s "attempts/${attempt##*/}/output" "$run/full"
printf '%s Full attempt %s adopted with mixed-load timings; no Full rerun queued\n' "$(date -Is)" "${attempt##*/}" >> "$run/controller.log"
systemd-run --user --unit=irlcrys-part3-shared-300 \
    --property="StandardOutput=append:$run/controller.log" --property="StandardError=append:$run/controller.log" \
    /bin/bash "$PWD/experiments/run_part3_shared.sh"
