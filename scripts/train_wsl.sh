#!/usr/bin/env bash
# Run from WSL. Keep a log even when the Windows launcher has no console.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/activate_voca.sh
export PYTHONDONTWRITEBYTECODE=1
exec 9>"$CONDA_PREFIX/.voca-training.lock"
flock -n 9 || { echo "A VOCA training process is already running."; exit 1; }
if [[ -e training/STOP_AFTER_EPOCH ]]; then
    echo "Remove training/STOP_AFTER_EPOCH before resuming."
    exit 1
fi
printf '\nStarting VOCA %s\n' "$(date -Is)" | tee -a training.log
python -u run_training.py --cache-vertices --seed 42 "$@" 2>&1 | tee -a training.log
