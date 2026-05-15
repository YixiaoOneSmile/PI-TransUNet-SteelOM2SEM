#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: scripts/evaluate_one.sh <config.json> <checkpoint.pt> <log_dir> [extra evaluate.py args]"
  echo "Example: scripts/evaluate_one.sh configs/pi_transunet.json weights/runs/PITransUNet_xxx/latest.pt logs/runs/PITransUNet_xxx"
  exit 1
fi

cd "$(dirname "$0")/.."

CONFIG="$1"
CHECKPOINT="$2"
LOG_DIR="$3"
shift 3

python evaluate.py \
  --config "${CONFIG}" \
  --checkpoint "${CHECKPOINT}" \
  --log-dir "${LOG_DIR}" \
  "$@"

