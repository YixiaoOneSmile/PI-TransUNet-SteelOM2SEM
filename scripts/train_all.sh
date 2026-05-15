#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIGS=(
  "configs/unet.json"
  "configs/unet_plus.json"
  "configs/transunet.json"
  "configs/transunet_plus.json"
  "configs/pinnunet.json"
  "configs/pi_transunet.json"
)

for cfg in "${CONFIGS[@]}"; do
  echo "=== Training ${cfg} ==="
  python train.py --config "${cfg}" "$@"
done

