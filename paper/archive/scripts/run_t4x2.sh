#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on Linux/Kaggle with two visible NVIDIA GPUs.
DATA_ROOT="${1:?Usage: bash scripts/run_t4x2.sh DATA_ROOT [WORK_DIR] [LAST_CHECKPOINT]}"
WORK_DIR="${2:-artifacts/t4x2}"
RESUME="${3:-}"
CONFIG="${BASELINE_CONFIG:-configs/t4x2.json}"

python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 2, "Enable T4 x2: two CUDA devices are required"; print([torch.cuda.get_device_name(i) for i in range(2)])'

if [[ ! -f "$WORK_DIR/prepared/summary.json" ]]; then
  python -u -m geobaseline.prepare --data-root "$DATA_ROOT" --output "$WORK_DIR/prepared" --workers 4
fi
python -m geobaseline.preview --data-root "$DATA_ROOT" --prepared "$WORK_DIR/prepared" --config "$CONFIG" --output "$WORK_DIR/preprocessing_preview.jpg"

TRAIN_ARGS=(--data-root "$DATA_ROOT" --prepared "$WORK_DIR/prepared" --config "$CONFIG" --output "$WORK_DIR/run")
if [[ -n "$RESUME" ]]; then
  TRAIN_ARGS+=(--resume "$RESUME")
fi
python -u -m torch.distributed.run --standalone --nproc_per_node=2 -m geobaseline.train "${TRAIN_ARGS[@]}"

python -u -m torch.distributed.run --standalone --nproc_per_node=2 -m geobaseline.evaluation \
  --data-root "$DATA_ROOT" --prepared "$WORK_DIR/prepared" --checkpoint "$WORK_DIR/run/best.pt" \
  --split test --output "$WORK_DIR/test"

