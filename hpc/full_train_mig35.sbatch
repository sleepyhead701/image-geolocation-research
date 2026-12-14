#!/usr/bin/env bash
#SBATCH --job-name=streetclip-b1
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
set -euo pipefail
ROOT="${GEO_ROOT:?Set GEO_ROOT to your authorized HPC working directory}"
CODE="${GEO_CODE_DIR:?Set GEO_CODE_DIR to this cloned repository}"
PY="${GEO_PYTHON:?Set GEO_PYTHON to the environment Python executable}"
SEED="${GEO_SEED:-406}"
case "$SEED" in 406|407|408) ;; *) echo 'Use seed 406, 407 or 408' >&2; exit 2;; esac
cd "$CODE"
export PYTHONPATH="$CODE"
export HF_HOME="$ROOT/cache/huggingface" TORCH_HOME="$ROOT/cache/torch"
export XDG_CACHE_HOME="$ROOT/cache" MPLCONFIGDIR="$ROOT/cache/matplotlib"
export TMPDIR="$ROOT/tmp" PIP_CACHE_DIR="$ROOT/cache/pip"
export CUDA_CACHE_PATH="$ROOT/cache/cuda" TRITON_CACHE_DIR="$ROOT/cache/triton"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$ROOT/runs"
"$PY" -m geofusion.prepare_features --root "$ROOT" --prepared "$CODE/metadata/split" \
  --models-root "$ROOT/models" --output "$ROOT/cache/streetclip672"
"$PY" -m geofusion.full_train --root "$ROOT" --prepared "$CODE/metadata/split" --seed "$SEED"
"$PY" -m geofusion.full_eval verify --root "$ROOT" --seed "$SEED"
"$PY" -m geofusion.full_eval evaluate --root "$ROOT" --prepared "$CODE/metadata/split" --seed "$SEED"
