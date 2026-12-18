#!/usr/bin/env bash
# Source this before Python, pip, Slurm or Ultralytics. Never use the shared home.
export PHUCDT_ROOT="${GEO_ROOT:-/datastore/binhvp/DinhThienPhuc}"
cd "$PHUCDT_ROOT" || return 1
export XDG_CACHE_HOME="$PHUCDT_ROOT/cache"
export XDG_CONFIG_HOME="$PHUCDT_ROOT/config"
export XDG_DATA_HOME="$PHUCDT_ROOT/local_share"
export TMPDIR="$PHUCDT_ROOT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TORCH_HOME="$PHUCDT_ROOT/cache/torch"
export HF_HOME="$PHUCDT_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$PHUCDT_ROOT/cache/pip"
export MPLCONFIGDIR="$PHUCDT_ROOT/cache/matplotlib"
export YOLO_CONFIG_DIR="$PHUCDT_ROOT/config/ultralytics"
export CUDA_CACHE_PATH="$PHUCDT_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$PHUCDT_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PHUCDT_ROOT/cache/torchinductor"
export NUMBA_CACHE_DIR="$PHUCDT_ROOT/cache/numba"
export LMOD_USER_CACHE_DIR="$PHUCDT_ROOT/cache/lmod"
export PYTHONUSERBASE="$PHUCDT_ROOT/local_share/python"
export WANDB_MODE=disabled WANDB_DISABLED=true
export HISTFILE="$PHUCDT_ROOT/.bash_history"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONNOUSERSITE=1
umask 077
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$TMPDIR" \
    "$TORCH_HOME" "$HF_HOME" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR" \
    "$PHUCDT_ROOT/logs" "$PHUCDT_ROOT/models" "$PHUCDT_ROOT/data" "$PHUCDT_ROOT/runs"
# HPC noninteractive SSH sessions do not initialize MODULEPATH automatically.
source /etc/profile.d/modules.sh || true
module load slurm/slurm/25.05 python312
