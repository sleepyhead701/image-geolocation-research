#!/bin/bash
#SBATCH --job-name=phuc_crop_mechanisms
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --no-requeue

set -eo pipefail
: "${GEO_ROOT:?Set the project root}"
: "${GEO_CODE_DIR:?Set the immutable study source directory}"
: "${MECHANISM_CONFIG:?Set the existing GeoGuessr or OSV provenance JSON}"
: "${MECHANISM_OUT:?Set a new output directory under the project runs directory}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
set -u
export PYTHONPATH="$GEO_CODE_DIR:$GEO_ROOT/envs/lt_soups_deps_20261201"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"

args=(--dataset "${MECHANISM_DATASET:-geo}" --config "$MECHANISM_CONFIG" --out "$MECHANISM_OUT"
      --scope "${MECHANISM_SCOPE:-val}" --val-limit "${MECHANISM_VAL_LIMIT:-256}"
      --test-limit "${MECHANISM_TEST_LIMIT:-0}" --attention-images "${MECHANISM_ATTENTION_IMAGES:-4}")
if [[ -n "${MECHANISM_OBJECT_BOXES:-}" ]]; then args+=(--object-boxes "$MECHANISM_OBJECT_BOXES"); fi
exec timeout --signal=TERM --kill-after=60s 18h "$GEO_ROOT/envs/foundation_v3/bin/python" \
    -u -m geofusion.crop_mechanism_study "${args[@]}"
