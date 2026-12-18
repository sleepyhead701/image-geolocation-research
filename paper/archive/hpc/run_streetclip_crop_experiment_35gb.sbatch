#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing authorized workspace}"
: "${GEO_CODE_DIR:?Missing immutable source}"
: "${GEO_CROP_METHOD:?Missing independent experiment method}"
: "${GEO_CROP_OUTPUT:?Missing isolated output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_CROP_OUTPUT"
exec 9>"$GEO_CROP_OUTPUT/.run.lock"
flock -n 9 || { echo 'This crop experiment is already running'; exit 1; }
reuse_args=()
if [[ -n "${GEO_CLAHE_REUSE_ROOT:-}" ]]; then
    [[ "$GEO_CROP_METHOD" == clahe ]] || { echo 'Cache reuse is only for CLAHE'; exit 1; }
    reuse_args=(--reuse-clahe-root "$GEO_CLAHE_REUSE_ROOT")
fi
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.streetclip_crop_experiments \
    --method "$GEO_CROP_METHOD" --root "$GEO_ROOT" \
    --baseline "$GEO_ROOT/runs/geobench_20261121_143145/ours" \
    --prepared "$GEO_CODE_DIR/artifacts/streetclip_visual_split_20261110" \
    --data-root "$GEO_ROOT/data/compressed_dataset" \
    --models-root "$GEO_ROOT/models/foundation_v3" --output "$GEO_CROP_OUTPUT" "${reuse_args[@]}"
