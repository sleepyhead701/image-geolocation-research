#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-23:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing authorized project root}"
: "${GEO_CODE_DIR:?Missing immutable source snapshot}"
: "${GEO_LTSOUPS_OUTPUT:?Missing isolated output}"
: "${GEO_LTSOUPS_DEPS:?Missing isolated dependency directory}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR:$GEO_LTSOUPS_DEPS${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_LTSOUPS_OUTPUT"
exec 9>"$GEO_LTSOUPS_OUTPUT/.run.lock"
flock -n 9 || { echo 'This LT-Soups output is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.lt_soups_suite \
    --root "$GEO_ROOT" --prepared "$GEO_CODE_DIR/artifacts/streetclip_visual_split_20261110" \
    --models-root "$GEO_ROOT/models/foundation_v3" \
    --frozen-cache "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/resolution672/features" \
    --baseline "$GEO_ROOT/runs/geobench_20261121_143145/ours" \
    --subsets "$GEO_CODE_DIR/artifacts/lt_soups_geolocation_20261201/subsets" \
    --config "$GEO_CODE_DIR/configs/lt_soups_geolocation.json" --output "$GEO_LTSOUPS_OUTPUT"
