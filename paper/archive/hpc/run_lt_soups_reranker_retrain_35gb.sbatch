#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc
set -eo pipefail
: "${GEO_ROOT:?Missing project root}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_RERANK_OUTPUT:?Missing separate output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR:$GEO_ROOT/envs/lt_soups_deps_20261201${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_RERANK_OUTPUT"
exec 9>"$GEO_RERANK_OUTPUT/.run.lock"
flock -n 9 || { echo 'This reranker output is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.lt_soups_reranker_retrain \
 --root "$GEO_ROOT" --prepared "$GEO_CODE_DIR/artifacts/streetclip_visual_split_20261110" \
 --classifier-run "$GEO_ROOT/runs/lt_soups_classifier_tau05_20261203_140354" \
 --source-run "$GEO_ROOT/runs/lt_soups_geolocation_20261201_171212" \
 --baseline "$GEO_ROOT/runs/geobench_20261121_143145/ours" \
 --config "$GEO_CODE_DIR/configs/lt_soups_classifier_tau05.json" --output "$GEO_RERANK_OUTPUT"
