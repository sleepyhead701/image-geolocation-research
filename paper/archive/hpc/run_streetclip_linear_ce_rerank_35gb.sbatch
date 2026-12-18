#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing authorized workspace}"
: "${GEO_CODE_DIR:?Missing immutable source}"
: "${GEO_LINEAR_CE_RERANK_OUTPUT:?Missing isolated output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_LINEAR_CE_RERANK_OUTPUT"
exec 9>"$GEO_LINEAR_CE_RERANK_OUTPUT/.run.lock"
flock -n 9 || { echo 'This linear CE rerank suite is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.streetclip_linear_ce_rerank \
    --root "$GEO_ROOT" --prepared "$GEO_CODE_DIR/artifacts/visual_split" \
    --linear "$GEO_ROOT/runs/streetclip_linear_la_20261113_231849" \
    --adapted "$GEO_ROOT/runs/streetclip_lora_rerank_20261113_185850" \
    --lora-suite "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/adapt_selected" \
    --prior-linear "$GEO_ROOT/runs/streetclip_linear_la_rerank_20261119_194450" \
    --output "$GEO_LINEAR_CE_RERANK_OUTPUT"
