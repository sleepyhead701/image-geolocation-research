#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing authorized workspace}"
: "${GEO_CODE_DIR:?Missing immutable source}"
: "${GEO_EXTERNAL_DATA:?Missing pinned OSV test data}"
: "${GEO_EXTERNAL_PREPARED:?Missing screened manifest}"
: "${GEO_EXTERNAL_OUTPUT:?Missing separate evaluation output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_EXTERNAL_OUTPUT"
exec 9>"$GEO_EXTERNAL_OUTPUT/.evaluate.lock"
flock -n 9 || { echo 'External evaluation is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.external_evaluate \
  --root "$GEO_ROOT" --prepared "$GEO_EXTERNAL_PREPARED" --data "$GEO_EXTERNAL_DATA" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" \
  --suite "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/adapt_selected" \
  --adapted "$GEO_ROOT/runs/streetclip_lora_rerank_20261113_185850" \
  --models-root "$GEO_ROOT/models/foundation_v3" --policy fixed-ui-plus-footer --output "$GEO_EXTERNAL_OUTPUT"
