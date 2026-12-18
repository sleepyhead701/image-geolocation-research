#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
source "${GEO_ROOT:-/datastore/binhvp/DinhThienPhuc}/projects/geoguessr/hpc/environment.sh"
: "${GEO_CODE_DIR:?Set the source snapshot}"
: "${GEO_SUITE_DIR:?Set the output directory}"
: "${GEO_STAGE:?Set xai, ablation, geometry, rerank, or rerank_rectangular}"
[[ "$GEO_STAGE" == xai || "$GEO_STAGE" == ablation || "$GEO_STAGE" == geometry || "$GEO_STAGE" == rerank || "$GEO_STAGE" == rerank_rectangular ]]
python3 -c 'import os;from pathlib import Path;r=Path(os.environ["PHUCDT_ROOT"]);assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR"))'
output="$GEO_SUITE_DIR/$GEO_STAGE"
mkdir -p "$output"
exec 9>"$output/.suite.lock"
flock -n 9 || { echo 'Stage already running'; exit 1; }
python="$PHUCDT_ROOT/envs/foundation_v3/bin/python"
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
if [[ "$GEO_STAGE" == geometry ]]; then
    : "${GEO_PRIOR_ABLATION:?Set the completed ablation output directory}"
    exec "$python" -m geofusion.streetclip_geometry --prior-ablation "$GEO_PRIOR_ABLATION" \
        --prepared "$GEO_CODE_DIR/artifacts/visual_split" \
        --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
        --models-root "$PHUCDT_ROOT/models/foundation_v3" --output "$output"
fi
if [[ "$GEO_STAGE" == rerank || "$GEO_STAGE" == rerank_rectangular ]]; then
    : "${GEO_RERANK_REFERENCE:?Set the global reference head directory}"
    extra=()
    if [[ "$GEO_STAGE" == rerank_rectangular ]]; then
        : "${GEO_RERANK_GLOBAL_CACHE:?Set the rectangular feature cache}"
        : "${GEO_RERANK_CROP_CACHE:?Set the complete E2 crop cache}"
        extra=(--global-cache "$GEO_RERANK_GLOBAL_CACHE" --crop-cache "$GEO_RERANK_CROP_CACHE")
    fi
    exec "$python" -m geofusion.streetclip_rerank \
        --foundation "$PHUCDT_ROOT/runs/foundation_v3_20261106_112149" \
        --foundation-prepared "$GEO_CODE_DIR/artifacts/baseline124" \
        --prepared "$GEO_CODE_DIR/artifacts/visual_split" --reference "$GEO_RERANK_REFERENCE" \
        --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
        --models-root "$PHUCDT_ROOT/models/foundation_v3" --output "$output" "${extra[@]}"
fi
exec "$python" -m geofusion.streetclip_ablation "$GEO_STAGE" \
    --foundation "$PHUCDT_ROOT/runs/foundation_v3_20261106_112149" \
    --foundation-prepared "$GEO_CODE_DIR/artifacts/baseline124" \
    --prepared "$GEO_CODE_DIR/artifacts/visual_split" \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
    --models-root "$PHUCDT_ROOT/models/foundation_v3" --output "$output"
