#!/usr/bin/env bash
set -eo pipefail
: "${GEO_ROOT:?Missing workspace}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_OSV100K_DATA:?Missing spatial preparation}"
: "${GEO_OSV100K_IMAGES:?Missing OSV train images}"
: "${GEO_OSV100K_OUTPUT:?Missing isolated run directory}"
: "${GEO_OSV_BASELINE_EXTERNAL:?Missing frozen OSV baseline}"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_100k_train \
  --root "$GEO_ROOT" --prepared "$GEO_OSV100K_DATA" --images "$GEO_OSV100K_IMAGES" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" \
  --suite "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/adapt_selected" \
  --adapted "$GEO_ROOT/runs/streetclip_lora_rerank_20261113_185850" \
  --models-root "$GEO_ROOT/models/foundation_v3" \
  --baseline-external "$GEO_OSV_BASELINE_EXTERNAL" --output "$GEO_OSV100K_OUTPUT" "$@"
