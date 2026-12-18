#!/usr/bin/env bash
set -eo pipefail
: "${GEO_ROOT:?Missing workspace}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_OSV_ADAPT_PREPARED:?Missing spatial preparation}"
: "${GEO_OSV_ADAPT_IMAGES:?Missing OSV train image directory}"
: "${GEO_OSV_ADAPT_OUTPUT:?Missing isolated result directory}"
: "${GEO_OSV_BASELINE_EXTERNAL:?Missing frozen external baseline}"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_adapt \
  --root "$GEO_ROOT" --prepared "$GEO_OSV_ADAPT_PREPARED" \
  --osv-train-root "$GEO_OSV_ADAPT_IMAGES" \
  --osv-test-root "$GEO_ROOT/data/external_osv5m_cff33609b56b" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" \
  --suite "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/adapt_selected" \
  --adapted "$GEO_ROOT/runs/streetclip_lora_rerank_20261113_185850" \
  --models-root "$GEO_ROOT/models/foundation_v3" \
  --baseline-external "$GEO_OSV_BASELINE_EXTERNAL" --output "$GEO_OSV_ADAPT_OUTPUT" "$@"
