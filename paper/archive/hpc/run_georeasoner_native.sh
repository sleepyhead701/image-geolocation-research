#!/usr/bin/env bash
# One GeoReasoner allocation: validate BOTH tracks before evaluating the test.
set -euo pipefail
ROOT=/datastore/binhvp/DinhThienPhuc
SOURCE="${GEO_SOURCE:?Set the immutable code snapshot}"
RUNS="${GEO_RUNS:?Set the separate results directory}"
[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run inside a Slurm GPU job.\n' >&2; exit 2; }
source "$SOURCE/hpc/environment.sh"
cd "$SOURCE"
export USE_TF=0 USE_FLAX=0 PYTHONPATH="$SOURCE${PYTHONPATH:+:$PYTHONPATH}"
PY="$ROOT/envs/geopaper_legacy/bin/python"
"$PY" - "$ROOT" "$SOURCE" "$RUNS" <<'PY'
from pathlib import Path
import json,sys
root,source,runs=map(lambda p:Path(p).resolve(),sys.argv[1:])
assert source.is_relative_to(root/'projects') and runs.is_relative_to(root/'runs')
proof=json.loads((runs/'cpu_runtime_import.json').read_text())
assert proof['tokenizer_loaded'] and proof['candidate_token_sequences_distinct']==124
PY
CONFIG="${GEO_NATIVE_CONFIG:-$SOURCE/configs/geopaper_native_20261125.json}"
PREPARED="$SOURCE/artifacts/streetclip_visual_split_20261110"
PARSER="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("country_parser","strict_object"))' "$CONFIG")"
COMMON=(--config "$CONFIG" --model georeasoner --models-root "$ROOT/models/geopaper_native" --prepared "$PREPARED" --data-root "$ROOT/data/compressed_dataset" --country-parser "$PARSER")
"$PY" -m geofusion.geopaper_native download "${COMMON[@]}" --output "$RUNS/georeasoner/download"
for track in native likelihood124; do
  "$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track "$track" --preflight-only --output "$RUNS/georeasoner/validation/$track"
done
for track in native likelihood124; do
  "$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track "$track" --output "$RUNS/georeasoner/$track"
done
"$PY" -m geofusion.geopaper_native report --config "$CONFIG" --prepared "$PREPARED" \
  --runs "$RUNS" --baseline "$SOURCE/outputs/geoguessr_benchmark_reduced_20261123/Ket_qua_da_kiem_chung.json" \
  --output "$RUNS/comparison"
