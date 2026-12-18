#!/usr/bin/env bash
# Run ONLY inside a GPU allocation explicitly requested later by the user.
# This script has no sbatch/srun call and never queues follow-up jobs.
set -euo pipefail
ROOT=/datastore/binhvp/DinhThienPhuc
SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODEL="${1:?Choose gaea, globe, or georeasoner}"
case "$MODEL" in gaea|globe|georeasoner) ;; *) exit 2 ;; esac
[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run inside an allocated GPU job. No job was submitted.\n' >&2; exit 2; }
RUNS="${GEO_RUNS:?Set the new immutable GEO_RUNS directory printed by prepare_geopaper_native.py}"
source "$SOURCE/hpc/environment.sh"
cd "$SOURCE"
export USE_TF=0 USE_FLAX=0
export PYTHONPATH="$SOURCE${PYTHONPATH:+:$PYTHONPATH}"
python3 - "$ROOT" "$SOURCE" "$RUNS" <<'PY'
from pathlib import Path
import sys
root,source,runs=map(lambda p:Path(p).resolve(),sys.argv[1:])
assert source.is_relative_to(root/'projects') and runs.is_relative_to(root/'runs')
assert 'geopaper_native_' in runs.name
PY
CONFIG="$SOURCE/configs/geopaper_native_20261125.json"
PREPARED="$SOURCE/artifacts/streetclip_visual_split_20261110"
MODELS="$ROOT/models/geopaper_native"
MODERN="$ROOT/envs/geopaper_modern/bin/python"
PY="$MODERN"
[[ "$MODEL" != georeasoner ]] || PY="$ROOT/envs/geopaper_legacy/bin/python"
COMMON=(--config "$CONFIG" --model "$MODEL" --models-root "$MODELS" --prepared "$PREPARED" --data-root "$ROOT/data/compressed_dataset")
"$PY" -m geofusion.geopaper_native download "${COMMON[@]}" --output "$RUNS/$MODEL/download"
server_pid=''
cleanup() {
  if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM
if [[ "$MODEL" == globe ]]; then
  VLLM="$ROOT/envs/geopaper_vllm/bin/python"
  MODEL_DIR="$MODELS/globe_a8fa84641d72"
  "$VLLM" -m vllm.entrypoints.openai.api_server --model "$MODEL_DIR" \
    --served-model-name globe-native-a8fa84641d72 --host 127.0.0.1 --port 8017 \
    --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 \
    --gpu-memory-utilization 0.85 --seed 406 \
    > "$ROOT/logs/geopaper_globe_server_${SLURM_JOB_ID}.log" 2>&1 &
  server_pid=$!
  "$VLLM" - <<'PY'
import requests,time
for _ in range(240):
    try:
        r=requests.get('http://127.0.0.1:8017/v1/models',timeout=2)
        if r.status_code==200: break
    except requests.RequestException: pass
    time.sleep(1)
else: raise RuntimeError('GLOBE server did not become ready; inspect its log')
PY
  PY="$VLLM"
fi
"$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track native --preflight-only --output "$RUNS/$MODEL/validation/native"
"$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track native --output "$RUNS/$MODEL/native"
if [[ "$MODEL" == globe ]]; then cleanup; server_pid=''; PY="$MODERN"; fi
"$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track likelihood124 --preflight-only --output "$RUNS/$MODEL/validation/likelihood124"
"$PY" -m geofusion.geopaper_native evaluate "${COMMON[@]}" --track likelihood124 --output "$RUNS/$MODEL/likelihood124"
"$PY" -m geofusion.geopaper_native report --config "$CONFIG" --prepared "$PREPARED" \
  --runs "$RUNS" --baseline "$SOURCE/outputs/geoguessr_benchmark_reduced_20261123/Ket_qua_da_kiem_chung.json" \
  --output "$RUNS/comparison"
