#!/usr/bin/env bash
# Explicit environment setup only. Does not allocate a GPU or submit a job.
set -euo pipefail
ROOT=/datastore/binhvp/DinhThienPhuc
SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$SOURCE/hpc/environment.sh"
kind="${1:?Choose modern, vllm, or legacy}"
case "$kind" in modern|vllm|legacy) ;; *) exit 2 ;; esac
ENV="$ROOT/envs/geopaper_$kind"
if [[ "$kind" == legacy ]]; then
  # Python 3.11 is needed for the original transformers/tokenizers generation.
  # Set an existing interpreter explicitly; never change the shared Python.
  PY="${GEO_LEGACY_PYTHON:?Set GEO_LEGACY_PYTHON to a Python 3.11 interpreter}"
  "$PY" -c 'import sys; assert sys.version_info[:2] == (3,11)'
  [[ -x "$ENV/bin/python" ]] || "$PY" -m venv "$ENV"
  "$ENV/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  "$ENV/bin/python" -m pip install transformers==4.33.0 tokenizers==0.13.3 peft==0.7.1 \
    accelerate==0.23.0 huggingface-hub==0.36.0 safetensors==0.6.2 \
    tiktoken==0.7.0 transformers-stream-generator==0.0.5 einops==0.8.1 \
    Pillow==11.3.0 requests==2.32.5 matplotlib==3.10.7 'numpy<2'
elif [[ "$kind" == modern ]]; then
  BASE="$ROOT/envs/foundation_v3/bin/python"
  [[ -x "$ENV/bin/python" ]] || "$BASE" -m venv "$ENV"
  # Read-only reuse of foundation_v3's torch/CUDA packages, as in prior jobs.
  "$BASE" - "$ENV" <<'PY'
import json,sys,sysconfig,subprocess
from pathlib import Path
env=Path(sys.argv[1]); base=[p for p in sys.path if p.endswith('site-packages')]
site=Path(subprocess.check_output([str(env/'bin/python'),'-c',
    'import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
(site/'foundation_readonly.pth').write_text('\n'.join(base)+'\n')
PY
  "$ENV/bin/python" -m pip install --no-deps transformers==4.57.1 peft==0.17.1 \
    accelerate==1.11.0 huggingface-hub==0.36.0 qwen-vl-utils==0.0.14 \
    tokenizers==0.22.1 av==14.4.0 einops==0.8.1 safetensors==0.6.2
  "$ENV/bin/python" -m pip install flash-attn==2.8.3 --no-build-isolation
else
  [[ -x "$ENV/bin/python" ]] || "$ROOT/envs/foundation_v3/bin/python" -m venv "$ENV"
  "$ENV/bin/python" -m pip install vllm==0.11.0 requests==2.32.5 Pillow==11.3.0
fi
"$ENV/bin/python" -m pip freeze > "$ENV/geopaper_environment_lock.txt"
printf 'Prepared environment: %s\n' "$ENV"
