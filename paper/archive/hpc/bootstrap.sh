#!/usr/bin/env bash
set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
cd "$PHUCDT_ROOT/projects/geoguessr"
if [[ ! -x "$PHUCDT_ROOT/envs/fusion/bin/python" ]]; then
    python3 -m venv "$PHUCDT_ROOT/envs/fusion"
fi
source "$PHUCDT_ROOT/envs/fusion/bin/activate"
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-fusion.txt
python -m pip install -e . --no-deps
python -m pip freeze > "$PHUCDT_ROOT/logs/fusion_requirements_lock.txt"
python -c 'import torch, torchvision, cv2, ultralytics; print(torch.__version__, torchvision.__version__, cv2.__version__, ultralytics.__version__)'
python hpc/download_assets.py
