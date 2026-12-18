#!/usr/bin/env bash
set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
: "${GEO_CODE_DIR:?Set source snapshot}"
FOUNDATION_ENV="$PHUCDT_ROOT/envs/foundation_v3"
if [[ ! -x "$FOUNDATION_ENV/bin/python" ]]; then
    python3 -m venv "$FOUNDATION_ENV"
fi
# Reuse the existing CUDA/PyTorch stack read-only through a .pth file. New HF
# packages are installed only in this environment, never into envs/fusion.
"$FOUNDATION_ENV/bin/python" - <<'PY'
from pathlib import Path
import site
root=Path('/datastore/binhvp/phucdt')
shared=root/'envs/fusion/lib/python3.12/site-packages'
assert shared.is_dir()
destination=Path(site.getsitepackages()[0])/'fusion_torch_readonly.pth'
assert destination.resolve().is_relative_to(root)
destination.write_text(str(shared)+'\n')
PY
"$FOUNDATION_ENV/bin/python" -m pip install --ignore-installed --no-deps -r "$GEO_CODE_DIR/requirements-foundation.txt"
"$FOUNDATION_ENV/bin/python" -c 'import torch,transformers,huggingface_hub; from transformers import Siglip2VisionModel,CLIPVisionModelWithProjection,AutoImageProcessor,AutoModel; print(torch.__version__,transformers.__version__,huggingface_hub.__version__)'
"$FOUNDATION_ENV/bin/python" -m pip freeze > "$PHUCDT_ROOT/logs/foundation_v3_environment_freeze.txt"
