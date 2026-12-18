#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Set the authorized workspace}"
: "${GEO_CODE_DIR:?Set the immutable source snapshot}"
: "${GEO_SUITE_DIR:?Set the new output suite}"
: "${GEO_BASELINE_DIR:?Set the existing geometry experiment}"
stage="${1:?Set classifier504, resolution672, adapt504, or adapt_selected}"
[[ "$stage" == classifier504 || "$stage" == resolution672 || "$stage" == adapt504 || "$stage" == adapt_selected ]]
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
python3 -c 'import os;from pathlib import Path;r=Path(os.environ["GEO_ROOT"]).resolve();assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR","GEO_BASELINE_DIR"))'
mkdir -p "$GEO_SUITE_DIR/$stage"
exec 9>"$GEO_SUITE_DIR/$stage/.suite.lock"
flock -n 9 || { echo 'This stage is already running'; exit 1; }
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.streetclip_extensions "$stage" \
    --prepared "$GEO_CODE_DIR/artifacts/visual_split" \
    --data-root "$GEO_ROOT/data/compressed_dataset" \
    --models-root "$GEO_ROOT/models/foundation_v3" \
    --baseline "$GEO_BASELINE_DIR" --suite "$GEO_SUITE_DIR"
