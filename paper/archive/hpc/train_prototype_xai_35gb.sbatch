#!/usr/bin/env bash
#SBATCH --job-name=phucdt_proto_xai
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/prototype_xai_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/prototype_xai_%j.err

set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
: "${GEO_CODE_DIR:?Set the source snapshot}"
: "${GEO_SUITE_DIR:?Set the output directory}"
python3 -c 'import os;from pathlib import Path;r=Path("/datastore/binhvp/phucdt");assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR"))'
mkdir -p "$GEO_SUITE_DIR"
exec 9>"$GEO_SUITE_DIR/.suite.lock"
flock -n 9 || { echo 'Suite already running'; exit 1; }
source "$PHUCDT_ROOT/envs/foundation_v3/bin/activate"
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
exec python -m geofusion.prototype_suite \
    --foundation "$PHUCDT_ROOT/runs/foundation_v3_20261106_112149" \
    --prepared "$GEO_CODE_DIR/artifacts/baseline124" \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
    --models-root "$PHUCDT_ROOT/models/foundation_v3" \
    --output "$GEO_SUITE_DIR" --device cuda:0
