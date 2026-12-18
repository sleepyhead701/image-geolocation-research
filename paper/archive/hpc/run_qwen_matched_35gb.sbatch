#!/usr/bin/env bash
#SBATCH --job-name=phucdt_qwen_test
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/qwen_matched_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/qwen_matched_%j.err

set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
: "${GEO_CODE_DIR:?Set the source snapshot}"
: "${GEO_SUITE_DIR:?Set the output directory}"
python3 -c 'import os;from pathlib import Path;r=Path("/datastore/binhvp/phucdt");assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR"))'
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false LOCAL_RANK=0 WORLD_SIZE=1
python="$PHUCDT_ROOT/envs/qwen_matched/bin/python"
model="$PHUCDT_ROOT/models/qwen3_vl_4b_ebb281ec70b0"
config="$GEO_CODE_DIR/configs/qwen_hpc_test_masked.json"

if [[ "${1:-}" != prefetch ]]; then
    mkdir -p "$GEO_SUITE_DIR"
    exec 9>"$GEO_SUITE_DIR/.suite.lock"
    flock -n 9 || { echo 'Evaluation already running'; exit 1; }
fi
timeout 2700 flock "$model.lock" "$python" -m geobaseline.qwen_matched prefetch \
    --config "$config" --model-path "$model"
if [[ "${1:-}" == prefetch ]]; then
    exit 0
fi
exec "$python" -m geobaseline.qwen_matched evaluate \
    --config "$config" --model-path "$model" \
    --prepared "$GEO_CODE_DIR/artifacts/baseline124" \
    --foundation "$PHUCDT_ROOT/runs/foundation_v3_20261106_112149" \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" --output "$GEO_SUITE_DIR"
