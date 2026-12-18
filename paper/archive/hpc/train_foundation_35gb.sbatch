#!/usr/bin/env bash
#SBATCH --job-name=phucdt_found35
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/foundation_v3_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/foundation_v3_%j.err

set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
: "${GEO_CODE_DIR:?Set immutable source directory}"
: "${GEO_SUITE_DIR:?Set new output directory}"
python3 -c 'import os;from pathlib import Path;r=Path("/datastore/binhvp/phucdt");assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR"))'
mkdir -p "$GEO_SUITE_DIR"
exec 9>"$GEO_SUITE_DIR/.suite.lock"
flock -n 9 || { echo 'Suite already running'; exit 1; }
source "$PHUCDT_ROOT/envs/foundation_v3/bin/activate"
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
python -m pip freeze > "$GEO_SUITE_DIR/environment-freeze.txt"
printf 'Foundation suite job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
nvidia-smi
exec python -m geofusion.foundation_suite \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
    --prepared "$GEO_CODE_DIR/artifacts/baseline124" \
    --models-root "$PHUCDT_ROOT/models/foundation_v3" \
    --output "$GEO_SUITE_DIR" \
    --config "$GEO_CODE_DIR/configs/foundation_v3.json" --device cuda:0
