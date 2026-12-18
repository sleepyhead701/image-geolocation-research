#!/usr/bin/env bash
#SBATCH --job-name=phucdt_gate35
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/gated_v2_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/gated_v2_%j.err

set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
: "${GEO_CODE_DIR:?Set the immutable source snapshot directory}"
: "${GEO_SUITE_DIR:?Set a new suite output directory}"
: "${GEO_BASELINE:?Set the genuine baseline checkpoint}"
python3 -c 'import os; from pathlib import Path; r=Path("/datastore/binhvp/phucdt").resolve(); assert all(Path(os.environ[k]).resolve().is_relative_to(r) for k in ("GEO_CODE_DIR","GEO_SUITE_DIR","GEO_BASELINE"))'
mkdir -p "$GEO_SUITE_DIR"
exec 9>"$GEO_SUITE_DIR/.suite.lock"
flock -n 9 || { echo 'This suite is already owned by another job'; exit 1; }
source "$PHUCDT_ROOT/envs/fusion/bin/activate"
cd "$GEO_CODE_DIR"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'Gated suite job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
nvidia-smi
python -m pip freeze > "$GEO_SUITE_DIR/environment-freeze.txt"
exec python -m geofusion.residual_suite \
    --baseline "$GEO_BASELINE" \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" \
    --prepared "$GEO_CODE_DIR/artifacts/baseline124" \
    --features "$PHUCDT_ROOT/data/fusion_features_v1/features.npz" \
    --detector "$PHUCDT_ROOT/runs/sign_detector/weights/best.pt" \
    --config "$GEO_CODE_DIR/configs/fusion_gated_v2.json" \
    --output "$GEO_SUITE_DIR" --device cuda:0
