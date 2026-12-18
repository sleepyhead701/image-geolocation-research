#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --job-name=phuc_geo_cues
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --nice=1000
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc/projects/geographic_cue_pilot_20261210_review_v2
#SBATCH --output=/datastore/binhvp/DinhThienPhuc/logs/geographic_cue_pilot_20261210_review_v2_%j.out
#SBATCH --error=/datastore/binhvp/DinhThienPhuc/logs/geographic_cue_pilot_20261210_review_v2_%j.err

set -euo pipefail
SOURCE=/datastore/binhvp/DinhThienPhuc/projects/geographic_cue_pilot_20261210_review_v2
OUTPUT=/datastore/binhvp/DinhThienPhuc/runs/geographic_cue_pilot_20261210_review_v2
source "$SOURCE/hpc/environment.sh"
cd "$SOURCE"
export PYTHONPATH="$SOURCE"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/.run.lock"
flock -n 9
# No throughput probe, runtime forecast, internal timeout, job chain or resubmit.
exec /datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u \
  -m geofusion.geographic_cue_pipeline --config "$SOURCE/configs/geographic_cue_pilot_20261210.json"
