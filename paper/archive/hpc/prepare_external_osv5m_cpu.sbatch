#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing authorized workspace}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_EXTERNAL_DATA:?Missing pinned OSV test data}"
: "${GEO_EXTERNAL_PREPARED:?Missing isolated prepared directory}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_EXTERNAL_PREPARED"
exec 9>"$GEO_EXTERNAL_PREPARED/.prepare.lock"
flock -n 9 || { echo 'External preparation is already running'; exit 1; }
test -f "$GEO_EXTERNAL_DATA/downloads_verified.json"
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.external_dedup \
  --external "$GEO_EXTERNAL_DATA" --old-root "$GEO_ROOT/data/compressed_dataset" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" --workers 8 --output "$GEO_EXTERNAL_PREPARED"
