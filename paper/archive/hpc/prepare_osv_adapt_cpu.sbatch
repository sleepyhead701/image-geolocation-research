#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing workspace}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_OSV_ADAPT_PREPARED:?Missing prepared output}"
: "${GEO_OSV_ADAPT_IMAGES:?Missing sample image directory}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_OSV_ADAPT_PREPARED"
exec 9>"$GEO_OSV_ADAPT_PREPARED/.prepare.lock"
flock -n 9 || { echo 'OSV adaptation preparation is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_spatial_data \
  --root "$GEO_OSV_ADAPT_IMAGES" --output "$GEO_OSV_ADAPT_PREPARED" \
  --train-source "$GEO_ROOT/data/osv_train_adapt_cff33609b56b" \
  --test-source "$GEO_ROOT/data/external_osv5m_cff33609b56b" \
  --old-root "$GEO_ROOT/data/compressed_dataset" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" --train-cap 1000 --val-cap 150
