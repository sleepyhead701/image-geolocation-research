#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing workspace}"
: "${GEO_CODE_DIR:?Missing source snapshot}"
: "${GEO_OSV100K_DATA:?Missing spatial preparation output}"
: "${GEO_OSV100K_IMAGES:?Missing OSV train image directory}"
: "${GEO_OSV_BASELINE_EXTERNAL:?Missing frozen external baseline}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_OSV100K_DATA"
exec 9>"$GEO_OSV100K_DATA/.prepare.lock"
flock -n 9 || { echo '100k OSV preparation is already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_100k_data \
  --root "$GEO_ROOT" --images "$GEO_OSV100K_IMAGES" --output "$GEO_OSV100K_DATA" \
  --old-prepared "$GEO_CODE_DIR/artifacts/visual_split" \
  --baseline-external "$GEO_OSV_BASELINE_EXTERNAL" \
  --reuse-images "$GEO_ROOT/data/osv_adapt_images_20261120_131408"
