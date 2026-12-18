#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
: "${GEO_ROOT:?Missing workspace}"
: "${GEO_CODE_DIR:?Missing immutable source}"
: "${GEO_OSV100K_DATA:?Missing exact 100k/10k/10k OSV split}"
: "${GEO_OSV100K_IMAGES:?Missing OSV images}"
: "${GEO_OSV_NATIVE_OUTPUT:?Missing isolated native-pretrained output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_OSV_NATIVE_OUTPUT"
exec 9>"$GEO_OSV_NATIVE_OUTPUT/.train.lock"
flock -n 9 || { echo 'This original-pretrained OSV run is already active'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_pretrained_train \
  --root "$GEO_ROOT" --prepared "$GEO_OSV100K_DATA" --images "$GEO_OSV100K_IMAGES" \
  --models-root "$GEO_ROOT/models/foundation_v3" --output "$GEO_OSV_NATIVE_OUTPUT" --all-seeds
