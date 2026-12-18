#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
mkdir -p "$GEO_OSV_ADAPT_OUTPUT"
exec 9>"$GEO_OSV_ADAPT_OUTPUT/.aggregate.lock"
flock -n 9 || { echo 'Adaptation aggregation is already running'; exit 1; }
exec bash "$GEO_CODE_DIR/hpc/run_osv_adapt.sh" --aggregate
