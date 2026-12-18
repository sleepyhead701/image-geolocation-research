#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2%1
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc

set -eo pipefail
seeds=(406 407 408)
: "${SLURM_ARRAY_TASK_ID:?Missing seed array index}"
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
mkdir -p "$GEO_OSV_ADAPT_OUTPUT/seed_$seed"
exec 9>"$GEO_OSV_ADAPT_OUTPUT/seed_$seed/.train.lock"
flock -n 9 || { echo 'This adaptation seed is already running'; exit 1; }
exec bash "$GEO_CODE_DIR/hpc/run_osv_adapt.sh" --seed "$seed"
