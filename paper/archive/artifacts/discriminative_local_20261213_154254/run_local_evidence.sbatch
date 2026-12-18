#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --no-requeue
set -eo pipefail
source /datastore/binhvp/DinhThienPhuc/projects/geoguessr/hpc/environment.sh
set -u
cd /datastore/binhvp/DinhThienPhuc/projects/discriminative_local_20261213_154254
export PYTHONPATH=/datastore/binhvp/DinhThienPhuc/projects/discriminative_local_20261213_154254:/datastore/binhvp/DinhThienPhuc/envs/lt_soups_deps_20261201
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec 9>/datastore/binhvp/DinhThienPhuc/projects/discriminative_local_20261213_154254/allocation.lock
flock -n 9
/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.discriminative_local_job_guard --manifest /datastore/binhvp/DinhThienPhuc/projects/discriminative_local_20261213_154254/submission.json
timeout --signal=TERM --kill-after=60s 18h /datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.discriminative_local_study --config /datastore/binhvp/DinhThienPhuc/projects/discriminative_local_20261213_154254/study.json
