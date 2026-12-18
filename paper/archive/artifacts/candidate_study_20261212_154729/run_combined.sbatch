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
cd /datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729
export PYTHONPATH=/datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729:/datastore/binhvp/DinhThienPhuc/envs/lt_soups_deps_20261201
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
exec 9>/datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729/study_allocation.lock
flock -n 9
/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.candidate_schedule --chain /datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729/chain_manifest.json --mode combined --action check-start
timeout --signal=TERM --kill-after=60s 18h /datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.candidate_study --config /datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729/study.json --mode combined
