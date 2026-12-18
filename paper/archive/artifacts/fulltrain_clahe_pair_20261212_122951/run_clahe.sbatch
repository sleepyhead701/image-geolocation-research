#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --time=20:00:00
#SBATCH --no-requeue
set -eo pipefail
source /datastore/binhvp/DinhThienPhuc/projects/geoguessr/hpc/environment.sh
set -u
cd /datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951
export PYTHONPATH=/datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951:/datastore/binhvp/DinhThienPhuc/envs/lt_soups_deps_20261201
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9>/datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951/pair_gpu.lock
flock -n 9
/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.fulltrain_clahe_schedule --pair /datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951/pair_manifest.json --mode clahe --action check-start
timeout --signal=TERM --kill-after=60s 18h /datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.fulltrain_clahe_study --config /datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951/study.json --mode clahe
/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.fulltrain_clahe_schedule --pair /datastore/binhvp/DinhThienPhuc/projects/fulltrain_clahe_pair_20261212_122951/pair_manifest.json --action release-second
