#!/bin/bash
set -eo pipefail
source /datastore/binhvp/DinhThienPhuc/projects/geoguessr/hpc/environment.sh
set -u
cd /datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729
export PYTHONPATH=/datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
exec /datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python -u -m geofusion.candidate_schedule --chain /datastore/binhvp/DinhThienPhuc/projects/candidate_study_20261212_154729/chain_manifest.json --action release-ready >> /datastore/binhvp/DinhThienPhuc/runs/candidate_study_20261212_154729/release_checks.log 2>&1
