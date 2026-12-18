#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-23:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append

set -euo pipefail
: "${GEO_ROOT:?Missing authorized workspace}"
: "${GEO_CODE_DIR:?Missing immutable source}"
: "${GEO_OSV_BEST_OUTPUT:?Missing isolated output}"
: "${GEO_OSV100K_DATA:?Missing sealed OSV split}"
: "${GEO_OSV100K_IMAGES:?Missing OSV image directory}"
: "${GEO_OSV_REFERENCE:?Missing prior OSV metrics reference}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_OSV_BEST_OUTPUT"
exec 9>"$GEO_OSV_BEST_OUTPUT/.train.lock"
flock -n 9 || { echo 'This OSV best-settings run is already active'; exit 1; }
child_pid=''
request_resume() {
  [[ "${SLURM_JOB_NAME:-}" == 'phucdt_osv_best' && "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || exit 90
  trap '' USR1
  if [[ -n "$child_pid" ]]; then
    kill -TERM "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  echo "Requeue own Slurm job $SLURM_JOB_ID before wall-time limit; keep committed checkpoints and caches"
  trap - TERM
  scontrol requeue "$SLURM_JOB_ID" || exit 91
  # Never report success for an incomplete run while Slurm terminates this batch.
  while true; do sleep 1; done
}
trap request_resume USR1
"$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.osv_best_train \
  --root "$GEO_ROOT" --prepared "$GEO_OSV100K_DATA" --images "$GEO_OSV100K_IMAGES" \
  --models-root "$GEO_ROOT/models/foundation_v3" --output "$GEO_OSV_BEST_OUTPUT" \
  --reference-output "$GEO_OSV_REFERENCE" &
child_pid=$!
set +e
wait "$child_pid"
status=$?
set -e
exit "$status"
