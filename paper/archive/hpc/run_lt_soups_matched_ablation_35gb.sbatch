#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-23:00:00
#SBATCH --chdir=/datastore/binhvp/DinhThienPhuc
set -eo pipefail
: "${GEO_ROOT:?Missing root}"
: "${GEO_CODE_DIR:?Missing new source snapshot}"
: "${GEO_ABLATION_KIND:?Missing ablation kind}"
: "${GEO_ABLATION_OUTPUT:?Missing isolated output}"
source "$GEO_ROOT/projects/geoguessr/hpc/environment.sh"
export PYTHONPATH="$GEO_CODE_DIR:$GEO_ROOT/envs/lt_soups_deps_20261201${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$GEO_ABLATION_KIND" in
 full_train) CONFIG=lt_soups_full_train_ema_tau05.json; SUBSETS=matched_ablation_full_subsets ;;
 random) CONFIG=lt_soups_random_tau05.json; SUBSETS=matched_ablation_random_subsets ;;
 *) echo 'Invalid ablation kind'; exit 1 ;;
esac
cd "$GEO_CODE_DIR"
mkdir -p "$GEO_ABLATION_OUTPUT"
exec 9>"$GEO_ABLATION_OUTPUT/.run.lock"
flock -n 9 || { echo 'Output already running'; exit 1; }
exec "$GEO_ROOT/envs/foundation_v3/bin/python" -u -m geofusion.lt_soups_ablations \
 --kind "$GEO_ABLATION_KIND" --root "$GEO_ROOT" \
 --prepared "$GEO_CODE_DIR/artifacts/streetclip_visual_split_20261110" \
 --models-root "$GEO_ROOT/models/foundation_v3" \
 --frozen-cache "$GEO_ROOT/runs/streetclip_extensions_20261112_141508/resolution672/features" \
 --baseline "$GEO_ROOT/runs/geobench_20261121_143145/ours" \
 --subsets "$GEO_CODE_DIR/artifacts/$SUBSETS" --config "$GEO_CODE_DIR/configs/$CONFIG" \
 --reference-config "$GEO_CODE_DIR/configs/lt_soups_classifier_tau05.json" \
 --reference-run "$GEO_ROOT/runs/lt_soups_tau05_reranker_20261203_155325" --output "$GEO_ABLATION_OUTPUT"
