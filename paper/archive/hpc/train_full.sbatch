#!/usr/bin/env bash
#SBATCH --job-name=phucdt_geofusion
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=2-23:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/geofusion_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/geofusion_%j.err

set -eo pipefail
source /datastore/binhvp/phucdt/projects/geoguessr/hpc/environment.sh
exec 9>"$PHUCDT_ROOT/runs/full_pipeline.lock"
flock -n 9 || { echo 'Another full-pipeline job already owns this output directory'; exit 1; }
source "$PHUCDT_ROOT/envs/fusion/bin/activate"
cd "$PHUCDT_ROOT/projects/geoguessr"
printf 'Job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python hpc/prepare_server.py
python -m geofusion.detector \
    --source "$PHUCDT_ROOT/data/gtsdb_raw" --prepared "$PHUCDT_ROOT/data/gtsdb_yolo" \
    --output "$PHUCDT_ROOT/runs/sign_detector" --weights "$PHUCDT_ROOT/models/yolo11n.pt" \
    --epochs 80 --batch-size 8
python -m geofusion.cache \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" --prepared artifacts/baseline124 \
    --detector "$PHUCDT_ROOT/runs/sign_detector/weights/best.pt" \
    --output "$PHUCDT_ROOT/data/fusion_features_v1" --batch-size 4
python -m geofusion.train \
    --data-root "$PHUCDT_ROOT/data/compressed_dataset" --prepared artifacts/baseline124 \
    --features "$PHUCDT_ROOT/data/fusion_features_v1/features.npz" \
    --config configs/fusion_hpc.json --output "$PHUCDT_ROOT/runs/fusion_v1" --resume
cp "$PHUCDT_ROOT/data/fusion_features_v1/features.json" "$PHUCDT_ROOT/runs/fusion_v1/features_provenance.json"
DEMO_IMAGE=$(python -c 'from geobaseline.io import load_prepared; _,r,_,_=load_prepared("artifacts/baseline124"); print(next(x["relative_path"] for x in r if x["split"]=="test" and x["label"]=="Vietnam"))')
python -m geofusion.predict \
    --image "$PHUCDT_ROOT/data/compressed_dataset/$DEMO_IMAGE" \
    --checkpoint "$PHUCDT_ROOT/runs/fusion_v1/best.pt" \
    --detector "$PHUCDT_ROOT/runs/sign_detector/weights/best.pt" \
    --output "$PHUCDT_ROOT/runs/fusion_v1/demo"
printf 'Full pipeline complete. Results: %s\n' "$PHUCDT_ROOT/runs/fusion_v1/test/metrics.json"
