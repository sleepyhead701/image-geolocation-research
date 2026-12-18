#!/usr/bin/env bash
#SBATCH --job-name=phucdt_geofusion35
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --chdir=/datastore/binhvp/phucdt
#SBATCH --output=/datastore/binhvp/phucdt/logs/geofusion_%j.out
#SBATCH --error=/datastore/binhvp/phucdt/logs/geofusion_%j.err

set -eo pipefail
# Slurm reads only this file's SBATCH header. The shared pipeline is then run
# by Bash, so its own SBATCH comments do not change the allocation above.
exec /bin/bash /datastore/binhvp/phucdt/projects/geoguessr/hpc/train_full.sbatch
