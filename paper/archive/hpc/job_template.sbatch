#!/usr/bin/env bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --job-name=tenban_train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

source /etc/profile.d/modules.sh
module load slurm/slurm/25.05 python312

if [[ $# -eq 0 ]]; then
    echo 'Usage: sbatch job_template.sbatch train.py [arguments]'
    exit 2
fi

# Submit from the project directory. JOB_PYTHON can select an existing venv.
job_python="${JOB_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$job_python" ]]; then
    echo "Python environment not found: $job_python"
    exit 1
fi

export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TMPDIR="$PWD/.tmp"
export JOB_RUN_DIR="$PWD/runs/$SLURM_JOB_ID"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$JOB_RUN_DIR"

echo "Job $SLURM_JOB_ID on $(hostname)"
echo "Python: $job_python"
echo "Run directory: $JOB_RUN_DIR"
nvidia-smi -L

exec srun "$job_python" -u "$@"
