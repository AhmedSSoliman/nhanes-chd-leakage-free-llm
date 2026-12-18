#!/bin/bash
# Submit from the Implementation folder (cd Implementation && sbatch submit_diag_yesno.slurm). Slurm writes the log files
# relative to that folder, into logs/, and the job then runs from there, so no project path is hard-coded.
#SBATCH --job-name=chd_yesno_diag
#SBATCH --account=prismap-ai-core
#SBATCH --partition=hpg-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/diag_yesno_%j.log
#SBATCH --error=logs/diag_yesno_%j.err

export PIP_CACHE_DIR="/blue/prismap-ai-core/Ahmed/.cache/pip"
export HF_HUB_CACHE="/blue/prismap-ai-core/Ahmed/.cache/huggingface"
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -euo pipefail
echo "=== CHD Yes/No mass diagnostic on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run_chd_v7.py ] || { echo "Submit this job from the CHD Implementation folder" >&2; exit 1; }
/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/python -u diag_yesno_mass.py
echo "=== Finished at $(date) ==="
