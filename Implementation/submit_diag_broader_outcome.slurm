#!/bin/bash
# Submit from the Implementation folder, after "python diag_broader_outcome.py labels" on a login node:
#   cd Implementation && sbatch submit_diag_broader_outcome.slurm
# One array task per outcome definition; run "python diag_broader_outcome.py collect" when all three have finished.
#SBATCH --job-name=chd_outcome
#SBATCH --account=prismap-ai-core
#SBATCH --qos=prismap-ai-core
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/diag_broader_outcome_%A_%a.log
#SBATCH --error=logs/diag_broader_outcome_%A_%a.err

export PIP_CACHE_DIR="/blue/prismap-ai-core/Ahmed/.cache/pip"
export HF_HUB_CACHE="/blue/prismap-ai-core/Ahmed/.cache/huggingface"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run_chd_v7.py ] || { echo "Submit this job from the CHD Implementation folder" >&2; exit 1; }
DEFINITIONS=(chd broad strict)
/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/python -W ignore -u diag_broader_outcome.py run "${DEFINITIONS[$SLURM_ARRAY_TASK_ID]}"
