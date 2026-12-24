#!/bin/bash
# Survey-weights sensitivity analysis for Paper 1. Submit from the Implementation folder:
#   cd Implementation && sbatch submit_diag_survey_weights.slurm
#SBATCH --job-name=chd_weights
#SBATCH --account=prismap-ai-core
#SBATCH --qos=prismap-ai-core
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/diag_survey_weights_%j.log
#SBATCH --error=logs/diag_survey_weights_%j.err

export PIP_CACHE_DIR="/blue/prismap-ai-core/Ahmed/.cache/pip"
export HF_HUB_CACHE="/blue/prismap-ai-core/Ahmed/.cache/huggingface"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run_chd_v7.py ] || { echo "Submit this job from the CHD Implementation folder" >&2; exit 1; }
/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/python -W ignore -u diag_survey_weights.py
