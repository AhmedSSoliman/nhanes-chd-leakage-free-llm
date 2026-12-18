#!/bin/bash
#SBATCH --job-name=chd_ss_select
#SBATCH --account=prismap-ai-core
#SBATCH --qos=prismap-ai-core
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation/diag_small_sample_%j.log
#SBATCH --error=/home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation/diag_small_sample_%j.err

export PIP_CACHE_DIR="/blue/prismap-ai-core/Ahmed/.cache/pip"
export HF_HUB_CACHE="/blue/prismap-ai-core/Ahmed/.cache/huggingface"
export MPLBACKEND=Agg
cd /home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation
/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/python -W ignore -u diag_small_sample_selection.py
