#!/bin/bash
#SBATCH --job-name=chd_v7_bench
#SBATCH --account=prismap-ai-core
#SBATCH --partition=hpg-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation/chd_v7_%j.log
#SBATCH --error=/home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation/chd_v7_%j.err

export PIP_CACHE_DIR="/blue/prismap-ai-core/Ahmed/.cache/pip"
export HF_HUB_CACHE="/blue/prismap-ai-core/Ahmed/.cache/huggingface"
mkdir -p "$PIP_CACHE_DIR" "$HF_HUB_CACHE"

set -euo pipefail
echo "=== Starting CHD v7 Pipeline on $(hostname) at $(date) ==="
nvidia-smi

ENV_PY=/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/python
ENV_PIP=/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env/bin/pip

# Ensure required classical ML & stats packages are installed
$ENV_PY -c "import xgboost, shap, imblearn, statsmodels, seaborn" 2>/dev/null || \
    $ENV_PIP install --quiet xgboost shap imbalanced-learn statsmodels seaborn

export MPLBACKEND=Agg
export CHD_LLM_ENGINE=hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Implementation
$ENV_PY -u run_chd_v7.py

# Automatically rebuild all 6 Word (.docx) manuscripts with the latest verified outputs
$ENV_PY /home/ahmed.soliman/blue_prismap-ai-core/Ahmed/DigitalTwins/MDT/CHD/Manuscripts/build_all_manuscripts_v7.py

echo "=== Finished CHD v7 Pipeline + Manuscripts at $(date) ==="
