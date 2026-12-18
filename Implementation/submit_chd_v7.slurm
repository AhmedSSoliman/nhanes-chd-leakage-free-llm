#!/bin/bash
# Submit from the Implementation folder (cd Implementation && sbatch submit_chd_v7.slurm). Slurm writes the log files
# relative to that folder, into logs/, and the job then runs from there, so no project path is hard-coded.
#SBATCH --job-name=chd_v7_bench
#SBATCH --account=prismap-ai-core
#SBATCH --partition=hpg-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/chd_v7_%j.log
#SBATCH --error=logs/chd_v7_%j.err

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

cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run_chd_v7.py ] || { echo "Submit this job from the CHD Implementation folder" >&2; exit 1; }
$ENV_PY -u run_chd_v7.py

# Automatically rebuild all 6 Word (.docx) manuscripts with the latest verified outputs
$ENV_PY ../Manuscripts/build_all_manuscripts_v7.py

echo "=== Finished CHD v7 Pipeline + Manuscripts at $(date) ==="
