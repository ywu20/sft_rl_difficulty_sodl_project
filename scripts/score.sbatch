#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=score
#SBATCH --output=score_%j.log

cd /scratch/yw6974/sft_rl_difficulty_sodl_project
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c '
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  export CUDA_HOME=/usr/local/cuda
  jupyter nbconvert --to notebook --execute notebooks/difficulty_bins/scoring_gpu.ipynb \
    --output scoring_run.ipynb --ExecutePreprocessor.kernel_name=sodl --ExecutePreprocessor.timeout=-1
'
