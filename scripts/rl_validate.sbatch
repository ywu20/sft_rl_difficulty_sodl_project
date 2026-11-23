#!/bin/bash
# Validates an RL run's step 0 and every checkpoint not yet validated (step 4). Takes the same
# flags as the training job, so it finds the same run folder:
#     sbatch scripts/rl_validate.sbatch --mix 1-2
# Safe to submit any time: finished steps are skipped. ~20 min per checkpoint.
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --job-name=rl_val
#SBATCH --output=rl_val_%j.log

cd /scratch/yw6974/sft_rl_difficulty_sodl_project
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  export CUDA_HOME=/usr/local/cuda
  python -u scripts/rl_validate.py $*
"
