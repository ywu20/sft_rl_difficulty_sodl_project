#!/bin/bash
# One SFT run: sbatch scripts/sft.sbatch medium   (bin = easy, medium or hard)
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --job-name=sft
#SBATCH --output=sft_%x_%j.log

BIN=${1:?usage: sbatch scripts/sft.sbatch easy|medium|hard}
cd /scratch/yw6974/sft_rl_difficulty_sodl_project
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  export CUDA_HOME=/usr/local/cuda
  python -u scripts/sft.py --bin $BIN --batch-size 2 --grad-accum 8
"
