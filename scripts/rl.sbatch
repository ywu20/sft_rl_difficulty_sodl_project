#!/bin/bash
# One GRPO training job (step 4). Takes scripts/rl.py's flags:
#     sbatch scripts/rl.sbatch --mix 1-2
# It saves and stops by itself before --stop-after-hours (7.5 h, under the 8 h limit below);
# submitting the same command again resumes. scripts/rl_chain.sh queues a whole run.
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=rl
#SBATCH --output=rl_%j.log

# The project folder: where the job was submitted from (run sbatch from the project folder),
# else /scratch/$USER/sft_rl_difficulty_sodl_project. Works on anyone's account.
PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$PROJECT/scripts/rl.py" ]] || PROJECT="/scratch/$USER/sft_rl_difficulty_sodl_project"
cd "$PROJECT"
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  source .venv/bin/activate
  export HF_HOME=/scratch/$USER/hf_cache
  export CUDA_HOME=/usr/local/cuda
  nvidia-smi --query-gpu=name,memory.total --format=csv
  python -u scripts/rl.py $*
"
