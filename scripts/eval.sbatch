#!/bin/bash
# Evaluates one model on the final test set (step 5). Passes every flag to scripts/eval_pass_k.py:
#     sbatch scripts/eval.sbatch --name rl_medium_1-2_s150 --model yuqing-wu/sodl-rl-sft-medium-1-2 --subfolder checkpoint-300 --k 256
#     sbatch scripts/eval.sbatch --name base --model Qwen/Qwen3-1.7B-Base --k 32 --levels never_leftover
# Saves every --chunk problems (default 20); if the 8 h limit stops it, submit the same command again
# and it continues. Needs `hf auth login` once (the test set repo is private).
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=eval
#SBATCH --output=eval_%j.log

# The project folder: where the job was submitted from (run sbatch from the project folder),
# else /scratch/$USER/sft_rl_difficulty_sodl_project. Works on anyone's account.
PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$PROJECT/scripts/rl.py" ]] || PROJECT="/scratch/$USER/sft_rl_difficulty_sodl_project"
cd "$PROJECT"
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  source .venv/bin/activate
  export HF_HOME=/scratch/$USER/hf_cache
  export CUDA_HOME=/usr/local/cuda
  python -u scripts/eval_pass_k.py $*
"
