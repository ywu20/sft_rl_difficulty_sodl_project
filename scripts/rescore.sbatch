#!/bin/bash
# Scores the rest of the RL problem pool on one SFT model (step 4, needed for the 5-6 bin):
#     sbatch scripts/rescore.sbatch medium     # or: hard
# Problems 10,001-29,129 of the shuffled DeepScaleR order (--skip 10000 --n 19129, the end of the dataset),
# 10 tries at T 1.0, top-p 1.0, as in the first 14,000. ~4.3 GPU-h if the first 14,000 are reused.
#
# Before the first submit, on a login node (needs internet), get the old results back as chunks, or the
# job redoes all 19,129 problems (~16 GPU-h):
#     bash scripts/rl_fetch.sh medium
#     bash scripts/rescore_prepare.sh medium
# The log should say "skip ... (already done)" for chunks 0000-0027.
# This rewrites output/rescore_sft_{bin}/problems.parquet; don't rerun rl_fetch.sh afterwards (it
# would bring back the 14,000-problem file).
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=rescore
#SBATCH --output=rescore_%j.log

bin=${1:-medium}
if [[ "$bin" != "medium" && "$bin" != "hard" ]]; then
    echo "usage: sbatch scripts/rescore.sbatch medium|hard" >&2
    exit 1
fi

cd /scratch/yw6974/sft_rl_difficulty_sodl_project
n_chunks=$(ls output/rescore_sft_$bin/responses/chunk_*.parquet 2>/dev/null | wc -l)
if [[ "$n_chunks" -lt 28 ]]; then
    echo "only $n_chunks chunks in output/rescore_sft_$bin/responses (expected 28): run scripts/rescore_prepare.sh $bin first" >&2
    exit 1
fi
singularity exec --nv --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  export CUDA_HOME=/usr/local/cuda
  python -u scripts/difficulty_bins.py --model output/sft_v2/$bin/checkpoint-120 \
      --temperature 1.0 --top-p 1.0 --skip 10000 --n 19129 --no-splits --out-dir output/rescore_sft_$bin
"
