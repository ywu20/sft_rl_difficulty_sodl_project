#!/bin/bash
# Downloads an RL run's inputs from Hugging Face into the folders scripts/rl.py reads by default:
#     bash scripts/rl_fetch.sh medium     # or: hard
# Gets the SFT model's checkpoint-120 (yuqing-wu/sodl-sft-{bin}) into output/sft_v2/{bin}/checkpoint-120
# and its re-scored problems (yuqing-wu/sodl-rescore-sft-{bin}) into output/rescore_sft_{bin}/.
# Run it on a login node (it needs internet, not a GPU). Skips files already there.

set -euo pipefail

bin=${1:-medium}
if [[ "$bin" != "medium" && "$bin" != "hard" ]]; then
    echo "usage: bash scripts/rl_fetch.sh medium|hard" >&2
    exit 1
fi

cd /scratch/yw6974/sft_rl_difficulty_sodl_project
singularity exec --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  set -e
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  hf download yuqing-wu/sodl-sft-$bin --include 'checkpoint-120/*' --local-dir output/sft_v2/$bin
  hf download yuqing-wu/sodl-rescore-sft-$bin problems.parquet settings.json \
      --repo-type dataset --local-dir output/rescore_sft_$bin
  python -c \"import pandas as pd; p = pd.read_parquet('output/rescore_sft_$bin/problems.parquet'); \
print(f'output/rescore_sft_$bin: {len(p):,} problems (the pilot was planned on 14,000)')\"
  ls output/sft_v2/$bin/checkpoint-120
"
