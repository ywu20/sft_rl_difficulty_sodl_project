#!/bin/bash
# Gets an SFT model's first re-scoring back as chunks, so scripts/rescore.sbatch reuses it:
#     bash scripts/rescore_prepare.sh medium     # or: hard
# Downloads responses.parquet and problems_raw.parquet from yuqing-wu/sodl-rescore-sft-{bin} (~200 MB)
# and splits them into output/rescore_sft_{bin}/responses/chunk_*.parquet. Run rl_fetch.sh first (it
# gets settings.json and the checkpoint). Login node: needs internet, not a GPU. Safe to rerun.

set -euo pipefail

bin=${1:-medium}
if [[ "$bin" != "medium" && "$bin" != "hard" ]]; then
    echo "usage: bash scripts/rescore_prepare.sh medium|hard" >&2
    exit 1
fi

cd /scratch/yw6974/sft_rl_difficulty_sodl_project
singularity exec --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  set -e
  source .venv/bin/activate
  export HF_HOME=/scratch/yw6974/hf_cache
  hf download yuqing-wu/sodl-rescore-sft-$bin responses.parquet problems_raw.parquet \
      --repo-type dataset --local-dir output/rescore_sft_$bin
  python scripts/rescore_restore_chunks.py output/rescore_sft_$bin
"
