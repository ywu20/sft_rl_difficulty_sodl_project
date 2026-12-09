#!/bin/bash
# Uploads a finished RL run folder to Hugging Face (private model repo), without optimizer state:
#     bash scripts/rl_push.sh sft_medium_1-2
#     bash scripts/rl_push.sh sft_medium_1-2 output/rl_pilot     # the 1e-6 pilot
# Repo: yuqing-wu/sodl-rl-{run with _ as -}, e.g. sft_medium_1-2 -> yuqing-wu/sodl-rl-sft-medium-1-2
# (the names of the existing runs); sft_medium_5-7_random -> yuqing-wu/sodl-rl-sft-medium-5-7-random.
# Another account: set HF_USER, e.g. HF_USER=her-name bash scripts/rl_push.sh ... Uploads checkpoint-*/ (float32
# weights, ~7 GB each), rollouts/, val/, train.parquet, progress.txt, log_history.json, run_settings.json.
# Skips optimizer.pt (only the newest checkpoint has one; not needed after the run) and scheduler/rng state.
# Large: ~60-70 GB per run. If it's interrupted, rerun the same command and it resumes.
# Login node: needs internet, not a GPU. Needs `hf auth login` once.

set -euo pipefail

run=${1:?usage: bash scripts/rl_push.sh RUN_NAME [PARENT_DIR]}
parent=${2:-output/rl}
repo="${HF_USER:-yuqing-wu}/sodl-rl-${run//_/-}"

cd "$(dirname "$0")/.."  # the project folder
if [[ ! -d "$parent/$run" ]]; then
    echo "no folder $parent/$run" >&2
    exit 1
fi
singularity exec --bind /scratch /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
  set -e
  source .venv/bin/activate
  export HF_HOME=/scratch/$USER/hf_cache
  hf upload $repo $parent/$run . --repo-type model --private \
      --exclude '*/optimizer.pt' --exclude '*/scheduler.pt' --exclude '*/rng_state*.pth' \
      --commit-message 'RL run $run'
  echo uploaded to $repo
"
