#!/bin/bash
# Re-evaluation of every model on the final test set at pass@64 with temperature 1.0, top-p 1.0
# (the RL rollout sampling). One Slurm job per model; each runs scripts/eval.sbatch.
#
#     bash scripts/eval_t1.sh             # submit all 8 models
#     bash scripts/eval_t1.sh base rl_medium_1-2   # submit only these
#
# Results: output/test_pass64_t1/{name}/ (easy/medium/hard/never.parquet, summary.csv, settings.json).
# A job stopped by the 8 h limit continues where it stopped: run the same line again.
# Max tokens stays 4,096, as in RL training and the T 0.6 eval. Seed 1.
set -euo pipefail

OUT=output/test_pass64_t1
COMMON="--k 64 --temperature 1.0 --top-p 1.0 --max-tokens 4096 --seed 1 --out-dir $OUT"

ORDER=(base sft_medium sft_hard rl_medium_1-2 rl_medium_5-7 rl_hard_1-2 rl_hard_5-7 rl_medium_3-4)

model_of() {  # prints "repo subfolder" (subfolder may be empty)
  case "$1" in
    base)          echo "Qwen/Qwen3-1.7B-Base" ;;
    sft_medium)    echo "yuqing-wu/sodl-sft-medium checkpoint-120" ;;
    sft_hard)      echo "yuqing-wu/sodl-sft-hard checkpoint-120" ;;
    rl_medium_1-2) echo "yuqing-wu/sodl-rl-sft-medium-1-2 checkpoint-300" ;;  # checkpoint-300 = step 150
    rl_medium_5-7) echo "yuqing-wu/sodl-rl-sft-medium-5-7 checkpoint-300" ;;
    rl_hard_1-2)   echo "yuqing-wu/sodl-rl-sft-hard-1-2 checkpoint-300" ;;
    rl_hard_5-7)   echo "yuqing-wu/sodl-rl-sft-hard-5-7 checkpoint-300" ;;
    rl_medium_3-4) echo "yuqing-wu/sodl-rl-sft-medium-3-4 checkpoint-300" ;;
    *) return 1 ;;
  esac
}

names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${ORDER[@]}")
for name in "${names[@]}"; do
  model_of "$name" >/dev/null || { echo "unknown model $name (choose from ${ORDER[*]})"; exit 1; }
done
for name in "${names[@]}"; do
  read -r repo sub <<< "$(model_of "$name")"
  subarg=""
  [ -n "$sub" ] && subarg="--subfolder $sub"
  echo "submit $name: $repo $sub"
  sbatch --job-name="t1_$name" scripts/eval.sbatch --name "$name" --model "$repo" $subarg $COMMON
done
