#!/bin/bash
# Queues a whole RL run (step 4): N training jobs one after another, a validation job after each,
# and step 0's validation right away. Any scripts/rl.py flags follow N:
#     bash scripts/rl_chain.sh 4 --mix 1-2
# Run it from the project folder on a login node (e.g. /scratch/$USER/sft_rl_difficulty_sodl_project).
#
# Each training job starts once the one before it has ended, however it ended (afterany): finished
# its 7.5 h, cancelled, preempted or crashed. It resumes from the newest complete checkpoint, so a
# cancelled job loses at most the steps since its last save. A bug would make every later job fail
# within minutes: check the first job's log, and scancel the rest if it failed.
# A finished run writes DONE, so extra queued jobs exit at once. To add jobs, rerun this.
# Jobs are named after the run (rl_hard_1-2, val_hard_1-2, val0_hard_1-2; no --sft means medium), so
# squeue shows which run each job is, and a whole run can be cancelled by name. --mix is required.

set -euo pipefail

if [[ $# -lt 1 || ! "$1" =~ ^[0-9]+$ ]]; then
    echo "usage: bash scripts/rl_chain.sh N_JOBS [scripts/rl.py flags...]" >&2
    exit 1
fi
n=$1
shift
cd "$(dirname "$0")/.."

# The run, from the flags (scripts/rl.py's defaults: --sft medium), so squeue shows which run a job is:
# rl_hard_1-2 (training), val_hard_1-2 (validation), val0_hard_1-2 (step 0).
sft=medium
mix=""
reward=correct
args=("$@")
for ((j = 0; j < ${#args[@]}; j++)); do
    case "${args[j]}" in
        --sft) sft=${args[j + 1]:-$sft} ;;
        --sft=*) sft=${args[j]#--sft=} ;;
        --mix) mix=${args[j + 1]:-} ;;
        --mix=*) mix=${args[j]#--mix=} ;;
        --reward) reward=${args[j + 1]:-} ;;
        --reward=*) reward=${args[j]#--reward=} ;;
    esac
done
if [[ -z "$mix" ]]; then
    echo "pass --mix (e.g. --mix 1-2), so the jobs know which run they belong to" >&2
    exit 1
fi
run="${sft}_${mix}"
[[ "$reward" == "random" ]] && run="${run}_random"  # random-reward control: own folder and job names
echo "run: SFT-$sft x $mix, reward $reward (output/rl/sft_${run}/)"

submit() {  # prints the job id
    sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1
}

val0=$(submit --job-name="val0_$run" scripts/rl_validate.sbatch "$@")
echo "step 0 validation: job $val0 (val0_$run)"

prev=""
for ((i = 1; i <= n; i++)); do
    if [[ -z "$prev" ]]; then
        train=$(submit --job-name="rl_$run" scripts/rl.sbatch "$@")
    else
        train=$(submit --job-name="rl_$run" --dependency=afterany:"$prev" scripts/rl.sbatch "$@")
    fi
    val=$(submit --job-name="val_$run" --dependency=afterany:"$train" scripts/rl_validate.sbatch "$@")
    echo "training job $i: $train (rl_$run), then validation: $val (val_$run)"
    prev=$train
done

echo "queued. Check with: squeue --me -o \"%.10i %.16j %.8T %.30r\""
echo "cancel this whole run: scancel --name=rl_$run; scancel --name=val_$run; scancel --name=val0_$run"
