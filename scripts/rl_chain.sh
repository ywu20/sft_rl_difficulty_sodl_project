#!/bin/bash
# Queues a whole RL run (step 4): N training jobs one after another, a validation job after each,
# and step 0's validation right away. Any scripts/rl.py flags follow N:
#     bash scripts/rl_chain.sh 4 --mix 1-2
# Run it from the project folder on a login node (/scratch/yw6974/sft_rl_difficulty_sodl_project).
#
# Each training job starts once the one before it has ended, however it ended (afterany): finished
# its 7.5 h, cancelled, preempted or crashed. It resumes from the newest complete checkpoint, so a
# cancelled job loses at most the steps since its last save. A bug would make every later job fail
# within minutes: check the first job's log, and scancel the rest if it failed.
# A finished run writes DONE, so extra queued jobs exit at once. To add jobs, rerun this.

set -euo pipefail

if [[ $# -lt 1 || ! "$1" =~ ^[0-9]+$ ]]; then
    echo "usage: bash scripts/rl_chain.sh N_JOBS [scripts/rl.py flags...]" >&2
    exit 1
fi
n=$1
shift
cd "$(dirname "$0")/.."

submit() {  # prints the job id
    sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1
}

val0=$(submit scripts/rl_validate.sbatch "$@")
echo "step 0 validation: job $val0"

prev=""
for ((i = 1; i <= n; i++)); do
    if [[ -z "$prev" ]]; then
        train=$(submit scripts/rl.sbatch "$@")
    else
        train=$(submit --dependency=afterany:"$prev" scripts/rl.sbatch "$@")
    fi
    val=$(submit --dependency=afterany:"$train" scripts/rl_validate.sbatch "$@")
    echo "training job $i: $train, then validation: $val"
    prev=$train
done

echo "queued. Check with: squeue --me"
