#!/bin/bash
# Queues a whole RL run (step 4): N training jobs one after another, a validation job after each,
# and step 0's validation right away. Any scripts/rl.py flags follow N:
#     bash scripts/rl_chain.sh 4 --mix 1-2
# Run it from the project folder on a login node (/scratch/yw6974/sft_rl_difficulty_sodl_project).
#
# Each training job starts only if the one before it finished without an error (afterok); a job
# that hits its time limit saves first and exits cleanly, so the next one resumes. If a job fails,
# the rest of the chain is cancelled by Slurm (kill-on-invalid-dep): read its log, fix, rerun this.
# A finished run writes DONE, so extra queued jobs exit at once.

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
        train=$(submit --dependency=afterok:"$prev" scripts/rl.sbatch "$@")
    fi
    val=$(submit --dependency=afterany:"$train" scripts/rl_validate.sbatch "$@")
    echo "training job $i: $train, then validation: $val"
    prev=$train
done

echo "queued. Check with: squeue --me"
