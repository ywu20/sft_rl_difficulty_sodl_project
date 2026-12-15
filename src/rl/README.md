# RL

Re-score new problems with each SFT model, then train GRPO on problems of one difficulty bin, starting from SFT-medium (bins 1-2, 3-4, 5-7) or SFT-hard (bins 1-2, 5-7). One extra run on SFT-medium × 5-7 uses a random reward as a control.

## Settings

**Re-scoring**

| Setting | Value |
|---|---|
| Models | SFT-medium and SFT-hard, `checkpoint-120` |
| Problems | 14,000 new problems (10,001-24,000 of the same shuffled DeepScaleR order) |
| Answers per problem | 10 |
| Temperature / top-p | 1.0 / 1.0 (same as the RL rollouts) |
| Max tokens | 4,096 |
| Bins (correct out of 10) | 1-2, 3-4, 5-7; each score gets an equal share of the bin |
| Training problems per run | 1,000 |
| Validation set | 500 problems per SFT model, 50 for each score 1-10 of that model's scores |
| Seed | 0 |

**GRPO**

| Setting | Value |
|---|---|
| Trainer | TRL `GRPOTrainer`, vLLM colocated on one A100 |
| Loss | Dr. GRPO (rewards not scaled by the group's std) |
| KL penalty | none (β = 0) |
| Clip ε | 0.2 / 0.28 (clip-higher) |
| Learning rate | 3e-6, constant, no warmup |
| Optimizer | AdamW 8-bit, weight decay 0 |
| Gradient clipping | 1.0 |
| Problems per step × answers per problem | 64 × 8 = 512 answers, 2 updates of 256 |
| Temperature / top-p | 1.0 / 1.0 |
| Max tokens | 4,096 |
| Reward | 1 if correct, else 0; cut-off answers get 0 and stay in the loss |
| Random-reward control | reward 1 with probability 0.5, any answer (cut-off answers still 0) |
| Steps | 150 (`checkpoint-300`; TRL counts 2 updates per step) |
| Precision | float32 weights, bf16 compute |
| Validation | every 20 steps: 500 problems × 8 answers, temperature 0.6, top-p 0.95 |
| Seed | 0 |

## Method

**Re-scoring and problem selection**

1. **Re-score** 14,000 new problems with each SFT model: the difficulty-bins script with the SFT checkpoint, 10 answers per problem at temperature 1.0 (`--no-splits`, so only the count of correct answers is kept).
2. **Pick training problems** (`pick`): for a bin such as 1-2, take an equal share of problems from each score (500 scoring 1, 500 scoring 2), each score drawn with its own fixed seed. 1,000 problems per run, saved as `train.parquet` on the first job and never redrawn.
3. **Validation set:** for each SFT model, 50 problems of every score 1-10 from its own scores, drawn once and shared by all runs from that model. Training problems are drawn from the rest, so the two never overlap.

**One rollout step**

1. Take 64 of the 1,000 training problems.
2. Generate 8 answers to each with the current model (vLLM on the same GPU): 512 answers.
3. **Reward** (`make_reward`): 1 if the last `\boxed{}` is correct, else 0; an answer cut off at 4,096 tokens gets 0. In the random-reward control, every answer that isn't cut off gets 1 with probability 0.5.
4. **Advantage:** reward minus the mean reward of the problem's 8 answers (not divided by the std). If all 8 get the same reward, the problem gives no signal that step.
5. **Update:** the Dr. GRPO loss (token sum divided by batch size × max length) in 2 optimizer updates of 256 answers; each answer is used once.
6. Every answer is saved to `rollouts/step_*.parquet`, and a checkpoint every 20 steps.

**Validation** runs as separate jobs on saved checkpoints (step 0 and every 20 steps): 8 answers per validation problem at temperature 0.6, never changing the weights.

## Run

On an A100, after `pip install -r requirements-gpu.txt`.

Re-score the problems with each SFT model (likewise with `medium`):

```bash
python scripts/difficulty_bins.py --model output/sft_v2/hard/checkpoint-120 --temperature 1.0 --top-p 1.0 --skip 10000 --n 14000 --no-splits --out-dir output/rescore_sft_hard
```

Or download our SFT checkpoint and re-scoring instead (likewise with `hard`):

```bash
hf download yuqing-wu/sodl-sft-medium --include 'checkpoint-120/*' --local-dir output/sft_v2/medium
```

```bash
hf download yuqing-wu/sodl-rescore-sft-medium problems.parquet settings.json --repo-type dataset --local-dir output/rescore_sft_medium
```

One GRPO run (here SFT-hard on bin 1-2; `--sft` defaults to medium):

```bash
python scripts/rl.py --sft hard --mix 1-2
```

The random-reward control:

```bash
python scripts/rl.py --mix 5-7 --reward random
```

Validate a run's checkpoints (same flags as the run):

```bash
python scripts/rl_validate.py --sft hard --mix 1-2
```

The other settings above are the scripts' defaults. A run writes to `output/rl/sft_{sft}_{bin}/` and resumes from its newest checkpoint if restarted. On Slurm, `bash scripts/rl_chain.sh 5 --sft hard --mix 1-2` queues a whole run: 5 training jobs of 7.5 hours back to back, each followed by validation.

## Files

| File | What it does |
|---|---|
| `src/rl/rl.py` | picks problems per bin, the validation set, the reward |
| `scripts/rl.py` | one GRPO run |
| `scripts/rl_validate.py` | validates a run's checkpoints |
| `scripts/rl.sbatch`, `scripts/rl_validate.sbatch`, `scripts/rl_chain.sh` | the Slurm jobs we used |
| `scripts/rl_fetch.sh`, `scripts/rl_push.sh` | download a run's inputs from / upload a run to Hugging Face (on our cluster) |
| `notebooks/rl/` | re-scoring analysis, training and validation curves, zero-advantage groups |
