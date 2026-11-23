# RL

Step 4: GRPO on problems of different difficulty, starting from each SFT model.

**Status:** the 1e-6 pilot ran to step 66 (2026-11-23) and showed that 1e-6 is too slow for a short run (see "Learning-rate pilot" below). Final runs use 3e-6 and 150 steps; SFT-medium × 1-2 at 3e-6 comes first and counts as the final run for that cell. Tests pass (`tests/test_rl.py`).

## Files

| File | What it does |
|---|---|
| `src/rl/rl.py` | picks problems by score mix; the locked validation set; the reward (also saves every rollout); checkpoint pruning; callbacks (stop before the time limit, `progress.txt`) |
| `scripts/rl.py` | one GRPO run (TRL `GRPOTrainer`, vLLM on the same GPU); checks the settings and the first batch before training; resumes from the newest checkpoint |
| `scripts/rl_validate.py` | validates step 0 and every new checkpoint on the validation set; writes `val/val.json` |
| `scripts/rl.sbatch`, `scripts/rl_validate.sbatch` | the cluster jobs (8 h and 4 h) |
| `scripts/rl_chain.sh` | queues a whole run: N training jobs in a row, a validation job after each, and step 0 right away |
| `scripts/rl_fetch.sh` | downloads a run's inputs from Hugging Face: `checkpoint-120` into `output/sft_v2/{bin}/`, the re-scored problems into `output/rescore_sft_{bin}/` |
| `notebooks/rl/data_analysis.ipynb` | the SFT models' re-scoring: score spread, bin sizes, agreement, cut-offs |
| `notebooks/rl/pilot_curves.ipynb` | check-in plots: training log and validation curve, with a "flat since step N" check |
| `tests/test_rl.py` | tests without a GPU, TRL or internet |

## Running a run

Once, on the cluster: `pip install bitsandbytes` in the project environment (8-bit AdamW), then `pip check`. TRL should be 1.17.x, the version the code was checked against. Then, on a login node, `bash scripts/rl_fetch.sh medium` (and `hard`) downloads the inputs.

`--sft medium|hard` picks the starting SFT model and, with it, its re-scoring, its validation set and the run folder (`output/rl/sft_{sft}_{mix}/`). Defaults: 3e-6, 150 steps. 150 steps at ~13 min per step is about 5 jobs of 8 h.

1. **A whole run** (training jobs back to back, a validation job after each):
   ```bash
   bash scripts/rl_chain.sh 5 --mix 1-2
   ```
   ```bash
   bash scripts/rl_chain.sh 5 --sft hard --mix 1-2
   ```
   The other cells: `--mix 3-4` (and `--mix 5-6` after the extra scoring), with or without `--sft hard`.
2. **First job's log** (`rl_<job id>.log`, within its first ~30 minutes): `settings check OK` and `first-batch check OK`. A failed check stops the job with the reason. After a few rollout steps, `progress.txt` shows minutes per step and peak memory (over ~34 GB: stop and rerun with `--micro-batch 1` in a new `--run-dir`).
3. **Check-ins** (once or twice a day):
   ```bash
   squeue --me
   ```
   ```bash
   tail -3 output/rl/sft_medium_1-2/progress.txt
   ```
   then run `notebooks/rl/pilot_curves.ipynb`. Stop early (`scancel` the queued jobs) once the 1-2 curve is flat over 3 checkpoints (±0.02 pass@1).

**Cancelled or preempted jobs:** each training job starts once the one before it ends, however it ended, and resumes from the newest complete checkpoint (one with `trainer_state.json`, which the Trainer writes last). A cancelled job loses at most the steps since its last save. To add jobs or restart the chain, rerun `rl_chain.sh` with the same flags. Validation jobs also run after a cancelled job, and skip anything already done.

Any `scripts/rl.py` flag can follow the script name in these commands. A resumed job must use the same flags as the run's first job (checked against `run_settings.json`; only `--stop-after-hours` and `--report-to` may change).

**Outputs** in `output/rl/sft_{sft}_{mix}/`: `train.parquet` (the training problems, locked), `run_settings.json`, `checkpoint-*/` (every 20 rollout steps, float32; only the newest keeps `optimizer.pt`), `rollouts/step_*.parquet` (every answer: problem id, answer, reward, length, cut off), `progress.txt` (one line per rollout step), `log_history.json`, `val/` (answers per validated step and `val.json`), `DONE` when finished. Step 0 (the SFT model before RL) is validated once per SFT model and shared: the first run saves it as `output/rl_val/sft_{sft}_step0.parquet`, and later runs copy it if the model and sampling settings match.

**Validating early:** the chain validates after each 8-hour job. To see a checkpoint sooner, submit a validation job with the run's flags once the checkpoint exists, e.g. `sbatch scripts/rl_validate.sbatch --mix 1-2`. TRL counts optimizer updates, 2 per rollout step: `checkpoint-40` is rollout step 20.

## Design

- **Starting points:** SFT-medium and SFT-hard (`checkpoint-120`, the end of epoch 2, of each; chosen in the midterm pilot).
- **Learning-rate pilot (1e-6, `output/rl_pilot/sft_medium_1-2/`, steps 0-66, then stopped):** ~13 min per step, 42 GB peak memory. Training reward rose slightly (0.143 for steps 1-40, 0.155 for 46-66), but validation pass@1 on the 1-2 bin didn't move beyond noise (0.119 at step 0; 0.138, 0.130, 0.135 at steps 20, 40, 60; ±0.016), and the other bins stayed flat. Answers grew longer on validation (1-2 cut off at 4,096: 28% → 35%), and entropy rose (0.21 → ~0.26). Clip ratio stayed 0. Published runs at 1e-6 train for hundreds to thousands of steps; our budget allows 100-200. So the final runs use 3e-6, and 150 steps. Report the 1e-6 run as the learning-rate pilot.
- **SFT-medium × 1-2 at 3e-6 is the first final run.** Check it at steps 20-40 before starting the rest: 1-2 validation rising, the other bins steady (within ~0.03), entropy under ~0.35, cut-off not rising past ~40%. If it's unstable, drop to 2e-6.
- **RL bins per starting point:** 3, from 1-2, 3-4 and 5-6 (or 5-7 at the top), so 6 runs. Decided after more scoring (below).
- **Later, if budget allows:** a third branch, SFT on never-solved problems, then the same RL bins.

## Problems for RL

- **New problems only,** scored on each SFT model: problems 10,001-24,000 of the shuffled DeepScaleR order (`--skip 10000 --n 14000`). None overlap with step 1 (1-8,500) or the evaluation block (8,501-10,000); see "Problem blocks" in the top-level README.
- **Scoring:** 10 tries per problem at **temperature 1.0, top-p 1.0**, the same as the RL rollouts. Both SFT models score the same problems:
  ```bash
  python scripts/difficulty_bins.py --model output/sft_v2/hard/checkpoint-120 --temperature 1.0 --top-p 1.0 \
      --skip 10000 --n 14000 --no-splits --out-dir output/rescore_sft_hard
  ```
- **Scored so far: 14,000** (done 2026-11-19; Hugging Face: `yuqing-wu/sodl-rescore-sft-medium`, `yuqing-wu/sodl-rescore-sft-hard`). Counts per score, SFT-medium / SFT-hard:

  | Score | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | SFT-medium | 5,367 | 1,857 | 1,169 | 796 | 646 | 613 | 503 | 483 | 531 | 603 | 1,432 |
  | SFT-hard | 5,319 | 1,960 | 1,166 | 821 | 623 | 579 | 510 | 489 | 529 | 619 | 1,385 |

  pass@1 at T 1.0: 30.4% / 30.2%; pass@10: 61.7% / 62.0%.
- **More scoring planned:** the remaining 5,129 problems (`--n 19129`, the end of the dataset; finished chunks are reused), ~4.3 GPU-h per model. With 1,000 train + 200 test + 50 validation per score, score 6 is short now (503 / 510 against 650 needed for a 5-6 bin) and should reach ~690 after. A 5-7 bin needs ~434 per score after validation takes 50; score 7 has 433 / 439 left now, ~610 after.
- **Bins are "correct out of 10" on the SFT model,** the same scale as the base-model scores. Written as a mix (`--mix`): `1-2` is an equal share of each score, `1:300,2:700` gives exact counts.
- **Equal shares:** a two-score bin is half one score and half the other (e.g. 500 problems scoring 3 and 500 scoring 4). Each score is drawn on its own with a fixed seed (from problems sorted by id), so changing one score's count never changes another's.
- **Same size for every bin:** 1,000 training problems (900 if a bin is short). If a bin is short, every bin uses the smallest count.
- **Per bin:** 1,000 train and 200 test (pass@1 to pass@16, the small-k tier of evaluation), drawn from that SFT model's scores. Final splits are drawn once, after the extra scoring, and exclude the validation problems and every run's training problems (`output/rl*/*/train.parquet`, including the 1e-6 pilot's), so no test problem was trained on.
- **Validation set:** 50 problems for every score 1-10, 500 in all, from SFT-medium's scores: every solved difficulty, so the curve shows what training on one bin does to all the others. No never-solved (0) problems, as in SFT's validation. Drawn on first use and saved to `output/rl_val/sft_medium.parquet`; never redrawn, so the pilot and the final SFT-medium runs share it, and later scoring can't change it. SFT-hard gets its own from its own scores.

## Lining up with evaluation

Results form a table: rows are the RL bin, columns are the test difficulty. The diagonal is "tested on what it trained on"; off the diagonal is transfer.

- **Within one branch** (does RL difficulty matter?): the per-bin test splits, scored by **that SFT model**, so rows and columns mean the same thing.
- **Across branches and against base:** the evaluation block, grouped by the **base model's** scores, which every model shares.

Test problems are evaluated on fresh samples (16 at T 0.6), not the 10 scoring tries: the problems were chosen by those tries, so reusing them would make bins look more extreme than they are. See `src/evaluation/README.md`.

## GRPO settings

All in `build_config` in `scripts/rl.py`. Every run uses the same settings; the pilot confirms them.

| Setting | Value | Source |
|---|---|---|
| Loss | Dr. GRPO (`loss_type="dr_grpo"`: token sum / (batch × max length)), rewards not scaled by the group's std | Liu et al. (2025); as in the midterm report |
| KL penalty | none (beta 0), so no reference model in memory | DAPO, Dr. GRPO, Quagmires, Skywork-OR1 |
| Clip epsilon | 0.2 / 0.28 | DAPO clip-higher |
| Learning rate | 3e-6, constant (set explicitly; TRL's default decays), no warmup | 1e-6 (e3, Dr. GRPO, DAPO) didn't move validation in 60 steps of the pilot; 3e-6 as in DeepSeek R1-Zero, for a run of 150 steps |
| Optimizer | AdamW with 8-bit states (`adamw_bnb_8bit`), betas (0.9, 0.999), eps 1e-8, weight decay 0 | Dettmers et al. (2022); wd 0 as in Dr. GRPO, ORZ |
| Gradient clipping | 1.0 | Dr. GRPO, verl, TRL |
| Rollouts per problem | 8 | e3, Dr. GRPO, SimpleRL-Zoo |
| Batch | 64 problems × 8 = 512 answers per rollout step, then 2 updates of 256 | e3 uses 128 problems; halved for one A100 |
| Temperature / top-p | 1.0 / 1.0, top-k off | Dr. GRPO, Quagmires, ORZ, SimpleRL-Zoo |
| Max answer length | 4,096 | same cap as SFT data and evaluation |
| Stop tokens | `<\|endoftext\|>` (what SFT taught) and `<\|im_end\|>` (as in scoring) | `scripts/sft.py`, `src/prompt.py` |
| Reward | 1 if `is_correct` (math-verify), else 0; an answer cut off at 4,096 gets 0 even if it has a `\boxed{}` | same check as scoring |
| Cut-off answers | stay in the loss (`mask_truncated_completions=False`) | dropping them would discard ~30% of 1-2 rollouts and let answers grow |
| Precision | float32 weights, bf16 compute, gradient checkpointing | see below |
| Steps | 150 rollout steps (300 TRL steps) | our budget and deadline, not the literature |
| Seed | 0 | |

**Why float32 weights with 8-bit AdamW:** at learning rate 3e-6 an update is about 1/7,000 of a weight (1/20,000 at 1e-6), far below bf16's resolution (~1/256), so bf16 weights would round every update away (the problem the first SFT runs had, but worse). Float32 weights plus full float32 AdamW take ~28 GB before activations, too tight next to vLLM on a 40 GB A100; 8-bit optimizer states cut that to ~17 GB while the weights and the applied updates stay float32. Fallback if needed: `--optim adamw_torch` (full float32 AdamW) with `--micro-batch 1`.

**vLLM on the same GPU** (`vllm_mode="colocate"`, up to 50% of GPU memory): it sleeps while the model trains, freeing its memory, and wakes for the next rollout. TRL's default importance-sampling correction for the vLLM-vs-training mismatch stays on.

**Checkpoints stay float32:** RL's changes at this learning rate are below what bf16 can store, so bf16 checkpoints would erase what the weight analysis measures.

## During training

- **Checks before training:** `settings check` prints the settings as the trainer holds them (data counts, overlap, batch, optimizer, loss, sampling, stop tokens) and stops on anything unexpected. `first-batch check`, after the first rollout: the decoded prompt is exactly `build_prompt`; each problem's 8 answers are grouped; every answer that wasn't cut off ends with a stop token inside the loss mask; the reward matches `is_correct`.
- **Logged every rollout step** (`progress.txt`): reward, share of problems whose 8 answers all scored the same (no learning signal; the midterm's "zero advantage"), share cut off at 4,096, mean length, token entropy, clip ratio, gradient norm, learning rate, minutes per step, peak memory. Everything TRL logs is in `log_history.json`.
- **Rollouts saved:** every answer of every step, for per-problem analysis (Shen et al.).
- **Checkpoints every 20 rollout steps.** Only the newest keeps optimizer state (to resume); older ones keep their weights, ~7 GB each, ~70 GB per run.
- **8-hour jobs:** a job saves and stops by itself when the next rollout step might not finish before `--stop-after-hours` (7.5); the next job resumes from that checkpoint, which is deleted once a regular one exists. At most one step is lost per job.

## Validation

- **What:** the 500 validation problems, 8 answers each at **T 0.6, top-p 0.95** (the evaluation setting), up to 4,096 tokens. pass@1, pass@8, share cut off and mean length, grouped with step 1's cutoffs, hard 1-2 / medium 3-6 / easy 7-10 (100 / 200 / 200 problems), and overall. Answers are saved with each problem's score, so they can be regrouped when plotting.
- **When:** step 0 (the SFT checkpoint, before RL) and every checkpoint, as separate jobs on saved checkpoints. `rl_chain.sh` queues step 0 at once and a validation job after each training job; `rl_validate.py` skips steps already done and checkpoints still being written.
- **Compare against step 0,** not the bin's midpoint: problems chosen for low scores come out higher on fresh samples (regression to the mean).
- **What it decides:** one step count for every run (flat = last 3 checkpoints within about ±0.02 pass@1 on the trained bin). It does not pick a "best" checkpoint: every run trains the same number of steps and keeps its last checkpoint.
- **Cost:** 4,000 answers per checkpoint, ~20 minutes each; ~3.5-4 GPU-h for step 0 and 10 checkpoints.

## Cost (A100 40 GB)

- **Scoring for RL (measured):** 11.8 GPU-h per SFT model for 14,000 problems (about 11,900 answers per GPU-hour at T 1.0, including loading and grading). The remaining 5,129: ~4.3 GPU-h per model.
- **Pilot (estimate):** ~7-10 min per rollout step (rollouts 4-6, training 3-4), so ~23-33 GPU-h for 200 steps, plus ~3.5-4 GPU-h of validation. The first job's `progress.txt` measures the step time.
- **6 final runs:** ~150-200 GPU-h at that rate; half if the pilot flattens by step 100.

## Open

- Whether the top bin is 5-6 (after more scoring) or 5-7.
- Whether to add the never-solved SFT branch.

## References

- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. arXiv:2506.09026.
- Yu et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476.
- Liu et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783.
- Kang et al. (2025). Quagmires in SFT-RL Post-Training. arXiv:2510.01624.
- Dettmers et al. (2022). 8-bit Optimizers via Block-wise Quantization. arXiv:2110.02861.
- TRL `GRPOTrainer` documentation (v1.17), huggingface.co/docs/trl/grpo_trainer.
