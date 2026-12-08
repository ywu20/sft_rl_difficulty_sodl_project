# RL

Step 4: GRPO on problems of different difficulty, starting from each SFT model.

**Status (2026-11-25):** SFT-medium × 1-2 at 3e-6 finished 150 steps and works (see "Results: SFT-medium × 1-2" below). The remaining runs use the same settings (whether they stop at 140 or 150 steps is still open; see "Open"), and 5-6 now runs before 3-4 (see "Run order"). The 1e-6 pilot ran to step 66 (2026-11-23) and showed that 1e-6 is too slow for a short run (see "Learning-rate pilot" below). Tests pass (`tests/test_rl.py`).

## Files

| File | What it does |
|---|---|
| `src/rl/rl.py` | picks problems by score mix; the locked validation set; the reward (also saves every rollout); checkpoint pruning; callbacks (stop before the time limit, `progress.txt`) |
| `scripts/rl.py` | one GRPO run (TRL `GRPOTrainer`, vLLM on the same GPU); checks the settings and the first batch before training; resumes from the newest checkpoint |
| `scripts/rl_validate.py` | validates step 0 and every new checkpoint on the validation set; writes `val/val.json` |
| `scripts/rl.sbatch`, `scripts/rl_validate.sbatch` | the cluster jobs (8 h and 4 h) |
| `scripts/rl_chain.sh` | queues a whole run: N training jobs in a row, a validation job after each, and step 0 right away |
| `scripts/rl_fetch.sh` | downloads a run's inputs from Hugging Face: `checkpoint-120` into `output/sft_v2/{bin}/`, the re-scored problems into `output/rescore_sft_{bin}/` |
| `scripts/rl_push.sh` | uploads a finished run folder (checkpoints, rollouts, logs, validation) to Hugging Face, without optimizer state |
| `notebooks/rl/data_analysis.ipynb` | the SFT models' re-scoring: score spread, bin sizes, agreement, cut-offs |
| `notebooks/rl/pilot_curves.ipynb` | check-in plots: training log and validation curve, with a "flat since step N" check |
| `tests/test_rl.py` | tests without a GPU, TRL or internet |

## Running a run

Once, on the cluster: `pip install bitsandbytes` in the project environment (8-bit AdamW), then `pip check`. TRL should be 1.17.x, the version the code was checked against. Then, on a login node, `bash scripts/rl_fetch.sh medium` (and `hard`) downloads the inputs.

`--sft medium|hard` picks the starting SFT model and, with it, its re-scoring, its validation set and the run folder (`output/rl/sft_{sft}_{mix}/`). Defaults: 3e-6, 150 steps (~12.6 min per step, about 5 jobs of 7.5 h).

1. **A whole run** (training jobs back to back, a validation job after each):
   ```bash
   bash scripts/rl_chain.sh 5 --sft hard --mix 1-2
   ```
   ```bash
   bash scripts/rl_chain.sh 5 --mix 5-6
   ```
   The other cells: `--mix 5-6` (after the extra scoring) and `--mix 3-4`, with or without `--sft hard`. Order: "Run order" below.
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

## How a training run works

One run = one SFT model trained with GRPO on one bin's **1,000 training problems** (999 distinct ids in the saved rollouts), for **150 rollout steps**.

**One rollout step:**

1. **Pick 64 problems** from the 1,000.
2. **Generate 8 answers to each** with the current model (vLLM, T 1.0, top-p 1.0, up to 4,096 tokens): 512 answers.
3. **Grade:** reward 1 if the last `\boxed{}` is correct (math-verify), else 0. A cut-off answer has no final answer and gets 0.
4. **Advantage, within each problem's group of 8:** reward minus the group's mean reward (Dr. GRPO: not divided by the std). Example: 3 of 8 right → mean 0.375 → right answers +0.625, wrong ones −0.375.
5. **Update:** raise the probability of the tokens in above-average answers, lower it for below-average ones. The 512 answers are split into **2 optimizer updates of 256**; each answer is used once. So TRL's step count is twice the rollout step: `checkpoint-300` = rollout step 150.
6. Repeat with the updated model.

**No-signal groups.** If all 8 answers to a problem get the same reward (all wrong or all right), every advantage is 0 and the problem contributes nothing to that step's update. DAPO's dynamic sampling would drop such groups and sample more problems; we keep them, so a step with 40% no-signal groups learns from about 38 of its 64 problems. All-right groups never contain a cut-off answer, since a cut-off answer gets reward 0.

**Over a run:** 150 × 64 = 9,600 problem draws from 1,000 problems, so each problem comes up **about 10 times** (median 10, range 1-14), roughly 10 passes over the pool. Each time it gets 8 fresh answers from the model as it is then, so it is a new group: problem X at step 12 and at step 97 count as two groups. That is why rollout statistics count groups per step, e.g. the last 10 steps = 10 × 64 = 640 groups. The two bins behave very differently (`notebooks/rl/core_results.ipynb`, sections 2a and 3a):

- **1-2:** about 40% of groups are all wrong at every point of the run. Problems the model never solves never get a push toward a right answer, so they stay unsolved.
- **5-7:** almost every group carries signal at first. As the model learns its training problems, groups turn all right: about 25% by step 150. The run slowly runs out of useful problems.

**Validation is separate from training.** At step 0 and every 20 rollout steps, a saved checkpoint answers 500 fixed validation problems, 8 times each at T 0.6 / top-p 0.95. It never changes the weights; it is a health check (see "Validation" below).

## Design

- **Starting points:** SFT-medium and SFT-hard (`checkpoint-120`, the end of epoch 2, of each; chosen in the midterm pilot).
- **Learning-rate pilot (1e-6, `output/rl_pilot/sft_medium_1-2/`, steps 0-66, then stopped):** ~13 min per step, 42 GB peak memory. Training reward rose slightly (0.143 for steps 1-40, 0.155 for 46-66), but validation pass@1 on the 1-2 bin didn't move beyond noise (0.119 at step 0; 0.138, 0.130, 0.135 at steps 20, 40, 60; ±0.016), and the other bins stayed flat. Answers grew longer on validation (1-2 cut off at 4,096: 28% → 35%), and entropy rose (0.21 → ~0.26). Clip ratio stayed 0. Published runs at 1e-6 train for hundreds to thousands of steps; our budget allows 100-200. So the final runs use 3e-6, and 150 steps. Report the 1e-6 run as the learning-rate pilot.
- **SFT-medium × 1-2 at 3e-6 is the first final run.** It passed the checks at steps 20-40 (1-2 validation rising, other bins steady, entropy under ~0.35, cut-off under ~40%); results below. The settings stay fixed for every remaining run, so differences between runs come from difficulty, not settings. A length penalty or KL variant would be a separate ablation afterwards.
- **RL bins per starting point:** 3, from 1-2, 3-4 and 5-6 (or 5-7 at the top), so 6 runs. Decided after more scoring (below).
- **Run order (decided 2026-11-25, in case not all 6 fit):** the core is a 2×2 at the two ends of the range, {SFT-medium, SFT-hard} × {1-2, 5-7}; the 3-4 runs come 5th and 6th.

  | | RL 1-2 | RL 5-7 | RL 3-4 |
  |---|---|---|---|
  | SFT-medium | done | 2nd (started with SFT-hard × 1-2) | 5th |
  | SFT-hard | 1st | 3rd | 6th |

  **Top bin is 5-7, not 5-6 (decided 2026-11-25):** it fits with the 14,000 problems already scored, so no extra scoring (saves ~8.6 GPU-h). Per score it needs ~333 train + ~67 test (200 per bin) + 50 validation ≈ 450; score 7 has 483 / 489 (SFT-medium / SFT-hard), score 6 has 503 / 510, score 5 has 613 / 579. The cost is an uneven bin width (3 scores vs 2), to state in the report.

  Along a row: does RL difficulty matter? Down a column: does the SFT checkpoint matter (Pratisha's suggestion)? 5-6 goes before 3-4 because it is the biggest contrast with 1-2 and has far fewer groups with no learning signal (chance all 8 answers are wrong: ~27% at p ≈ 0.15, ~3% at p ≈ 0.35, ~0.2% at p ≈ 0.55; 1-2 measured ~37%). 5-6 first needs the extra scoring (below); SFT-hard × 1-2 runs meanwhile. Fixed now, before seeing results, so the choice of runs can't follow the results.
- **Steps (proposed 2026-11-25, not decided):** stop the remaining runs at 140 and evaluate step 140 for every run (SFT-medium × 1-2: `checkpoint-280`). The learning rate is constant with no warmup, so step 140 of a 140-step run is the same as step 140 of the 150-step run. Step 140 comes before the late drift seen at steps 146-150, and it is where the 1-2 gain is clear (at step 100 the gain is about one noise unit). If a run breaks earlier, every run moves to the same earlier step.
- **Bins come from each SFT model's own scores:** "1-2" means problems *that* SFT model solved 1-2 times in 10, so SFT-hard × 1-2 trains on the problems hard for SFT-hard. The two models scored the same 14,000 problems, and their training sets overlap a lot but aren't identical. Say this in the report. Comparisons between SFT models use the shared evaluation block (below), not the per-model validation sets.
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
- **Same size for every bin:** 1,000 training problems (900 if a bin is short). If a bin is short, every bin uses the smallest count. **After the extra scoring, check that score 6 has ≥ 650 problems for each SFT model before starting a 5-6 run.**
- **Each problem is seen ~9-10 times:** 140-150 steps × 64 problems = 9,000-9,600 draws from 1,000. Problems whose 8 answers all fail keep failing each time they return, so they never give a learning signal.
- **Per bin:** 1,000 train and 200 test (pass@1 to pass@16, the small-k tier of evaluation), drawn from that SFT model's scores. Final splits are drawn once, after the extra scoring, and exclude the validation problems and every run's training problems (`output/rl*/*/train.parquet`, including the 1e-6 pilot's), so no test problem was trained on.
- **Validation set:** 50 problems for every score 1-10, 500 in all, from SFT-medium's scores: every solved difficulty, so the curve shows what training on one bin does to all the others. No never-solved (0) problems, as in SFT's validation. Drawn on first use and saved to `output/rl_val/sft_medium.parquet`; never redrawn, so the pilot and the final SFT-medium runs share it, and later scoring can't change it. SFT-hard gets its own from its own scores.

## Lining up with evaluation

Results form a table: rows are the RL bin, columns are the test difficulty. The diagonal is "tested on what it trained on"; off the diagonal is transfer.

- **Within one branch** (does RL difficulty matter?): the per-bin test splits, scored by **that SFT model**, so rows and columns mean the same thing.
- **Across branches and against base:** the evaluation block, grouped by the **base model's** scores, which every model shares.

Test problems are evaluated on fresh samples (16 at T 0.6), not the 10 scoring tries: the problems were chosen by those tries, so reusing them would make bins look more extreme than they are. See `src/evaluation/README.md`.

**Large-k evaluation plan (2026-11-25):**

- **Models:** one checkpoint per run, the same step for all (proposed 140; not two per run: that doesn't fit the budget), plus base, SFT-medium `checkpoint-120` and SFT-hard `checkpoint-120`. The three reference models don't depend on any RL run, so they can be evaluated now; the RL checkpoints follow as runs reach step 140.
- **Settings, identical for every model:** evaluation block 8,501-10,000, T 0.6, top-p 0.95, max 4,096 tokens, `prompt.py`, math-verify grader. Save every answer, not only pass@k, so any k ≤ 256 and per-problem analysis come from the same samples. Check that the block doesn't overlap any run's `train.parquet` (including the 1e-6 pilot's).
- **Cost (estimate):** 1,500 × 256 = 384k answers, ~540-630M tokens per model (RL models write ~15% more), so ~15-30 GPU-h per model, depending on vLLM throughput. 9 models: ~135-270 GPU-h. Measure tokens/s on ~50 problems × 256 first; if it's at the slow end, use k = 128 or move leftover RL budget to evaluation. Problems are independent, so splitting the block across GPUs cuts wall-clock time.
- **Out of distribution (RQ3), if budget allows:** AIME 2024 + 2025 (60) and AMC 2023 (40) at k = 256, ~2-4 GPU-h per model, ~10-15 GPU-h for base, SFT-medium, RL 1-2 and RL 5-6. DeepScaleR contains AIME up to 2023 and AMC before 2023, so these come after its cutoff (still check for overlap). Call it out-of-distribution *difficulty*, not domain. Expect many AIME answers cut off at 4,096; keep the cap and report the cut-off rate. The never-solved set (CLAUDE.md) is the other cheap test of new capability.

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
- **What it decides:** one step count for every run (flat = last 3 checkpoints within about ±0.02 pass@1 on the trained bin). It does not pick a "best" checkpoint per run: picking each run's best step would mix training length and lucky validation draws into the difficulty comparison. The evaluated step is one step chosen in advance for every run (proposed: 140; see "Design"); validation is the health check, and its per-bin curves (transfer to other bins) go in the report.
- **One validation set per SFT model is fine:** it is only used within a run. SFT-hard's is drawn from its own scores (`output/rl_val/sft_hard.parquet`, its own step 0), and its training draw excludes it automatically.
- **Regular checkpoints plus the final one:** `pending()` validates steps that are multiples of `--save-every` (20) and, once the run is finished (`DONE`), its final checkpoint even if it's off that grid (step 150 = `checkpoint-300`). Other off-grid checkpoints are time-limit saves and are skipped. Before this was added (2026-11-25), step 150 was skipped, which is why SFT-medium × 1-2's last validated step was 140; a plain `sbatch scripts/rl_validate.sbatch --mix 1-2` now validates it.
- **Cost:** 4,000 answers per checkpoint, ~20 minutes each (measured 32-46 min per job, 2.5 GPU-h for the whole 1-2 run).

## Cost (A100 40 GB)

- **Scoring for RL (measured):** 11.8 GPU-h per SFT model for 14,000 problems (about 11,900 answers per GPU-hour at T 1.0, including loading and grading). The remaining 5,129: ~4.3 GPU-h per model.
- **SFT-medium × 1-2, 150 steps (measured, sacct):** training 31.9 GPU-h (4 jobs of ~7.4 h + 2.4 h; 12.6 min per step), validation 2.5 GPU-h, **34.4 GPU-h in all**.
- **Budget (2026-11-25):** 300 GPU-h, 82 used, 218 left. 5 more runs (~34 each) + ~9 for the 5-6 scoring ≈ 181, leaving ~37; ~49 with `--steps 140`. If short: drop the 3-4 runs (they're last in the order).
- **Large-k evaluation** runs on the partner's budget (~293 GPU-h); see "Large-k evaluation plan".

## Results: SFT-medium × 1-2 (3e-6, 150 steps)

**Verdict: the setup works.** The reward matches correctness, the optimizer is stable, training reward rises, and the held-out 1-2 bin improves. What limits it is problem difficulty (problems the model never solves give no signal) and drift late in the run.

**Training** (`progress.txt`, averaged over 25-step blocks):

| Steps | Reward | Zero advantage | Cut off | Length | Entropy |
|---|---|---|---|---|---|
| 1-25 | 0.152 | 0.375 | 0.110 | 1,908 | 0.206 |
| 26-50 | 0.169 | 0.372 | 0.048 | 1,700 | 0.247 |
| 51-75 | 0.187 | 0.371 | 0.074 | 1,800 | 0.281 |
| 76-100 | 0.196 | 0.378 | 0.112 | 2,007 | 0.324 |
| 101-125 | 0.202 | 0.413 | 0.146 | 2,260 | 0.380 |
| 126-150 | 0.229 | 0.370 | 0.134 | 2,319 | 0.474 |

Clip ratio 0 throughout (expected: each answer is used once, at most one small update after it was sampled, so the ratio stays near 1), gradient norm steady at 0.02-0.04. Late drift: entropy doubled (above the ~0.35 guide since ~step 100), and at steps 146-150 cut-off jumped to 0.24-0.29 and length to ~2,600.

**Validation** (500 problems, 8 answers each, T 0.6):

| Step | 1-2 pass@1 | 1-2 pass@8 | 1-2 cut off | 3-6 pass@1 | 7-10 pass@1 |
|---|---|---|---|---|---|
| 0 | 0.119 | 0.57 | 0.28 | 0.452 | 0.824 |
| 20 | 0.141 | 0.53 | 0.18 | 0.429 | 0.825 |
| 40 | 0.144 | 0.63 | 0.17 | 0.442 | 0.824 |
| 60 | 0.134 | 0.48 | 0.19 | 0.434 | 0.811 |
| 80 | 0.128 | 0.48 | 0.25 | 0.432 | 0.816 |
| 100 | 0.135 | 0.49 | 0.29 | 0.422 | 0.823 |
| 120 | 0.165 | 0.54 | 0.36 | 0.415 | 0.814 |
| 140 | 0.160 | 0.51 | 0.31 | 0.426 | 0.816 |

1-2 pass@1 rises ~0.04 (about 2.5-3× the ±0.016 noise), clearly only from step 120. pass@8 doesn't rise (within noise for 100 problems), 3-6 dips slightly, and 7-10 is flat: more reliable on problems it could already sometimes solve, not new ones, and no transfer. That's the sharpening question the large-k evaluation tests.

**Rollouts at step 146** (`rollouts/step_00146.parquet`, 64 problems × 8):

- Reward agrees with `correct_text` except 5 answers that had the right answer but were cut off (reward 0 by design).
- 24 of 64 problems (37%) had all 8 answers wrong, so no signal; none had all 8 right.
- The 122 cut-off answers are mostly long guess-and-check, not loops (a repeated block in only ~8%): ~23 lines starting "Try …"/"Wait" per cut-off answer (median 13), vs ~2 in correct answers and ~3 in finished wrong ones.
- Guessing does get rewarded: 13% of correct answers have ≥ 5 "Try" lines. Examples: `dsr_15719` (smallest number > 2000 divisible by 8 of 1-9) guesses 2016 without proof, while 5 of the group's 6 wrong answers guess until cut off; `dsr_11514` (AAA + AAB + ABB + BBB = 1503) tries A = 0-9 33 times, slips (writes 272 for 227), rejects the right pair, then boxes the right answer anyway; `dsr_13846` (20⁻¹ mod 31) enumerates a = 1…28, where 5 of 6 correct answers used no guessing.

**Why answers get longer (hypothesis, not yet checked against early rollouts):** the reward checks only the last `\boxed{}`, so a lucky guess gets the same +1 as a derivation, and every guessing line in that answer is pushed up. Where all 8 fail, advantages are 0, so guessing costs nothing. Most of each update pushes sampled tokens down (mean reward ~0.2), which raises entropy, and there's no KL to hold it. The loss isn't the cause: Dr. GRPO has no length bias, and cut-off answers stay in the loss with reward 0. Behind the guessing, from these examples: the model often doesn't know a direct method (extended Euclid, solving 107A + 41B = 501 mod 41), arithmetic slips make it reject correct candidates, and it loses track of values it already tried. To confirm the growth, compare "Try" counts in `rollouts/step_00001.parquet` with step 146.

**Grader note:** math-verify reads the last `\boxed{}`, so multiple boxes aren't penalized: 26 of 124 correct answers at step 146 box two or more different values (some are multi-part problems). Mention it in the report.

## Open

- How many steps the remaining runs train (140 or 150), and which step is evaluated for every run.
- ~~Whether the top bin is 5-6 or 5-7~~: 5-7 (decided 2026-11-25, see "Run order").
- Whether to add the never-solved SFT branch.
- Whether Pratisha meant different SFT *data difficulties* (the plan above) or different SFT *training lengths* (e.g. `checkpoint-40` vs `checkpoint-120`); the second would change the plan.

## References

- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. arXiv:2506.09026.
- Yu et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476.
- Liu et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783.
- Kang et al. (2025). Quagmires in SFT-RL Post-Training. arXiv:2510.01624.
- Dettmers et al. (2022). 8-bit Optimizers via Block-wise Quantization. arXiv:2110.02861.
- TRL `GRPOTrainer` documentation (v1.17), huggingface.co/docs/trl/grpo_trainer.
