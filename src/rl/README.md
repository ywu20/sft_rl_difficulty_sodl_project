# RL

Step 4: GRPO on problems of different difficulty, starting from each SFT model.

**Status:** design mostly settled; code not started. The bins and a few settings are still open.

## Design

- **Starting points:** SFT-medium and SFT-hard (`final/` of each).
- **RL bins per starting point:** 3 or 4 (open), so 6 or 8 RL runs.
- **Later, if budget allows:** a third branch, SFT on never-solved problems, then the same RL bins.

## Problems for RL

- **New problems only,** scored on each SFT model, starting at `--skip 20000` in the shuffled DeepScaleR order (39,129 usable problems). None overlap with step 1 (problems 1-8,500) or the evaluation block (from 8,501).
- **Scoring:** 10 tries per problem at **temperature 1.0, top-p 1.0**, the same as the RL rollouts. Both SFT models score the same problems:
  ```bash
  python scripts/difficulty_bins.py --model output/sft/hard/final --temperature 1.0 --top-p 1.0 \
      --skip 20000 --n N --no-splits --out-dir output/rescore_sft_hard
  ```
- **How many:** ~14,000; the rarest score decides it. Score ~2,000 problems first: that shows the real distribution after SFT and sets `N`.
- **Bins are "correct out of 10" on the SFT model,** the same scale as the base-model scores. Candidates (open):
  - 3 bins: 1-2, 3-4, 5-6
  - 4 bins: **1, 2, 3-4, 5-6** (leaning: there are more hard problems, so the detail goes at the hard end), or 1-2, 3, 4, 5-6
  - 7-8 can be added later as an extra bin, from the same scoring.
- **Equal halves:** a two-score bin is half one score and half the other (e.g. 500 problems scoring 3 and 500 scoring 4), picked with a fixed seed. Every bin then sits at its midpoint and has the same make-up for both SFT models.
- **Same size for every bin:** ~1,000 problems. If a bin is short, every bin uses the smallest count.

## Lining up with evaluation

Results form a table: rows are the RL bin, columns are the test difficulty. The diagonal is "tested on what it trained on"; off the diagonal is transfer.

- **Within one branch** (does RL difficulty matter?): group the evaluation block by **that SFT model's** scores, with the same cuts as the RL bins (1, 2, 3-4, 5-6, 7-10, never). Rows and columns then mean the same thing.
- **Across branches and against base:** group by the **base model's** scores, which every model shares.

Finer groups need a bigger evaluation block (~2,700 problems for ~200 per group). One way to afford it: the aligned groups in the small-k tier only, and large k on the coarser base groups. See `src/evaluation/README.md`.

## GRPO settings (starting point; the pilot run confirms them)

| Setting | Value | Source |
|---|---|---|
| Learning rate | 1e-6, constant, no warmup | e3, Dr. GRPO, DAPO; TRL/verl default lr |
| Optimizer | AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0.0 | e3 / TRL defaults; wd 0 as in Dr. GRPO, ORZ |
| Gradient clipping | 1.0 | Dr. GRPO, verl, TRL |
| Rollouts per problem | 8 | e3, Dr. GRPO, SimpleRL-Zoo |
| Problems per step | 64 (512 answers), 2 updates per step | e3 uses 128; halved for one A100 |
| Clip epsilon | 0.2 / 0.28 | DAPO clip-higher |
| KL penalty | none (beta 0) | DAPO, Dr. GRPO, Quagmires, Skywork-OR1 |
| Loss | token-level ("dapo") | TRL default; e3 token-level normalization |
| Temperature / top-p | 1.0 / 1.0 | Dr. GRPO, Quagmires, ORZ, SimpleRL-Zoo |
| Max answer length | 4,096 | same cap as SFT data and evaluation |
| Steps | 200, then set by the pilot | our budget |
| Seed, precision | 0; same as SFT | |

Every RL run uses the same settings. TRL's default schedule is linear decay, so set the constant schedule explicitly.

## During training

- **Validation every 20 steps:** accuracy on the SFT val problems (84 per level, 8 samples each), plus how many of ~100 never-solved problems get at least one correct answer out of 8. The never-solved problems come from step 1's never set, not the evaluation block, so evaluation stays clean.
- **Stopping:** stop only when both have flattened. The learning rate is constant, so a run can be extended from its last checkpoint. Every run trains for the same number of steps.
- **Checkpoints every 20 steps.**
- **Logged every step:** reward, response length, token entropy, share of answers cut off at 4,096.

## Cost (A100, estimates)

- Scoring for RL: ~6-8 GPU-h per SFT model.
- One RL run: ~11-18 GPU-h (3-5 min per step × 200, plus validation). The pilot measures this.
- 6 runs: ~65-110 GPU-h; 8 runs: ~90-145.

## Open

- 3 or 4 bins, and which 4.
- Whether to save rollouts (answers and rewards) during training, for per-problem analysis.
- Whether to add the never-solved SFT branch.

## References

- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. arXiv:2506.09026.
- Yu et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476.
- Liu et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783.
- Kang et al. (2025). Quagmires in SFT-RL Post-Training. arXiv:2510.01624.
