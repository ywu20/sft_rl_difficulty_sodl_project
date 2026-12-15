# Difficulty bins

Step 1 of the project: score DeepScaleR problems on the base model, sort them into difficulty levels, and set aside test and SFT problems. Our procedure follows e3 (Setlur et al., 2025), which also fine-tunes Qwen3-1.7B on math problems from DeepScaleR; this document describes how we implement it and where we depart from it.
## Files

| File | What it does |
|---|---|
| `src/difficulty_bins/difficulty_bins.py` | `load_problems`, `assign_bin`, `make_splits` |
| `scripts/difficulty_bins.py` | the whole step from the command line |
| `notebooks/difficulty_bins/scoring_gpu.ipynb` | how the full run was actually done (GPU); the script is the official way to reproduce it |
| `notebooks/difficulty_bins/data_analysis.ipynb` | analysis of the scored problems (no GPU) |
| `tests/test_difficulty_bins.py` | tests for `difficulty_bins.py` |

Shared code: `src/prompt.py` (prompt format), `src/generate.py` (vLLM sampling), `src/grading.py` (answer checking).

## Running it

Done; don't rerun. To reproduce, on a CUDA GPU after `pip install -r requirements-gpu.txt`:

```bash
python scripts/difficulty_bins.py --n N --n-train-per-bin N_TRAIN --out-dir output/difficulty_bins_base_model
```

Results are saved in chunks, so a rerun skips finished work, and a larger `--n` reuses the chunks a smaller run scored. The folder's `settings.json` stops a run with different sampling settings from mixing in; give such a run a new folder.

**Outputs** in the output folder:

- `responses.parquet`: every attempt (id, sample, response, answer, n_tokens, truncated, correct). The copy to keep; `responses/chunk_XXXX.parquet` holds the same rows and can be deleted.
- `problems.parquet` / `problems.csv`: one row per problem (id, problem, answer, n_correct, mean_tokens, frac_truncated, bin, split)
- `settings.json`: the sampling settings of every chunk in the folder

`split` is `test`, `val`, `train` or `leftover` for easy, medium and hard, and `never` for never-solved problems.

**Shared on Hugging Face** as the public dataset `yuqing-wu/sodl-difficulty-bins`, so both of us use the same locked splits. `dataset_card.md` in this folder is its README (file structure, columns, splits, how it was made). Upload the data, then the card:

```bash
hf upload yuqing-wu/sodl-difficulty-bins output/difficulty_bins_base_model . --repo-type dataset --exclude "responses/*" --exclude ".DS_Store"
```

```bash
hf upload yuqing-wu/sodl-difficulty-bins src/difficulty_bins/dataset_card.md README.md --repo-type dataset
```

## Results (full run, locked 2026-11-11)

8,500 problems scored, 10 attempts each (85,000 attempts). Nothing excluded.

| bin | problems | test | val | train | leftover | mean correct / 10 | mean tokens | truncated |
|---|---|---|---|---|---|---|---|---|
| easy | 1,651 | 200 | 100 | 1,200 | 151 | 8.9 | 498 | 1% |
| medium | 1,530 | 200 | 100 | 1,200 | 30 | 4.3 | 904 | 6% |
| hard | 1,822 | 200 | 100 | 1,200 | 322 | 1.4 | 1,112 | 10% |
| never | 3,497 | | | | | 0 | 1,213 | 12% |

Overall base-model accuracy is about 30%. About 95% of answers are single numbers (58% integers); the rest are expressions, tuples, or text.

The splits are locked: don't rerun `make_splits` or change its sizes. The first version excluded 14 problems; putting them back added one problem to hard, so hard's splits were redrawn before anything was trained.

## Our implementation

We keep e3's structure: difficulty comes from measured model accuracy, problems fall into three levels, and the levels are used as equal-sized training sets. For each problem:

1. **Select problems.** Of the 40,315 rows, we remove the 6 with an empty answer, remove exact duplicates (about 1,180), and sample `n` problems with a fixed seed. IDs come from the original row numbers, so a problem keeps its ID across runs.
2. **Measure difficulty.** Qwen3-1.7B-Base attempts each problem 10 times at temperature 0.6 and top-p 0.95, the evaluation setting of Yue et al. Evaluation uses the same setting, so a problem's level describes the model as it is evaluated. We grade each attempt and count the correct ones, `c`.
3. **Assign levels.** `c` = 1-2 is hard, 3-6 is medium and 7-10 is easy. Problems with `c` = 0 go into a separate never-solved set.
4. **Split.** `make_splits(problems, n_test=200, n_val=100, n_train=1200)` takes the same number of test, validation and SFT training problems from each level, at random; any remainder is `leftover`, and never-solved problems are labeled `never`. A problem appears in only one split. RL problems are not chosen here: RL starts from an SFT checkpoint, so its problems are re-scored with that checkpoint, binned by the new score, and split with the same function (see the [RL README](../rl/README.md)).

## Design choices

**Difficulty is measured on our base model, not a stronger model.** e3 uses a 32B model. Our research questions ask what fine-tuning does to this specific model, so difficulty has to describe what it can already do. This also defines the never-solved set, which would have no equivalent under a stronger model.

**Levels use fixed cutoffs, then equal-sized sets.** e3 splits evenly by accuracy. We keep the cutoffs from our proposal, which give each level a fixed meaning, and achieve equal sizes by taking the same number of SFT problems from every level. If the sets differed in size, a difference between SFT-easy and SFT-hard could come from the amount of data and not from difficulty.

**Never-solved problems are held out.** They are never trained on, which lets us test whether fine-tuning reaches problems the base model could not solve. They get their own split label, `never`, and are evaluated alongside the test sets.

**RL never trains on its starting checkpoint's SFT problems.** Our RL stage runs on top of SFT, so shared problems would make it impossible to separate what RL added from what SFT had already taught. The other bins' SFT problems were never seen by that checkpoint, so RL may use them.

**Levels are experimental conditions, not stages.** e3 uses its levels as a training curriculum. We train 3 SFT runs, one per level, and 3 RL runs, one per level, from a shared SFT checkpoint.

**No problems are excluded.** Flaws were found only by reading a sample, so removing just those would be arbitrary. A flawed problem stays unsolved for every model: it lowers rates on the unsolved set but not differences between models. We report an estimated bad rate from a random sample of never-solved problems instead. Grader misses are the exception, since they can treat checkpoints differently; those are fixed in `src/grading.py`, not by dropping problems.

**Evaluation uses fresh samples.** We evaluate with 256 samples per problem and report pass@k for k = 1 to 128. We never reuse the 10 scoring attempts: `c` is noisy, so the hard level partly contains unlucky problems, and reusing those attempts would overstate fine-tuning gains. `c` itself is not pass@10, which only asks whether at least one attempt was correct.

## Choosing `n` and the SFT size

Set from a 200-problem pilot, using the bin shares:

- Each level gives 200 test, 100 validation and 1,200 SFT problems. Hard needs a margin, since some hard problems get no correct Qwen3-8B trace; its 322 leftovers cover that.
- `n` must let the smallest level fill its share. Medium was the binding level; we scored 8,500.

**Test** is only for the final results. **Validation** is for everything decided or watched during training: loss and accuracy curves, learning rates, and choosing a checkpoint. Using test for any of those would bias the final numbers.

We also check `frac_truncated`. Attempts cut off at 4096 tokens count as wrong, so a high rate means difficulty partly reflects response length, and `--max-tokens` should be raised.

After that we run once and fix all sizes, because changing either can move problems between splits. If a level is short, we raise `n`. A cutoff changes only as a last resort, and never after seeing fine-tuning results.

## Limitations

- **Label errors and ungradable problems:** in the pilot, 5 of 75 never-solved problems were bad (wrong labels, an answer the grader can't match, a missing diagram, an estimation question). The full run also has 37 answers written with words (`\text{or}`, units, letters), 20 of them never-solved. All are kept; see design choices.
- **The never-solved set depends on sampling:** "never" means 0 of 10 at temperature 0.6. Some of those would be solved with more samples or at temperature 1.0.
- **Mixed sources:** DeepScaleR merges AIME, AMC, Omni-MATH and Still, so difficulty levels may partly differ by source.
- **Missing solutions:** 82% of rows have no `solution`, in one continuous block from about row 7,500 onward. The column can't supply SFT data, and rows that have one aren't a random sample, so we generate SFT solutions with Qwen3-8B.
- **Near-duplicates:** only exact duplicates are removed, so reworded problems could fall in different splits.

## References

- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. ICLR 2026. arXiv:2506.09026. Code: github.com/ars22/e3
- Yue et al. (2025). Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? arXiv:2504.13837
- Luo et al. (2025). DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL.
