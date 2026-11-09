# Difficulty bins

Step 1 of the project: score DeepScaleR problems on the base model, sort them into difficulty levels, and set aside test and SFT problems. Our procedure follows e3 (Setlur et al., 2025), which also fine-tunes Qwen3-1.7B on math problems from DeepScaleR; this document describes how we implement it and where we depart from it.

**Status:** code written and tested; 200-problem pilot done at top-p 1.0; it is being redone at top-p 0.95, then the full run goes on the cluster.

## Files

| File | What it does |
|---|---|
| `src/difficulty_bins/data.py` | `load_problems`, `is_excluded`, `assign_bin`, `make_splits` |
| `src/difficulty_bins/excluded_problems.csv` | problems dropped before binning, with a reason for each |
| `scripts/difficulty_bins.py` | the whole step from the command line |
| `notebooks/difficulty_bins/scoring[gpu].ipynb` | the same run as the script, plus an inspection of the results (needs a GPU) |
| `notebooks/difficulty_bins/data_analysis.ipynb` | analysis of the scored problems (no GPU) |
| `tests/test_difficulty_bins.py` | tests for `data.py` and the exclusion list |

Shared code: `src/prompt.py` (prompt format), `src/generate.py` (vLLM sampling), `src/grading.py` (answer checking).

## Running it

On a machine with a CUDA GPU, after `pip install -r requirements.txt`, run `notebooks/difficulty_bins/scoring[gpu].ipynb`, or from the project folder:

```bash
python scripts/difficulty_bins.py --n N --n-train-per-bin N_TRAIN --out-dir output/difficulty_bins_base_model
```

`N` and `N_TRAIN` are placeholders; see "Choosing `n` and the SFT size" below. The 200-problem pilot took about 55 minutes per 100 problems on a T4; use an A100 for the full run.

Results are saved in chunks, so a rerun skips finished work, and a larger `--n` reuses the chunks a smaller run scored. The folder's `settings.json` stops a run with different sampling settings from mixing in; give such a run a new folder.

**Outputs** in the output folder:

- `responses/chunk_XXXX.parquet` and `responses.parquet`: every attempt (id, sample, response, answer, n_tokens, truncated, correct)
- `problems.parquet` / `problems.csv`: one row per problem (id, problem, answer, n_correct, mean_tokens, frac_truncated, bin, split)
- `settings.json`: the sampling settings of every chunk in the folder

`split` is `test`, `val`, `train` or `leftover` for easy, medium and hard, and `never` for never-solved problems.

## The e3 procedure

Setlur et al. build a math training set from DeepScaleR and split it evenly into three hardness levels, using the accuracy of a stronger model, Qwen-R1-Distilled-32B. They then train with GRPO in stages, moving from easy problems to medium and hard ones. Evaluation estimates pass@k for k = 1 to 32 by bootstrapping from 128 rollouts per prompt.

Their preprocessing code is public, but it only formats prompts. The code that assigns hardness is not released, and the paper's main text does not give its cutoffs, so our implementation reproduces the idea rather than their code.

## Our implementation

We keep e3's structure: difficulty comes from measured model accuracy, problems fall into three levels, and the levels are used as equal-sized training sets. For each problem:

1. **Select problems.** Of the 40,315 rows, we remove the 6 with an empty answer, remove exact duplicates (about 1,180), and sample `n` problems with a fixed seed. IDs come from the original row numbers, so a problem keeps its ID across runs.
2. **Measure difficulty.** Qwen3-1.7B-Base attempts each problem 10 times at temperature 0.6 and top-p 0.95, the evaluation setting of Yue et al. Evaluation uses the same setting, so a problem's level describes the model as it is evaluated. We grade each attempt and count the correct ones, `c`.
3. **Assign levels.** `c` = 1-2 is hard, 3-6 is medium and 7-10 is easy. Problems with `c` = 0 go into a separate never-solved set.
4. **Split.** `make_splits(problems, n_test=100, n_val=100, n_train=1000)` takes the same number of test, validation and SFT training problems from each level, at random; any remainder is `leftover`, and never-solved problems are labeled `never`. A problem appears in only one split. RL problems are not chosen here: RL starts from an SFT checkpoint, so its problems are re-scored with that checkpoint, binned by the new score, and split with the same function (see the [RL README](../rl/README.md)).

## Design choices

**Difficulty is measured on our base model, not a stronger model.** e3 uses a 32B model. Our research questions ask what fine-tuning does to this specific model, so difficulty has to describe what it can already do. This also defines the never-solved set, which would have no equivalent under a stronger model.

**Levels use fixed cutoffs, then equal-sized sets.** e3 splits evenly by accuracy. We keep the cutoffs from our proposal, which give each level a fixed meaning, and achieve equal sizes by taking the same number of SFT problems from every level. If the sets differed in size, a difference between SFT-easy and SFT-hard could come from the amount of data and not from difficulty.

**Never-solved problems are held out.** They are never trained on, which lets us test whether fine-tuning reaches problems the base model could not solve. They get their own split label, `never`, and are evaluated alongside the test sets.

**RL never trains on its starting checkpoint's SFT problems.** Our RL stage runs on top of SFT, so shared problems would make it impossible to separate what RL added from what SFT had already taught. The other bins' SFT problems were never seen by that checkpoint, so RL may use them.

**Levels are experimental conditions, not stages.** e3 uses its levels as a training curriculum. We train 3 SFT runs, one per level, and 3 RL runs, one per level, from a shared SFT checkpoint.

**Evaluation uses fresh samples.** We evaluate with 256 samples per problem and report pass@k for k = 1 to 128. We never reuse the 10 scoring attempts: `c` is noisy, so the hard level partly contains unlucky problems, and reusing those attempts would overstate fine-tuning gains. `c` itself is not pass@10, which only asks whether at least one attempt was correct.

## Choosing `n` and the SFT size

We set these from a 200-problem test run, using the bin shares:

- Each level gives 100 test, 100 validation and 1,000 SFT problems: 1,200 in all. Hard needs about 1,400, since some hard problems will get no correct Qwen3-8B trace.
- `n` must let the smallest level fill its share: n = 1,200 / medium share or 1,400 / hard share, whichever is larger. In the pilot that is medium: 1,200 / 0.175, about 6,900.

**Test** is only for the final results. **Validation** is for everything decided or watched during training: loss and accuracy curves, learning rates, and choosing a checkpoint. Using test for any of those would bias the final numbers.

We also check `frac_truncated`. Attempts cut off at 4096 tokens count as wrong, so a high rate means difficulty partly reflects response length, and `--max-tokens` should be raised.

After that we run once and fix all sizes, because changing either can move problems between splits. If a level is short, we raise `n`. A cutoff changes only as a last resort, and never after seeing fine-tuning results.

## Limitations

- **Label errors and ungradable problems:** a wrong label can make a problem look unsolvable. In the 200-problem pilot, 5 of 75 never-solved problems were bad items (wrong labels, an answer the grader can't match, a missing diagram, an estimation question). These are listed with reasons in `excluded_problems.csv` and dropped before binning; the never-solved set from the full run will be curated the same way.
- **Mixed sources:** DeepScaleR merges AIME, AMC, Omni-MATH and Still, so difficulty levels may partly differ by source.
- **Missing solutions:** 82% of rows have no `solution`, in one continuous block from about row 7,500 onward. The column can't supply SFT data, and rows that have one aren't a random sample, so we generate SFT solutions with Qwen3-8B.
- **Near-duplicates:** only exact duplicates are removed, so reworded problems could fall in different splits.

## Pilot results

From 200 problems at temperature 0.6 and top-p 1.0 (`data_analysis.ipynb`), before the switch to top-p 0.95:

- **Bin shares:** never 38%, hard 24%, medium 18%, easy 21%; the histogram is U-shaped.
- **Full run:** medium is the binding bin; about 6,500-8,500 problems with a validation split.
- **Difficulty is real:** correct counts vary about 6 times more than equal difficulty would give.
- **Bins are noisy:** a hard problem stays hard on rescoring only about 58% of the time.
- **Token cap:** no correct attempt exceeded 2,048 tokens; 4,096 is ample for base-model scoring.
- **Never-solved:** 5 of 75 were bad items, now in `excluded_problems.csv`.

## References

- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. ICLR 2026. arXiv:2506.09026. Code: github.com/ars22/e3
- Yue et al. (2025). Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? arXiv:2504.13837
- Luo et al. (2025). DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL.
