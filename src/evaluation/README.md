# Evaluation

Step 5: measure every model on the same held-out problems, and compare pass@k curves of the base, SFT and RL models (Yue et al., 2025).

**Status:** plan settled, code partly done. The scoring script already works as the evaluation runner; `src/evaluation/pass_at_k.py` is still to write. Pilot pass@1 results (T4) were used for the midterm checkpoint.

## Files

| File | What it does |
|---|---|
| `src/evaluation/pass_at_k.py` | `pass_at_k`, `pass_at_k_curve`: the unbiased pass@k estimator (Chen et al., 2021). To write. |
| `scripts/difficulty_bins.py` | the runner: `--model`, `--skip`, `--n`, `--k`, `--no-splits` sample and grade any checkpoint on a block of problems |
| `tests/test_evaluation.py` | tests for `pass_at_k` |
| `scripts/eval_pass_k.py` | k samples per problem on the test problems (step 1's test split, 200 per level, plus the 200 never problems in `never_test_ids.txt`); writes every answer and a per-level pass@1 / pass@k summary. Tested in `tests/test_eval_script.py` |
| `scripts/eval.sbatch` | the cluster job: `sbatch scripts/eval.sbatch sft_hard yuqing-wu/sodl-sft-hard --subfolder final` |
| `src/evaluation/never_test_ids.txt` | the 200 hand-checked never-solved test problems (no wrong answers, missing figures, ill-posed or multi-part questions) |

## Models

Nine models, each evaluated the same way:

- the base model, Qwen3-1.7B-Base
- SFT-medium and SFT-hard (`final/` of each run)
- six RL models: three RL buckets from each SFT model (2 × 3)

## Problems

- **A block of 1,500 new problems**, 8,501-10,000 of the shuffled order, right after the 8,500 scored in step 1 (`--skip 8500 --n 1500`, labels in `output/eval_block_base/`). None of them are used for SFT data, RL data or step-1 binning. See "Problem blocks" in the top-level README.
- **Not step 1's test split:** that split was used to choose `checkpoint-120` in the midterm pilot, so it is no longer held out.
- **Groups by base-model difficulty**, the same for every model: easy (7-10 correct of 10), medium (3-6), hard (1-2), never (0). The labels come from a **separate** base-model scoring run on the block (10 tries, same sampling as below). The evaluation samples are fresh, so the base model's own results aren't biased by the tries that sorted the problems (regression to the mean).
- **The same number of problems per group**, picked at random from the block: 200 per group (open: up to 500).
- **No filtering:** the never group keeps every problem the base model got 0 of 10 on, including answers spelled in words and estimation questions.
- **RL never touches the block:** RL's re-scoring starts right after it (`--skip 10000`), so the block can't grow. Its rarest group (medium, ~270 expected) caps the group size.

## Two tiers

| Tier | Models | Problems | Samples per problem | Gives |
|---|---|---|---|---|
| **Small k** | all 9 | the evaluation block, groupable by base or SFT difficulty | **16** | pass@1 to pass@16 for every model and grouping, incl. the base × SFT difficulty cross-table |
| **Large k** | all 9 (or base + 6 RL) | the four base-difficulty groups | **256** (open: 128) | pass@k curves up to k = 256; the sharpening question |

## Sampling

The same hyperparameters as difficulty scoring for the base model, for every model: temperature **0.6**, top-p **0.95**, max **4,096** tokens. Also: stop at `<|im_end|>` and `<|endoftext|>`, prompt from `build_prompt` (`src/prompt.py`), grading with math-verify (`src/grading.py`), fixed seed.

Every answer is kept with its `n_tokens`, not just the counts, so per-problem analyses (which problems a model newly solves or loses) and answer-length analyses are possible later.

## Cost (GPU-hours on an A100)

About 25,000 answers per GPU-hour, measured in step-1 scoring; answer length changes this.

| Part | Per model | 9 models |
|---|---|---|
| Large k: 4 groups × 200 × 256 | ~8 | ~74 |
| Large k at 128 instead | ~4 | ~37 |
| Small k: ~1,500 problems × 16 | ~1 | ~9 |
| Labeling the block (base, once; SFT, once per SFT model) | | ~1-2 |

Jobs stop at 8 hours; longer runs are chained, and the script resumes from saved chunks.

## Who runs what

- Pilot pass@1 on a free Colab T4 (float16, a few samples per problem). Compare models only within the same hardware. These numbers are preliminary and not reported as results.
- The main evaluation on an A100 in bf16, with exact commands per model, so nothing is left to choose when running it.

## Analysis

- pass@k curves per group and model: does RL beat base at small k but fall behind at large k (sharpening, Yue et al.)?
- The never group: does any model solve problems the base model never did?
- Base × SFT difficulty cross-table: what SFT changed, and RL results in the SFT model's own buckets.
- Answer length per group and model.

## Open

- Problems per group: 200, 300 or 500.
- Large-k n: 256 or 128; the never group at full n or 64.
- Large k for all 9 models or only base + RL.

## References

- Yue et al. (2025). Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? arXiv:2504.13837.
- Chen et al. (2021). Evaluating Large Language Models Trained on Code. arXiv:2107.03374.
