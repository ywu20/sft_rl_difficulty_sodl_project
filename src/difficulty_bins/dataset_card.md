---
license: mit
language:
- en
tags:
- math
- difficulty
- reasoning
size_categories:
- 10K<n<100K
configs:
- config_name: problems
  data_files: problems.parquet
  default: true
- config_name: responses
  data_files: responses.parquet
---

# DeepScaleR problems binned by difficulty for Qwen3-1.7B-Base

8,500 math problems from DeepScaleR-Preview (Luo et al., 2025), each tried 10 times by Qwen3-1.7B-Base. Problems are sorted into difficulty levels by how many of the 10 tries were correct, then split into train, validation and test sets.

A course project (NYU, Science of Deep Learning, Fall 2026) on how training-problem difficulty affects SFT and RL. Code: the project's GitHub repository, step 1 (`src/difficulty_bins`).

## Files

| File | Rows | What it is |
|---|---|---|
| `problems.parquet` | 8,500 | one row per problem, with its difficulty level and split |
| `problems.csv` | 8,500 | the same table as CSV |
| `responses.parquet` | 85,000 | every attempt: 10 per problem |
| `settings.json` | | the sampling settings used |

```python
from datasets import load_dataset
problems = load_dataset("yuqing-wu/sodl-difficulty-bins", "problems", split="train")
responses = load_dataset("yuqing-wu/sodl-difficulty-bins", "responses", split="train")
```

(`split="train"` here is just the name Hugging Face gives a single file. The project's own splits are the `split` column.)

### `problems.parquet`

| Column | Type | Meaning |
|---|---|---|
| `id` | str | `dsr_` plus the problem's row number in DeepScaleR-Preview, e.g. `dsr_32284`. The key that joins every file in this project. |
| `problem` | str | the problem text |
| `answer` | str | the reference answer from DeepScaleR |
| `n_correct` | int | correct tries out of 10 |
| `mean_tokens` | float | mean length of the 10 responses, in tokens |
| `frac_truncated` | float | share of the 10 responses cut off at 4,096 tokens |
| `bin` | str | `easy` (7-10 correct), `medium` (3-6), `hard` (1-2), `never` (0) |
| `split` | str | `train`, `val`, `test`, `leftover`, or `never` |

### `responses.parquet`

| Column | Type | Meaning |
|---|---|---|
| `id` | str | the problem |
| `sample` | int | which try, 0-9 |
| `response` | str | the model's full response (everything after the prompt) |
| `answer` | str | the reference answer, repeated for convenience |
| `n_tokens` | int | response length in tokens |
| `truncated` | bool | cut off at 4,096 tokens before finishing |
| `correct` | bool | final `\boxed{}` answer matches the reference (checked with math-verify) |

## Splits

| bin | test | val | train | leftover | total |
|---|---|---|---|---|---|
| easy | 200 | 100 | 1,200 | 151 | 1,651 |
| medium | 200 | 100 | 1,200 | 30 | 1,530 |
| hard | 200 | 100 | 1,200 | 322 | 1,822 |
| never | | | | | 3,497 |

- Each level gets the same number of test, val and train problems, picked at random (seed 0). The rest is `leftover`, unused for now.
- `never` problems (0 of 10 correct) are never trained on. They are a held-out set of problems the base model can't solve.
- Duplicate problems were removed before splitting, and every problem is in exactly one split.
- The splits are locked (2026-11-11). Later steps read them from here.

## How it was made

- **Model:** Qwen/Qwen3-1.7B-Base, with vLLM.
- **Prompt** (Qwen chat format):
  ```
  <|im_start|>user
  {problem}
  Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
  <|im_start|>assistant
  ```
- **Sampling:** 10 tries per problem, temperature 0.6, top-p 0.95, at most 4,096 tokens, seed 0. Stops at `<|im_end|>` or `<|endoftext|>`.
- **Grading:** the last `\boxed{...}` in the response is compared with the reference answer using Hugging Face math-verify.
- **Levels** follow e3 (Setlur et al., 2025), except that e3 measures difficulty on a 32B model and we use the 1.7B model we fine-tune.

Average per level: easy 8.9 of 10 correct and 498 tokens; medium 4.2 and 904; hard 1.4 and 1,112; never 0 and 1,212.

## Caveats

- **A score out of 10 is noisy.** Some problems land in a level partly by luck. Evaluate the base model on fresh samples, not these 10 tries, or regression to the mean will make fine-tuned models look better than they are.
- **Difficulty is relative to this model** and these sampling settings. Another model would sort the problems differently.

## References

- Luo et al. (2025). DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL.
- Setlur et al. (2025). e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs. arXiv:2506.09026.
- Qwen Team (2025). Qwen3 Technical Report. arXiv:2505.09388.
