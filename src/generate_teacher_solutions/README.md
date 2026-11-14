# Teacher solutions (SFT data)

Step 2: Qwen3-8B writes one correct solution for every train and val problem from step 1. These become the SFT targets.

## Files

| File | What it does |
|---|---|
| `src/generate_teacher_solutions/generate_teacher_solutions.py` | `teacher_prompt`, `generate_solutions`, `keep_rates`, `build_sft` |
| `scripts/generate_teacher_solutions.py` | the GPU run: `sample_bin` (attempts for one bin) and `main` |
| `tests/test_generate_teacher_solutions.py`, `tests/test_generate_teacher_solutions_script.py` | tests, no GPU (fake vLLM) |

Shared code: `src/generate.py` (`load_model`, `generate`), `src/grading.py`, `src/prompt.py`.

## Running it

On an A100 (`c12m85-a100-1`). Download the model first on a CPU node (`hf download Qwen/Qwen3-8B` with `HF_HOME` on scratch), so the GPU job doesn't sit idle.

```bash
python scripts/generate_teacher_solutions.py --problems output/difficulty_bins_base_model/problems.parquet
```

Pilot one chunk interactively first (accuracy, truncation, tokens/s; watch `nvidia-smi`). Run the full job with `sbatch`, not Jupyter, with 4 hours of wall time. Estimated 1.5-2 hours. Reruns resume from saved chunks.

**Outputs** in `output/sft_data/`:

- `responses/{bin}/attempt{A}_chunk_XXXX.parquet`: every attempt, saved as it goes (temporary)
- `responses.parquet`: every attempt, all bins. The copy to keep.
- `{bin}_{split}.parquet`: the SFT data (id, bin, split, prompt, response, n_tokens)
- `settings.json`: sampling settings; a rerun with different settings stops

**Shared on Hugging Face** as the public dataset `yuqing-wu/sodl-sft-data`. `dataset_card.md` in this folder is its README (file structure, columns, keep rates, caveats). Upload the data, then the card:

```bash
hf upload yuqing-wu/sodl-sft-data output/sft_data . --repo-type dataset --exclude "responses/*"
```

```bash
hf upload yuqing-wu/sodl-sft-data src/generate_teacher_solutions/dataset_card.md README.md --repo-type dataset
```

## Method

Rejection sampling: each problem gets attempts until one is usable, up to 8.

1. Attempt 0: one answer for every train and val problem, in one batched vLLM call per chunk.
2. Grade each answer right away and save it with a `correct` column.
3. Attempt 1: only problems with no usable answer yet. Repeat up to attempt 7. Each attempt uses seed + attempt, or it would repeat the previous answer.
4. Keep the earliest usable answer per problem (`generate_solutions`). Usable means correct, not truncated, and no `<think>`.
5. Trim every bin's train set to the smallest bin's size (`build_sft`). Val is kept whole.
6. The SFT prompt is `build_prompt(problem)`, without the think block, the same prompt the student is scored and evaluated with.

## Design choices

- **Teacher: Qwen3-8B, thinking off.** Thinking traces run to thousands of tokens and wouldn't fit the 4,096 cap. Keeping only the short ones would bias each bin toward its easiest problems, and long traces are hard for a 1.7B model to imitate. Non-thinking answers are close to the student's own style.
- **Sampling: temperature 0.7, top-p 0.8, top-k 20.** These are the Qwen3 model card settings for non-thinking mode. Max 4,096 tokens, the student's cap.
- **One trace per problem.** Keeping every correct trace would give easy problems more traces than hard ones (the DART-Math bias) and bring back the data-quantity confound. It's DART-Math's "Uniform" with one trace per problem.
- **Earliest usable answer = a random correct answer.** Attempts are independent draws, so the first usable one is as fair as picking at random. Picking the shortest would teach a terser style.
- **Same cap (8) for every bin**, one attempt per batch. No answers are wasted on problems already solved. About as fast as larger batches; see the runtime estimate below.
- **Only train and val get traces.** Test and never-solved problems are never trained on.

## Expected numbers (to check after the pilot)

| | easy | medium | hard |
|---|---|---|---|
| Base model accuracy (step 1) | 89% | 43% | 14% |
| Teacher accuracy per attempt (guess) | 90-95% | 70-80% | 50-65% |
| Kept within 8 attempts (guess) | ~99% | ~98% | 85-95% |

Hard sets the train size for every bin: roughly 1,000-1,150 of 1,200.

## Limitations and open questions

- **Hard train is easier than hard test.** Hard problems the teacher can't solve drop out of train but stay in test. Report keep rates, and consider splitting hard results by "teacher solved it" vs. not.
- **Correct answer ≠ correct reasoning.** A trace can reach the right answer by luck, more likely on hard problems. Hand-check about 30 traces per bin and report the share with bad reasoning.
- **Backfilling hard from its 322 leftovers** would keep train sizes near 1,200. Not implemented; decide after the pilot's keep rate.
- **A version with more traces per problem** (DART-Math style) is a possible ablation, not part of the main runs.

## References

- Qwen Team (2025). Qwen3 Technical Report. arXiv:2505.09388.
- Yuan et al. (2023). Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (RFT). arXiv:2308.01825.
- Tong et al. (2024). DART-Math: Difficulty-Aware Rejection Tuning for Mathematical Problem-Solving. arXiv:2407.13690.
