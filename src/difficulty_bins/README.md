# Difficulty bins

Score DeepScaleR problems with the base model and split them by difficulty.

## Settings

| Setting | Value |
|---|---|
| Model | Qwen/Qwen3-1.7B-Base |
| Problems | 8,500 from DeepScaleR (empty answers and exact duplicates removed, shuffled with seed 0) |
| Answers per problem | 10 |
| Temperature / top-p | 0.6 / 0.95 |
| Max tokens | 4,096 (cut-off answers count as wrong) |
| Levels (correct out of 10) | easy 7-10, medium 3-6, hard 1-2, never 0 |
| Split per level | 200 test, 100 validation, 1,200 SFT training (random, seed 0); the rest left over |
| Seed | 0 |

## Method

1. **Load problems** (`load_problems`): read `agentica-org/DeepScaleR-Preview-Dataset`, give each row the ID `dsr_{row number}`, drop rows with an empty problem or answer and exact duplicate problems, shuffle with seed 0, and take the first 8,500. The same shuffled order is used for every later block of problems (`--skip`).
2. **Prompt:** every problem is shown with `build_prompt` (`src/prompt.py`): the problem plus "Please reason step by step, and put your final answer within \boxed{}." in Qwen's chat format. Every later step uses the same prompt.
3. **Sample** 10 answers per problem with vLLM (`src/generate.py`), stopping at `<|im_end|>` or `<|endoftext|>`, 500 problems per saved chunk.
4. **Grade** each answer (`src/grading.py`): the last `\boxed{}` is compared with the reference answer by math-verify. An answer cut off at 4,096 tokens is wrong.
5. **Assign levels** (`assign_bin`) from the number of correct answers.
6. **Split** (`make_splits`): within each level, draw 200 test, 100 validation and 1,200 train problems at random (seed 0); the rest are `leftover`, and never-solved problems are labeled `never`. Each problem is in exactly one split.

## Run

On a CUDA GPU, after `pip install -r requirements-gpu.txt`:

```bash
python scripts/difficulty_bins.py --n 8500 --out-dir output/difficulty_bins_base_model
```

The other settings above are the script's defaults. Results are saved in chunks, so a stopped run resumes where it left off.

## Files

| File | What it does |
|---|---|
| `src/difficulty_bins/difficulty_bins.py` | loads problems, assigns levels, makes the splits |
| `scripts/difficulty_bins.py` | runs the whole step |
| `notebooks/difficulty_bins/scoring_gpu.ipynb` | the run as we actually did it (GPU) |
| `notebooks/difficulty_bins/data_analysis.ipynb` | analysis of the scores (no GPU) |
