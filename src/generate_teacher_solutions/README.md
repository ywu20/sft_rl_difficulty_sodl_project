# Teacher solutions (SFT data)

Qwen3-8B writes one correct solution for every train and validation problem of the easy, medium and hard levels. These solutions are the SFT targets.

## Settings

| Setting | Value |
|---|---|
| Teacher | Qwen/Qwen3-8B, thinking mode off |
| Problems | the train (1,200) and validation (100) problems of each level, from the difficulty bins |
| Temperature / top-p / top-k | 0.7 / 0.8 / 20 (Qwen3 model card, non-thinking mode) |
| Max tokens | 4,096 |
| Attempts | up to 8 per problem, until one is usable |
| Usable answer | correct, not cut off, no `<think>` |
| Kept per problem | the first usable answer |
| Train size | every level cut to the smallest level's count, 954 (seed 0) |
| Validation size | kept whole: 99 easy, 91 medium, 84 hard |
| SFT prompt | the same prompt the student is scored with (`src/prompt.py`) |
| Seed | 0 for the first attempt, 1 for the second, and so on (a new seed each retry, so it doesn't repeat the same answer); 0 for cutting the train sets |

## Method

1. **Select** the train and validation problems of the easy, medium and hard levels.
2. **Attempt 1:** Qwen3-8B answers every problem once (vLLM; the student's prompt with thinking turned off), in chunks of 500.
3. **Grade** each answer right away. Usable = correct (math-verify), not cut off, and no `<think>`.
4. **Retry** only the problems without a usable answer, with a new seed each time, up to 8 attempts.
5. **Keep** the first usable answer per problem. Problems with none after 8 attempts are dropped.
6. **Equal train sizes** (`build_sft`): cut every level's train set at random to the smallest level's count (954); validation sets are kept whole.
7. **Save** one file per level and split, with the student prompt (`build_prompt`) and the teacher's answer as the SFT target.

## Run

On an A100 (Qwen3-8B does not fit on a T4), after `pip install -r requirements-gpu.txt`. It reads the problems written by the difficulty-bins run:

```bash
python scripts/generate_teacher_solutions.py --problems output/difficulty_bins_base_model/problems.parquet
```

The other settings above are the script's defaults. It writes `output/sft_data/{level}_{split}.parquet`; results are saved in chunks, so a stopped run resumes where it left off.

## Files

| File | What it does |
|---|---|
| `src/generate_teacher_solutions/generate_teacher_solutions.py` | teacher prompt, picking the usable answer, equal train sizes |
| `scripts/generate_teacher_solutions.py` | runs the whole step |
| `scripts/teacher.sbatch` | the Slurm job we used |
| `notebooks/generate_teacher_solutions/data_analysis.ipynb` | analysis of the solutions (no GPU) |
