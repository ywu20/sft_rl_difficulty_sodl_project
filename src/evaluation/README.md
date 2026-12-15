# Evaluation

Measure every model on the same held-out test set and compute pass@1 to pass@64.

## Settings

| Setting | Value |
|---|---|
| Test set | 800 problems: 200 per group from 1,500 new problems (8,501-10,000 of the shuffled DeepScaleR order) |
| Groups | by the base model's correct answers out of 10: easy 7-10, medium 3-6, hard 1-2, never 0 |
| Group labels | a separate base-model scoring run (10 answers, temperature 0.6, top-p 0.95, seed 0) |
| Answers per problem | 64 |
| Temperature / top-p | 1.0 / 1.0 for every model; the base model also at 0.6 / 0.95 (the setting we report for it) |
| Max tokens | 4,096 (cut-off answers count as wrong) |
| Checkpoints | SFT `checkpoint-120`; RL `checkpoint-300` (step 150) |
| pass@k | unbiased estimator (Chen et al., 2021) from the 64 answers |
| Seed | 1 (fresh answers, not the seed-0 ones used for the group labels); 0 for picking the 200 per group |

## Method

1. **Label the problems:** the base model answers problems 8,501-10,000 ten times each (difficulty-bins script, `--no-splits`), and each problem gets a group from its correct count.
2. **Test set** (`make_test_set.py`): 200 problems per group at random (seed 0). None of these problems are used for SFT or RL.
3. **Sample** 64 new answers per problem from each model (vLLM, `build_prompt`, seed 1 so the base model's answers are not the ones used for labeling), 20 problems per saved chunk.
4. **Grade** each answer with math-verify; cut-off answers are wrong.
5. **pass@k** for k = 1 to 64 (`pass_at_k`): per problem, 1 − C(n − c, k) / C(n, k) with n = 64 answers and c correct, averaged over each group's 200 problems.

## Run

On an A100, after `pip install -r requirements-gpu.txt`.

Build the test set: label the problems with the base model, then pick 200 per group:

```bash
python scripts/difficulty_bins.py --skip 8500 --n 1500 --no-splits --out-dir output/eval_block
```

```bash
python scripts/make_test_set.py
```

Evaluate one model (here RL medium 1-2):

```bash
python scripts/eval_pass_k.py --name rl_medium_1-2 --model yuqing-wu/sodl-rl-sft-medium-1-2 --subfolder checkpoint-300 --k 64 --temperature 1.0 --top-p 1.0 --out-dir output/test_pass64_t1
```

For the base model at temperature 0.6, leave out `--temperature` and `--top-p`. On Slurm, `bash scripts/eval_t1.sh` submits every model. Answers are written to `output/test_pass64_t1/{name}/` in chunks, so a stopped run resumes where it left off. pass@k is computed in `notebooks/analysis/final_eval_pass_k.ipynb`.

## Files

| File | What it does |
|---|---|
| `src/evaluation/pass_at_k.py` | the pass@k estimator |
| `scripts/make_test_set.py` | picks the 200 test problems per group |
| `scripts/eval_pass_k.py` | samples and grades one model on the test set |
| `scripts/eval.sbatch`, `scripts/eval_t1.sh` | the Slurm jobs we used |
| `notebooks/analysis/final_eval_pass_k.ipynb` | pass@k tables and curves (no GPU) |
