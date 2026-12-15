# Output distribution

Look at the 64 test answers of every model on each problem: which answers it gives and how often, and how that changes from the base model to SFT and from SFT to RL. Runs on CPU from the evaluation answers; no new sampling.

## Settings

| Setting | Value |
|---|---|
| Models | base, SFT-easy / medium / hard (`checkpoint-120`), five RL runs (`checkpoint-300`, step 150) |
| Answers | the 64 test answers per problem from the evaluation, 800 problems |
| Sampling | fine-tuned models at temperature 1.0 / top-p 1.0; the base model at 0.6 / 0.95 |
| Same answer | answers that math-verify parses to the same expression; every form of the right answer counts as one |
| No answer | a wrong answer without `\boxed{}` (almost always cut off at 4,096 tokens) |
| Categories (Shen et al., 2026) | top-3 = the 3 most common answers; a "tail" answer has probability < 0.05 (at most 3 of 64) |
| Entropy vs pass@1 | before = answers 0-31 of the starting model, after = answers 32-63 of the trained model |

## Method

1. **Extract answers** (`extract_answers.py`): parse each answer's final expression with math-verify, the same parser as grading, and store a canonical form, so equivalent answers share one key. Right answers all get the key `<correct>`; wrong answers without `\boxed{}` get `<none>`.
2. **Count** each answer's share of the 64 answers per problem and model; this is the output distribution.
3. **Categories** (`answer_types.py`): compare each SFT model with the base model and each RL run with its SFT start, and label every problem: ground-truth amplification, tail discovery, top-k correction, ground-truth regression, wrong-mode amplification or other.
4. **Entropy vs pass@1:** per problem, the change in the entropy of the answers and in the share of right answers, using separate halves of the 64 answers for before and after, so sampling noise isn't shared; a model compared with itself gives the no-change baseline.
5. **Viewer** (`answer_dist.py`): one bar chart per problem, Base | SFT | RL, with the right answer marked; exported as the blog's interactive viewer.

## Run

No GPU needed, after `pip install -r requirements.txt`. Extract the answers (downloads the evaluation answers from Hugging Face):

```bash
python src/output_distribution/extract_answers.py --out-dir output/output_distribution
```

Then run `notebooks/analysis/output_distribution_analysis.ipynb` for the categories and entropy plots. To rebuild the blog's answer viewer:

```bash
python src/output_distribution/answer_dist.py html answer_distribution.html
```

## Files

| File | What it does |
|---|---|
| `extract_answers.py` | pulls a canonical final answer out of every test answer |
| `answer_types.py` | the Shen et al. categories per problem |
| `answer_dist.py`, `answer_viewer_template.html` | per-problem answer plots and the interactive viewer |
| `vendor/katex/` | renders the problems' math in the viewer |
| `notebooks/analysis/output_distribution_analysis.ipynb` | all output-distribution figures (no GPU) |
