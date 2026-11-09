# How training-problem difficulty shapes SFT and RL

Fine-tuning Qwen3-1.7B-Base on DeepScaleR math problems with SFT and then GRPO, to see how the difficulty of the training problems changes the model's outputs and weights. Team: Yuqing Wu, Tingxuan Wu.

- **RQ1:** How does training difficulty affect the weights and the output distribution? Three SFT runs (easy, medium, hard) and three RL runs (easy, medium, hard) from a shared SFT checkpoint.
- **RQ2:** What difficulty mixture works best for SFT and RL? A few mixtures if compute allows.
- **RQ3 (optional):** Do gains transfer to out-of-distribution problems?

## Steps

Each step has its own README with its files, how to run it, outputs, method and open questions.

| Step | README | Status |
|---|---|---|
| 1. Difficulty bins | [src/difficulty_bins](src/difficulty_bins/README.md) | Pilot of 200 problems done; full run next, on the cluster |
| 2. SFT data | [src/sft_data](src/sft_data/README.md) | Not started |
| 3. SFT | [src/sft](src/sft/README.md) | Not started |
| 4. RL | [src/rl](src/rl/README.md) | Not started |
| 5. Evaluation | [src/evaluation](src/evaluation/README.md) | pass@k estimator in progress |

Each step's design decisions, with their reasons and sources, are in that step's README.

## Layout

```
src/                  code, imported by scripts and notebooks
  prompt.py           the one prompt format for every step
  generate.py         sampling with vLLM
  grading.py          checks a boxed answer; also the RL reward
  <step>/             one folder per step, with its README
scripts/              command-line runs of each step
notebooks/<step>/     notebooks per step: runs that need a GPU, and analysis that doesn't
tests/                tests, runnable without a GPU or internet
output/               results; not code
```

## Setup

**Local, no GPU** (editing, tests, analysis notebooks):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install ipykernel pandas pyarrow numpy datasets matplotlib "math-verify[antlr4_13_2]"
```

```bash
.venv/bin/python tests/test_difficulty_bins.py
```

**GPU machine** (scoring and training): `vllm` needs a CUDA GPU, so install the full requirements there:

```bash
pip install -r requirements.txt
```
