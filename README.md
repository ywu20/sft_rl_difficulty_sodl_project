# How training-problem difficulty shapes SFT and RL

Fine-tuning Qwen3-1.7B-Base on DeepScaleR math problems with SFT and then GRPO, to see how the difficulty of the training problems changes the model's outputs and weights. Team: Yuqing Wu, Tingxuan Wu.

Some of the evaluation code we used (pass@k runs) is in Tingxuan's repo: [github.com/Winnie1221/sodl-eval](https://github.com/Winnie1221/sodl-eval).

**Question:** How does the difficulty of the training problems affect pass@k, the output distribution and the weights after SFT and after RL?

- **SFT:** three runs from the base model, on easy (7-10), medium (3-6) and hard (1-2) problems, scored by the base model.
- **RL (GRPO):** five runs, from SFT-medium on bins 1-2, 3-4 and 5-7, and from SFT-hard on bins 1-2 and 5-7, scored by each SFT model. Plus one random-reward control (SFT-medium × 5-7).
- **Analysis:** pass@k on a held-out test set (200 problems per base-model group, 64 answers each), output distribution changes, and weight changes (update masks, principal angles).

## Models and data

Checkpoints used in the blog's analysis. Base model: [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base).

| Model | Hugging Face repo | Checkpoint used |
|---|---|---|
| SFT-easy | [yuqing-wu/sodl-sft-easy](https://huggingface.co/yuqing-wu/sodl-sft-easy) | `checkpoint-120` |
| SFT-medium | [yuqing-wu/sodl-sft-medium](https://huggingface.co/yuqing-wu/sodl-sft-medium) | `checkpoint-120` |
| SFT-hard | [yuqing-wu/sodl-sft-hard](https://huggingface.co/yuqing-wu/sodl-sft-hard) | `checkpoint-120` |
| RL SFT-medium × 1-2 | [yuqing-wu/sodl-rl-sft-medium-1-2](https://huggingface.co/yuqing-wu/sodl-rl-sft-medium-1-2) | `checkpoint-300` (step 150) |
| RL SFT-medium × 3-4 | [yuqing-wu/sodl-rl-sft-medium-3-4](https://huggingface.co/yuqing-wu/sodl-rl-sft-medium-3-4) | `checkpoint-300` (step 150) |
| RL SFT-medium × 5-7 | [yuqing-wu/sodl-rl-sft-medium-5-7](https://huggingface.co/yuqing-wu/sodl-rl-sft-medium-5-7) | `checkpoint-300` (step 150) |
| RL SFT-hard × 1-2 | [yuqing-wu/sodl-rl-sft-hard-1-2](https://huggingface.co/yuqing-wu/sodl-rl-sft-hard-1-2) | `checkpoint-300` (step 150) |
| RL SFT-hard × 5-7 | [yuqing-wu/sodl-rl-sft-hard-5-7](https://huggingface.co/yuqing-wu/sodl-rl-sft-hard-5-7) | `checkpoint-300` (step 150) |
| RL SFT-medium × 5-7, random reward | [yuqing-wu/sodl-rl-sft-medium-5-7-random](https://huggingface.co/yuqing-wu/sodl-rl-sft-medium-5-7-random) | validated up to step 100 |
| RL SFT-medium × 1-2, 8,192-token cap | [TW3196/sodl-rl-sft_medium_1-2_8k](https://huggingface.co/TW3196/sodl-rl-sft_medium_1-2_8k) | partial run (truncation comparison only) |
| RL SFT-medium × 5-7, 8,192-token cap | [TW3196/sodl-rl-sft_medium_5-7_8k](https://huggingface.co/TW3196/sodl-rl-sft_medium_5-7_8k) | partial run (truncation comparison only) |
| RL SFT-hard × 1-2, 8,192-token cap | [TW3196/sodl-rl-sft_hard_1-2_8k](https://huggingface.co/TW3196/sodl-rl-sft_hard_1-2_8k) | partial run (truncation comparison only) |
| RL SFT-hard × 5-7, 8,192-token cap | [TW3196/sodl-rl-sft_hard_5-7_8k](https://huggingface.co/TW3196/sodl-rl-sft_hard_5-7_8k) | partial run (truncation comparison only) |

RL checkpoint-N is rollout step N/2 (two updates per step).

| Dataset | Hugging Face repo |
|---|---|
| Base-model difficulty scores and splits | [yuqing-wu/sodl-difficulty-bins](https://huggingface.co/datasets/yuqing-wu/sodl-difficulty-bins) |
| SFT data (Qwen3-8B solutions) | [yuqing-wu/sodl-sft-data](https://huggingface.co/datasets/yuqing-wu/sodl-sft-data) |
| RL problems re-scored by SFT-medium | [yuqing-wu/sodl-rescore-sft-medium](https://huggingface.co/datasets/yuqing-wu/sodl-rescore-sft-medium) |
| RL problems re-scored by SFT-hard | [yuqing-wu/sodl-rescore-sft-hard](https://huggingface.co/datasets/yuqing-wu/sodl-rescore-sft-hard) |
| Test set (200 problems per group) | [yuqing-wu/sodl-test-set](https://huggingface.co/datasets/yuqing-wu/sodl-test-set) |
| Test set re-scored by the SFT models (for regrouping) | [yuqing-wu/sodl-rescore-test-sft](https://huggingface.co/datasets/yuqing-wu/sodl-rescore-test-sft) |
| Test answers, 64 per problem, T 1.0 | [yuqing-wu/sodl-eval-pass64-t1](https://huggingface.co/datasets/yuqing-wu/sodl-eval-pass64-t1) |
| Test answers, 64 per problem, T 0.6 | [yuqing-wu/sodl-eval-pass64-t06](https://huggingface.co/datasets/yuqing-wu/sodl-eval-pass64-t06) |
| Test answers, 64 per problem, T 1.0 (includes SFT-easy and the random-reward run) | [TW3196/sodl-test-pass64-t1](https://huggingface.co/datasets/TW3196/sodl-test-pass64-t1) |
| Earlier evaluation rollouts (pass@64 and pass@256) | [TW3196/sodl-eval-rollouts](https://huggingface.co/datasets/TW3196/sodl-eval-rollouts) |

## Steps

Each step has its own README with its files, how to run it, outputs and method.

| Step | Code | What it produced |
|---|---|---|
| 1. Difficulty bins | [src/difficulty_bins](src/difficulty_bins/README.md) | 8,500 problems scored by the base model; train/val/test splits |
| 2. SFT data (teacher solutions) | [src/generate_teacher_solutions](src/generate_teacher_solutions/README.md) | Qwen3-8B solutions, 954 train + 84-99 val problems per level |
| 3. SFT | [src/sft](src/sft/README.md) | SFT-easy, SFT-medium, SFT-hard (`checkpoint-120` used) |
| 4. RL | [src/rl](src/rl/README.md) | Re-scoring by the SFT models; five GRPO runs and the random-reward control |
| 5. Evaluation | [src/evaluation](src/evaluation/README.md) | pass@1 to pass@64 on the test set at T 1.0 (base model also at T 0.6) |
| 6. Output distribution | [src/output_distribution](src/output_distribution/README.md), notebook [notebooks/analysis/output_distribution_analysis.ipynb](notebooks/analysis/output_distribution_analysis.ipynb) | Answer distributions and per-problem change categories (Shen et al.) |
| 7. Weight analysis | [src/weight_analysis](src/weight_analysis/README.md), [scripts/weight_analysis](scripts/weight_analysis), notebook [notebooks/analysis/final_weights_analysis.ipynb](notebooks/analysis/final_weights_analysis.ipynb) | Update masks, layer-wise overlap, principal angles, spectrum drift |

Each step's design decisions, with their reasons and sources, are in that step's README.

## Problem blocks

Every step draws problems from the same shuffled DeepScaleR order (`load_problems` with seed 0; 39,129 usable problems after dropping empty and duplicate rows). `--skip` and `--n` in `scripts/difficulty_bins.py` select a block, and the blocks never overlap. A different `--seed` reshuffles the order, so scoring runs always keep seed 0.

| Problems (position in the shuffled order) | Used by | Scored by | Sampling | Output |
|---|---|---|---|---|
| 1–8,500 (`--n 8500`) | Base-model difficulty bins; SFT train/val | base model | T 0.6, top-p 0.95 | `output/difficulty_bins_base_model/` |
| 8,501–10,000 (`--skip 8500 --n 1500`) | Test set (labels for the base-model groups) | base model | T 0.6, top-p 0.95 | `output/eval_block_base/` |
| 10,001–24,000 (`--skip 10000 --n 14000`) | RL problems (bins, train/val/test) | each SFT model (`checkpoint-120`) | T 1.0, top-p 1.0 | `output/rescore_sft_{medium,hard}/` |

## Layout

```
src/                  code, imported by scripts and notebooks
  prompt.py           the one prompt format for every step
  generate.py         sampling with vLLM
  grading.py          checks a boxed answer; also the RL reward
  <step>/             one folder per step, with its README
scripts/              command-line runs of each step
  weight_analysis/      weight-analysis runs (masks, overlaps, update ratios)
  blog/                 builds the blog's interactive figures
notebooks/<step>/     notebooks per step: runs that need a GPU, and analysis that doesn't
notebooks/analysis/   final analysis behind the blog: pass@k, output distribution, weights
tests/                tests, runnable without a GPU or internet
output/               results; not code
```

## Setup

**Local, no GPU** (analysis notebooks):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

**GPU machine** (scoring and training): `vllm` needs a CUDA GPU, so install the GPU requirements there:

```bash
pip install -r requirements-gpu.txt
```

**Running the analysis notebooks:** `notebooks/analysis/final_eval_pass_k.ipynb` downloads everything it needs from Hugging Face and runs on CPU. The output-distribution and weight notebooks read intermediate results under `output/`, which is not in git; rebuilding them takes the checkpoints above and the scripts in `src/output_distribution/` and `scripts/weight_analysis/`.

## Related work

Papers we use or compare against, with what each is for here. Step READMEs cite the ones that shaped a decision.

**Difficulty and training data**
- Setlur et al. (2025). *e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs.* arXiv:2506.09026. Source of our difficulty bins (pass rate out of 10; they measure on a 32B model, we on our own base model) and of 8 GRPO rollouts per problem.
- Tong et al. (2024). *DART-Math: Difficulty-Aware Rejection Tuning for Mathematical Problem-Solving.* arXiv:2407.13690. Shows plain rejection sampling over-represents easy problems; varies traces per problem by difficulty. We vary which problems instead, with one trace each.

**Rejection sampling and distillation (SFT data)**
- Yuan et al. (2023). *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models.* arXiv:2308.01825. Rejection-sampling fine-tuning (RFT): keep all distinct correct samples. We keep one random correct teacher trace per problem so SFT sets stay comparable across bins.
- Zelikman et al. (2022). *STaR: Bootstrapping Reasoning With Reasoning.* arXiv:2203.14465. Iterative generate, keep correct, retrain (expert iteration).
- DeepSeek-AI (2025). *DeepSeek-R1.* arXiv:2501.12948. Rejection-sampled SFT data and distillation into small models (long traces, much more data than ours).
- Muennighoff et al. (2025). *s1: Simple test-time scaling.* arXiv:2501.19393. Our SFT hyperparameters.

**RL and what it changes**
- Shao et al. (2024). *DeepSeekMath.* arXiv:2402.03300. Introduces GRPO.
- Yue et al. (2025). *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* arXiv:2504.13837. Pass@k curves of base vs. RL models; our base-model scoring settings (temperature 0.6, top-p 0.95).
- Liu et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective.* arXiv:2503.20783. Dr. GRPO loss and our starting RL settings.
- Yu et al. (2025). *DAPO.* arXiv:2503.14476. Clip-higher; we did not use its dynamic sampling.
- Shao et al. (2025). *Spurious Rewards: Rethinking Training Signals in RLVR.* arXiv:2506.10947. Motivates our random-reward control.
- Shen et al. (2026). *Understanding Reasoning from Pretraining to Post-Training.* arXiv:2607.16097. Per-problem change categories (ground-truth amplification, tail discovery, ...). We apply them to SFT and RL across training difficulty.
- Zhu et al. (2025). *The Path Not Taken: RLVR Provably Learns Off the Principals.* arXiv:2511.08567. Update masks and principal angles; our weight analysis.
- Mukherjee et al. (2025). *Reinforcement Learning Finetunes Small Subnetworks in Large Language Models.* arXiv:2505.11711. RL updates are sparse.

**Data, models and tools**
- Luo et al. (2025). *DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL.* The problem set.
- Qwen Team (2025). *Qwen3 Technical Report.* arXiv:2505.09388. Student (Qwen3-1.7B-Base) and teacher (Qwen3-8B, non-thinking mode, model-card sampling settings).
- Chen et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374. Unbiased pass@k estimator.
- Kwon et al. (2023). *vLLM / PagedAttention.* arXiv:2309.06180. Sampling.
- Hugging Face TRL. `GRPOTrainer` for RL, with vLLM colocated.
- Hugging Face math-verify. Answer checking for scoring and the RL reward.
