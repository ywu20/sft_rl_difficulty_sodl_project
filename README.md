# How training-problem difficulty shapes SFT and RL

Fine-tuning Qwen3-1.7B-Base on DeepScaleR math problems with SFT and then GRPO, to see how the difficulty of the training problems changes the model's outputs and weights. Team: Yuqing Wu, Tingxuan Wu.

- **RQ1:** How does training difficulty affect the weights and the output distribution? Three SFT runs (easy, medium, hard) and three RL runs (easy, medium, hard) from a shared SFT checkpoint.
- **RQ2:** What difficulty mixture works best for SFT and RL? A few mixtures if compute allows.
- **RQ3 (optional):** Do gains transfer to out-of-distribution problems?

## Steps

Each step has its own README with its files, how to run it, outputs, method and open questions.

| Step | README | Status |
|---|---|---|
| 1. Difficulty bins | [src/difficulty_bins](src/difficulty_bins/README.md) | Done: 8,500 problems scored, splits locked |
| 2. SFT data (teacher solutions) | [src/generate_teacher_solutions](src/generate_teacher_solutions/README.md) | Code done, tests pass; pilot on the cluster next |
| 3. SFT | [src/sft](src/sft/README.md) | Code done, tests and a CPU dry run pass; waiting for step 2 data |
| 4. RL | [src/rl](src/rl/README.md) | Not started |
| 5. Evaluation | [src/evaluation](src/evaluation/README.md) | pass@k estimator in progress |

Each step's design decisions, with their reasons and sources, are in that step's README.

## Problem blocks

Every step draws problems from the same shuffled DeepScaleR order (`load_problems` with seed 0; 39,129 usable problems after dropping empty and duplicate rows). `--skip` and `--n` in `scripts/difficulty_bins.py` select a block, and the blocks never overlap. A different `--seed` reshuffles the order, so scoring runs always keep seed 0.

| Problems (position in the shuffled order) | Used by | Scored by | Sampling | Output |
|---|---|---|---|---|
| 1–8,500 (`--n 8500`) | Step 1: base-model bins; SFT train/val; the old test split | base model | T 0.6, top-p 0.95 | `output/difficulty_bins_base_model/` |
| 8,501–10,000 (`--skip 8500 --n 1500`) | Step 5: evaluation block (labels for the evaluation groups) | base model | T 0.6, top-p 0.95 | `output/eval_block_base/` |
| 10,001–24,000 (`--skip 10000 --n 14000`; can grow to 29,129) | Step 4: RL problems (bins, train/val/test) | each SFT model (`checkpoint-120`) | T 1.0, top-p 1.0 | `output/rescore_sft_{medium,hard}/` |

- **The old test split is no longer held out.** Step 1's test split (200 per level) was used to choose `checkpoint-120` in the midterm pilot. Final results use the evaluation block.
- **The evaluation block can't grow.** It ends where the RL block starts, so ~270 problems in the rarest base group (medium) is the most there will be.
- **The RL block can grow** with a larger `--n` in the same output folder, up to `--n 19129` (position 29,129, the end of the dataset).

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

## Related work

Papers we use or compare against, with what each is for here. Step READMEs cite the ones that shaped a decision. Check arXiv IDs before citing in the report.

**Difficulty and training data**
- Setlur et al. (2025). *e3: Learning to Explore Enables Extrapolation of Test-Time Compute for LLMs.* arXiv:2506.09026. Source of our difficulty bins (pass rate out of 10; they measure on a 32B model, we on our own base model) and of 8 GRPO rollouts per problem.
- Tong et al. (2024). *DART-Math: Difficulty-Aware Rejection Tuning for Mathematical Problem-Solving.* arXiv:2407.13690. Shows plain rejection sampling over-represents easy problems; varies traces per problem by difficulty. We vary which problems instead, with one trace each. Closest prior work to RQ2.

**Rejection sampling and distillation (SFT data)**
- Yuan et al. (2023). *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models.* arXiv:2308.01825. Rejection-sampling fine-tuning (RFT): keep all distinct correct samples. We keep one random correct teacher trace per problem so SFT sets stay comparable across bins.
- Zelikman et al. (2022). *STaR: Bootstrapping Reasoning With Reasoning.* arXiv:2203.14465. Iterative generate, keep correct, retrain (expert iteration).
- DeepSeek-AI (2025). *DeepSeek-R1.* arXiv:2501.12948. Rejection-sampled SFT data and distillation into small models (long traces, much more data than ours).
- Touvron et al. (2023). *Llama 2.* arXiv:2307.09288. Uses "rejection sampling" for best-of-N by a reward model, which is a different procedure; avoid the term clash.

**RL and what it changes**
- Shao et al. (2024). *DeepSeekMath.* arXiv:2402.03300. Introduces GRPO.
- Yue et al. (2025). *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* arXiv:2504.13837. Pass@k curves of base vs. RL models; our evaluation sampling (temperature 0.6, top-p 0.95).
- Shen et al. (2026). Per-problem effect of RL: amplifying ground truth, discovering new solutions, or amplifying wrong answers. We extend it across training difficulty.
- Zhu et al. (2025). Principal vs. off-principal weight movement under RL. Our weight analysis.

**Data, models and tools**
- Luo et al. (2025). *DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL.* The problem set.
- Qwen Team (2025). *Qwen3 Technical Report.* arXiv:2505.09388. Student (Qwen3-1.7B-Base) and teacher (Qwen3-8B, non-thinking mode, model-card sampling settings).
- Chen et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374. Unbiased pass@k estimator.
- Kwon et al. (2023). *vLLM / PagedAttention.* arXiv:2309.06180. Sampling.
- Sheng et al. (2024). *HybridFlow (verl).* arXiv:2409.19256. GRPO training.
- Hugging Face math-verify. Answer checking for scoring and the RL reward.
