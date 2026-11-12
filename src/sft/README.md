# SFT

Step 3: fine-tune Qwen3-1.7B-Base on each level's teacher solutions, giving SFT-easy, SFT-medium and SFT-hard.

**Status:** code done; tests pass, and a dry run with real TRL 1.17 / transformers 5.22 on a tiny Qwen3 model ran end to end (masking check, 5 epochs, per-bin validation loss, checkpoints, `final/`). Waiting for step 2 data.

## Files

| File | What it does |
|---|---|
| `src/sft/sft.py` | `load_sft_splits`: step 2's files as TRL prompt-completion datasets |
| `scripts/sft.py` | one SFT run (TRL `SFTTrainer`) |
| `scripts/sft.sbatch` | the cluster job: `sbatch scripts/sft.sbatch medium` |
| `tests/test_sft.py` | tests for the data loading |

## Running it

```bash
sbatch scripts/sft.sbatch medium
```

Outputs in `output/sft/{bin}/`: `final/` (model and tokenizer), per-epoch checkpoints, `log_history.json`, `run_settings.json`.

## Method

- **Standard TRL SFT.** Data in prompt-completion format: the prompt is `build_prompt(problem)`, the completion the teacher's answer. TRL computes the loss on the completion only and appends `<|im_end|>`, so the model learns to stop.
- **Three runs**, each from the base model, one per level. Same settings for all three.
- **Same number of problems and steps per run.** Step 2 trims every level's train set to the same size, so with the same batch size and epochs, every run takes the same number of optimizer steps. Hard answers are longer, so SFT-hard sees more tokens; report tokens per run.
- **Validation loss on all three levels** in every run (`eval_easy_loss`, `eval_medium_loss`, `eval_hard_loss`), once per epoch. Training loss falling while validation loss rises means memorizing. Test is not touched until evaluation.
- **Starting hyperparameters** follow s1, the closest published recipe (about 1,000 distilled math traces, full fine-tune): learning rate 1e-5, cosine schedule, 5% warmup, weight decay 1e-4, 16 examples per step, bfloat16. Epochs: 5, as in s1.
- **Tuning before the real runs:** a small learning-rate sweep (e.g. 5e-6, 1e-5, 2e-5) on SFT-medium, chosen by validation accuracy (sampled answers graded with `src/grading.py`, from the evaluation step) and validation loss. Then the same settings for all three.
- `max_length` is 5,120: prompt (under 1,024 tokens) plus answer (at most 4,096). TRL's default of 1,024 would cut answers.

## Open

- Whether to pick the final or the best-validation checkpoint.
- Disk: 5 per-epoch checkpoints plus `final/` is about 20 GB per run, about 60 GB for all three.
- `warmup_steps=0.05` as a share of steps needs transformers 5. On 4.x it means almost no warmup; there, switch to `warmup_ratio`.
- Memory: a full fine-tune of 1.7B with AdamW should fit a 40 GB A100 with gradient checkpointing (on by default in TRL). If not, lower `--batch-size` and raise `--grad-accum` to keep 16 per step.
- `vllm` and `trl` both pin `transformers`; check that one environment can hold both, or use two.

## References

- Muennighoff et al. (2025). s1: Simple test-time scaling. arXiv:2501.19393.
- TRL `SFTTrainer` documentation (v1.17), huggingface.co/docs/trl/sft_trainer.
