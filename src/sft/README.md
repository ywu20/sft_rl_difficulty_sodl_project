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

Outputs in `output/sft_v2/{bin}/`: `final/` (model and tokenizer), a checkpoint every 30 steps, `log_history.json`, `val_loss.json` (validation loss at every evaluation, per level and averaged), `run_settings.json`. `final/` is the last step and is the model evaluation and RL use.

## First runs (output/sft, replaced)

The first SFT-medium and SFT-hard runs (kept on Hugging Face as `yuqing-wu/sodl-sft-medium-deprecated` and `yuqing-wu/sodl-sft-hard-deprecated`; `yuqing-wu/sodl-sft-medium` and `yuqing-wu/sodl-sft-hard` now hold the current runs) ended every answer with `<|im_end|>` and stored weights in bf16. They never learned to stop: at the end of a teacher answer they gave `<|im_end|>` about 0% probability (40 of 40 medium validation answers, float32), putting it on rare tokens instead. In the pilot, 26-40% of their answers had a stray foreign-script token right after the final answer, and 25-52% ran on to the 4,096-token cap. Two causes:

- `<|im_end|>` is barely trained in Qwen3-1.7B-Base: its embedding has norm 0.375 against a median of 1.62, and its nearest neighbours are rare Thai tokens.
- With weights stored in bf16, an update smaller than about 1/256 of a weight is rounded away at every step. SFT changed that embedding by at most 1.3e-3.

The current runs end answers with `<|endoftext|>`, which the base model uses to end every document, and keep float32 weights with bf16 compute.

## Method

- **Standard TRL SFT.** Data in prompt-completion format: the prompt is `build_prompt(problem)`, the completion the teacher's answer. TRL computes the loss on the completion only and appends `<|endoftext|>`, so the model learns to stop. Before training, `check_masking` checks that the stop token is the last loss token, also after the data collator has padded a batch (Qwen's padding token is the same `<|endoftext|>`).
- **Precision:** float32 weights and optimizer state, bf16 compute (`bf16=True`). Checkpoints are float32, about 6.9 GB each.
- **Three runs**, each from the base model, one per level. Same settings for all three.
- **Same number of problems and steps per run.** Step 2 trims every level's train set to the same size, so with the same batch size and epochs, every run takes the same number of optimizer steps. Hard answers are longer, so SFT-hard sees more tokens; report tokens per run.
- **Validation loss on all three levels** in every run (`eval_easy_loss`, `eval_medium_loss`, `eval_hard_loss`), every 30 steps (60 steps = 1 epoch). Training loss falling while validation loss rises means memorizing. Test is not touched until evaluation.
- **Mean validation loss** (`eval_mean_loss`): after training, the script averages the three levels' validation losses for each epoch, giving each level equal weight. It's a plain average, not pooled over all validation tokens, because hard answers are about 2.7 times as long as easy ones and would dominate a pooled loss. Results are in `val_loss.json`. It is a diagnostic only; no checkpoint is chosen by it.
- **Checkpoint: `final/` (the last epoch)** for every run, as in s1 and Open-R1, which train for a fixed number of epochs and keep the final model.
- **Starting hyperparameters** follow s1, the closest published recipe (about 1,000 distilled math traces, full fine-tune): learning rate 1e-5, cosine schedule, 5% warmup, weight decay 1e-4, 16 examples per step. Epochs: 3, not s1's 5: Kang et al. (2025) find that longer SFT leaves less for RL to learn, and validation loss flattens by epoch 2.
- **Tuning before the real runs:** a small learning-rate sweep (e.g. 5e-6, 1e-5, 2e-5) on SFT-medium, chosen by validation accuracy (sampled answers graded with `src/grading.py`, from the evaluation step) and validation loss. Then the same settings for all three.
- `max_length` is 5,120: prompt (under 1,024 tokens) plus answer (at most 4,096). TRL's default of 1,024 would cut answers.

## Open

- Disk: 6 checkpoints plus `final/`, in float32, is about 48 GB per run.
- `warmup_steps=0.05` as a share of steps needs transformers 5. On 4.x it means almost no warmup; there, switch to `warmup_ratio`.
- Memory: float32 weights, gradients and AdamW state take about 27 GB before activations. That fits an 80 GB A100; on 40 GB, lower `--batch-size` and raise `--grad-accum` to keep 16 per step.
- `vllm` and `trl` both pin `transformers`; check that one environment can hold both, or use two.

## References

- Muennighoff et al. (2025). s1: Simple test-time scaling. arXiv:2501.19393.
- TRL `SFTTrainer` documentation (v1.17), huggingface.co/docs/trl/sft_trainer.
