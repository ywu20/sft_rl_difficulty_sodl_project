# SFT

Fine-tune Qwen3-1.7B-Base separately on each level's teacher solutions, giving SFT-easy, SFT-medium and SFT-hard. All three runs use the same settings.

## Settings

| Setting | Value |
|---|---|
| Model | Qwen/Qwen3-1.7B-Base, full fine-tuning |
| Data | 954 problems per run, one Qwen3-8B solution each |
| Trainer | TRL `SFTTrainer`, prompt-completion format, loss on the answer only |
| End of answer | `<\|endoftext\|>` appended to every answer, so the model learns to stop |
| Learning rate | 1e-5, cosine schedule, 5% warmup |
| Weight decay | 1e-4 |
| Batch size | 16 (2 per GPU × 8 gradient accumulation, 1 GPU) |
| Epochs | 3 (60 steps per epoch, 180 steps) |
| Max length | 5,120 tokens (prompt + answer) |
| Precision | float32 weights, bf16 compute |
| Validation | loss on the easy, medium and hard validation sets every 30 steps |
| Checkpoint used | `checkpoint-120` (end of epoch 2) |
| Seed | 0 |

## Method

1. **Data** (`load_sft_splits`): each level's teacher solutions as TRL prompt-completion pairs: the prompt is `build_prompt(problem)`, the completion is the teacher's answer.
2. **Stop token:** TRL appends `<|endoftext|>` to every completion, so the model learns to end its answers. (`<|im_end|>` was tried first; its embedding is barely trained in the base model, and those models never learned to stop.)
3. **Masking check:** before training, the script checks on a padded batch that the loss covers only the answer and ends with the stop token.
4. **Train** with TRL `SFTTrainer`, loss on the completion only, from the base model, one run per level with the same settings.
5. **Validate** every 30 steps on all three levels' validation sets, so each run's loss on easy, medium and hard problems can be compared.
6. **Save** a float32 checkpoint every 30 steps (model only, about 6.9 GB each).

## Run

On an A100 80 GB, after `pip install -r requirements-gpu.txt`. It reads the teacher solutions from `output/sft_data/`:

```bash
python scripts/sft.py --bin medium --batch-size 2 --grad-accum 8
```

Use `--bin easy` and `--bin hard` for the other two. The other settings above are the script's defaults. It writes a checkpoint every 30 steps to `output/sft_v2/{level}/`.

## Files

| File | What it does |
|---|---|
| `src/sft/sft.py` | loads the teacher solutions as SFT datasets |
| `scripts/sft.py` | one SFT run |
| `scripts/sft.sbatch` | the Slurm job we used (`sbatch scripts/sft.sbatch medium`) |
| `notebooks/sft/loss_curves.ipynb` | validation loss curves (no GPU) |
