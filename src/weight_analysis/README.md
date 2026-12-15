# Weight analysis

Compare each fine-tuned model's weights with its starting model, after Zhu et al. (2025): which entries change, how they overlap the principal and low-magnitude entries, and how much the top singular subspaces rotate. SFT models are compared with the base model, RL models with their SFT start. Runs on CPU.

## Settings

| Setting | Value |
|---|---|
| Matrices | q, k, v, o, gate, up, down in each of the 28 layers (196 in all) |
| Checkpoints | SFT `checkpoint-120`; RL `checkpoint-300` (step 150) |
| Precision | both models rounded to bf16 before comparing, as in Zhu et al. |
| Changed entry (update mask) | \|W1 − W0\| > η · max(\|W0\|, \|W1\|), η = 1e-3 |
| Principal mask | top α of entries of the rank-k reconstruction of W0; k = 64, α = 0.3 |
| Low-magnitude mask | bottom α of \|W0\|; α = 0.3 |
| Principal angles | between the top-k singular subspaces of W0 and W1; k = 16, 64, 256 |
| Spectrum drift | ‖σ(W1) − σ(W0)‖ / ‖σ(W0)‖ |
| SVD precision | float64 |

## Method

For every matrix, with W0 the starting model and W1 the fine-tuned one (both rounded to bf16):

1. **Update mask:** the entries that changed, \|W1 − W0\| > 1e-3 · max(\|W0\|, \|W1\|).
2. **Principal mask:** the top 30% of entries of \|rank-64 reconstruction of W0\| (from W0's SVD). **Low-magnitude mask:** the 30% smallest \|W0\|.
3. **Overlap:** the share of changed entries inside each mask, compared with the mask's density (what a random update would give).
4. **Principal angles:** between the top-k left (and right) singular vectors of W0 and W1, for k = 16, 64 and 256.
5. **Spectrum drift:** ‖σ(W1) − σ(W0)‖ / ‖σ(W0)‖ over the singular values.
6. **Update ratios over training:** the update mask at every saved RL checkpoint, summarized per row of q_proj and per column of o_proj.

SVDs run in float64, since small rotations matter.

## Run

After `pip install -r requirements.txt` (no GPU needed). Each float32 checkpoint is a 6.9 GB download.

Principal angles and spectrum drift, SFT against the base model:

```bash
python src/weight_analysis/principal_analysis.py --ft sft_medium=yuqing-wu/sodl-sft-medium:checkpoint-120 --ft sft_hard=yuqing-wu/sodl-sft-hard:checkpoint-120
```

RL against its SFT start (likewise for the other runs):

```bash
python src/weight_analysis/principal_analysis.py --base yuqing-wu/sodl-sft-medium:checkpoint-120 --ft rl_medium_1-2=yuqing-wu/sodl-rl-sft-medium-1-2:checkpoint-300
```

Update masks and their overlaps with the principal and low-magnitude masks (reads the checkpoints from the Hugging Face cache; the paths are at the top of the script):

```bash
python src/weight_analysis/paper_style_weights.py output/weight_analysis/paper_style
```

Update ratios over RL training:

```bash
python src/weight_analysis/update_ratio.py
```

Results go to `output/weight_analysis/`; the figures are made in `notebooks/analysis/final_weights_analysis.ipynb`.

## Files

| File | What it does |
|---|---|
| `src/weight_analysis/principal.py` | the masks, overlaps, principal angles and spectrum drift for one matrix |
| `src/weight_analysis/principal_analysis.py` | principal angles and spectrum drift for every matrix |
| `src/weight_analysis/paper_style_weights.py` | update masks and overlaps for every matrix |
| `src/weight_analysis/update_ratio.py` | update ratios at every saved RL checkpoint |
| `src/weight_analysis/all_layer_masks.py`, `plot_all_layers.py` | masks of every matrix, for the mask viewer |
| `src/weight_analysis/update_direction.py` | how similar the RL runs' updates are |
| `notebooks/analysis/final_weights_analysis.ipynb` | all weight figures (no GPU) |
