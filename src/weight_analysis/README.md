# Weight analysis

Part of step 5: how training difficulty changes the weights (RQ1). First analysis: principal vs off-principal updates, after Zhu et al. (2025).

**Status:** code done, tests pass on small made-up matrices. Not yet run on the real checkpoints.

## Files

| File | What it does |
|---|---|
| `src/weight_analysis/principal.py` | the metrics for one weight matrix (definitions in its docstring) |
| `scripts/principal_analysis.py` | runs them over every layer and linear weight of one or more fine-tuned models |
| `tests/test_principal.py` | tests on matrices where the answer is known |

## Running it

CPU only: no GPU needed. On a laptop, about 15-20 minutes per fine-tuned model, plus downloads (3.4 GB for the base, 6.9 GB per float32 checkpoint).

```bash
python scripts/principal_analysis.py --ft sft_medium=yuqing-wu/sodl-sft-medium:final --ft sft_hard=yuqing-wu/sodl-sft-hard:final
```

For RL, pass the SFT start as the base: `--base yuqing-wu/sodl-sft-medium:final --ft rl_bin2=...`.

Outputs in `output/weight_analysis/`: `principal_{name}.csv` (one row per layer, module and rank k) and the settings used.

## Method

For each of the 28 layers and each of q, k, v, o, gate, up, down, with W0 the start model and W1 the fine-tuned one:

- **Changed entries:** |W1 - W0| > 1e-3 · max(|W0|, |W1|), Zhu et al.'s relative test. In bf16 it equals "the stored value changed". By default both models are rounded to bf16 first (`--precision bf16`), as Zhu et al. compare bf16 checkpoints.
- **Principal mask:** the top half (alpha = 0.5) of entries of |rank-k reconstruction of W0|. **Low-magnitude mask:** the bottom half of |W0|.
- **Overlap:** of the changed entries, the share inside each mask. A random update gives 0.5.
- **Magnitude null:** the overlap with the principal mask that a "magnitude only" update would give, with changed entries spread at random within 20 bins of |W0|. In bf16 only small weights can change (an update below about 1/256 of a weight rounds away), and small weights are mostly off-principal. So "off-principal" is only a finding where the real overlap is clearly below this null.
- **Principal angles** between the top-k left (and right) singular subspaces of W0 and W1; max and mean, in degrees.
- **Normalized spectral shift:** ‖σ(W1) − σ(W0)‖ / ‖σ(W0)‖.

SVDs run in float64, since small rotations matter (in float32, identical subspaces already read as ~0.03° apart).

## Open

- **Rank k:** Zhu et al. don't state theirs. The script reports k = 16, 64 and 256.
- **Comparing SFT and RL directly:** the first SFT runs stored weights in bf16, the current ones in float32, and RL in verl keeps float32 master weights. The share of changed entries depends on that, so compare it within a stage, not across.

## References

- Zhu et al. (2025). The Path Not Taken: RLVR Provably Learns Off the Principals. arXiv:2511.08567.
