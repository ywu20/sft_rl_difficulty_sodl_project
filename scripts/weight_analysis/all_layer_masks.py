"""Masks of every matrix (28 layers x 7 modules), downsampled for display, so each can be plotted.

Per start (base, SFT-medium, SFT-hard): principal mask (top half of |rank-64 reconstruction of W0|) and
low-magnitude mask (bottom half of |W0|). Per fine-tuned model: its update mask against its start.
Settings as in paper_style_weights.py (bf16, k = 64, alpha = 0.5, eta = 1e-3).

Each mask is stored as counts of 1s in 8 x 8 blocks (uint8, 0-64), key "{layer}_{module}", in
OUT/masks_{name}.npz. Usage: all_layer_masks.py OUT_DIR [NAME ...] (default: all starts and models).
"""
import os, sys, time
import numpy as np, torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from src.weight_analysis.principal import changed_mask, principal_mask, low_magnitude_mask, MODULES, tensor_name
from safetensors import safe_open

# paths are defined at the top of paper_style_weights.py; read them without running its main loop
src = open(os.path.join(REPO, "scripts", "weight_analysis", "paper_style_weights.py")).read().split("K_MASK, K_ANGLE, ALPHA")[0]
ns = {"__file__": os.path.join(REPO, "scripts", "weight_analysis", "paper_style_weights.py")}
exec(src, ns)
BASE, SFT_M, SFT_H, RL = ns["BASE"], ns["SFT_M"], ns["SFT_H"], ns["RL"]
STARTS = {"base": BASE, "sft_medium": SFT_M, "sft_hard": SFT_H}
GROUPS = [("base", {"sft_medium": SFT_M, "sft_hard": SFT_H}),
          ("sft_medium", {m: RL[m] for m in ["rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7"]}),
          ("sft_hard", {m: RL[m] for m in ["rl_hard_1-2", "rl_hard_5-7"]})]
K_MASK, B = 64, 8
ALPHA = float(os.environ.get("MASK_ALPHA", 0.5))   # report uses 0.3 (MASK_ALPHA=0.3)

OUT = sys.argv[1]
ONLY = set(sys.argv[2:])
os.makedirs(OUT, exist_ok=True)


def get(h, name):
    return h.get_tensor(name).to(torch.bfloat16).float()


def blocks(mask):
    m, n = mask.shape
    return mask.reshape(m // B, B, n // B, B).sum((1, 3)).to(torch.uint8).numpy()


t0 = time.time()
for start, fts in GROUPS:
    fts = {n: p for n, p in fts.items() if not ONLY or n in ONLY}
    do_start = not ONLY or start in ONLY
    if not fts and not do_start:
        continue
    hb = safe_open(STARTS[start], "pt")
    hf = {n: safe_open(p, "pt") for n, p in fts.items()}
    prin_out, low_out, upd_out = {}, {}, {n: {} for n in fts}
    for layer in range(28):
        for module in MODULES:
            name, key = tensor_name(layer, module), f"{layer}_{module}"
            w0 = get(hb, name)
            if do_start:
                U, S, Vh = torch.linalg.svd(w0.double(), full_matrices=False)
                prin_out[key] = blocks(principal_mask(U, S, Vh, K_MASK, ALPHA))
                low_out[key] = blocks(low_magnitude_mask(w0, ALPHA))
            for n, h in hf.items():
                upd_out[n][key] = blocks(changed_mask(w0, get(h, name)))
        print(f"{start}: layer {layer} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if do_start:
        np.savez_compressed(os.path.join(OUT, f"masks_principal_{start}.npz"), **prin_out)
        np.savez_compressed(os.path.join(OUT, f"masks_low_{start}.npz"), **low_out)
    for n, d in upd_out.items():
        np.savez_compressed(os.path.join(OUT, f"masks_update_{n}.npz"), **d)
print("done")
