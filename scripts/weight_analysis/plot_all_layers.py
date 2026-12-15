"""Mask figures for every layer and matrix type, saved as PNGs (not shown in a notebook).

Reads output/weight_analysis/all_layers/masks_*.npz (scripts/weight_analysis/all_layer_masks.py) and writes
output/weight_analysis/all_layers/{family}_{module}.png: one row per layer (L0-L27); columns:
  vs base: base's principal mask, base's low-magnitude mask, the SFT model's update mask;
  vs the SFT model: its principal mask, its low-magnitude mask, each RL run's update mask.
Each pixel is an 8 x 8 block of entries; color = share of 1s (dark 0, yellow 1). Panels are stretched
to one size, so the true matrix shape is in the title.

Usage: plot_all_layers.py [FAMILY ...]   (default: medium hard)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AL = os.path.join(REPO, "output", "weight_analysis", "all_layers")
FAMILIES = {"medium": ["sft_medium", "rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7"],
            "hard": ["sft_hard", "rl_hard_1-2", "rl_hard_5-7"]}
NAMES = {"sft_medium": "SFT-medium", "sft_hard": "SFT-hard", "rl_medium_1-2": "RL medium × 1-2",
         "rl_medium_3-4": "RL medium × 3-4", "rl_medium_5-7": "RL medium × 5-7",
         "rl_hard_1-2": "RL hard × 1-2", "rl_hard_5-7": "RL hard × 5-7"}
MODULES = {"q": "2048 x 2048", "k": "1024 x 2048", "v": "1024 x 2048", "o": "2048 x 2048",
           "gate": "6144 x 2048", "up": "6144 x 2048", "down": "2048 x 6144"}
MASK_CMAP = LinearSegmentedColormap.from_list("mask", ["#2a0a4a", "#6a2470", "#c8642f", "#f0b72f", "#f7e04a"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def load(kind, name):
    return np.load(os.path.join(AL, f"masks_{kind}_{name}.npz"))


def plot(family, module):
    sft = FAMILIES[family][0]
    rls = [m for m in FAMILIES[family][1:] if os.path.exists(os.path.join(AL, f"masks_update_{m}.npz"))]
    cols = [(load("principal", "base"), "Base\nprincipal mask"), (load("low", "base"), "Base\nlow-mag. mask"),
            (load("update", sft), f"{NAMES[sft]}\nupdate (vs base)"), None,
            (load("principal", sft), f"{NAMES[sft]}\nprincipal mask"), (load("low", sft), f"{NAMES[sft]}\nlow-mag. mask")]
    cols += [(load("update", m), f"{NAMES[m]}\nupdate (vs {NAMES[sft]})") for m in rls]
    widths = [1 if c is not None else 0.25 for c in cols]
    fig, axes = plt.subplots(28, len(cols), figsize=(1.7 * sum(widths) + 0.6, 1.25 * 28 + 1.0),
                             gridspec_kw=dict(width_ratios=widths, wspace=0.06, hspace=0.08), squeeze=False)
    for layer in range(28):
        for c, col in enumerate(cols):
            a = axes[layer, c]; a.set_xticks([]); a.set_yticks([])
            if col is None:
                a.axis("off"); continue
            data, title = col
            a.imshow(data[f"{layer}_{module}"] / 64, cmap=MASK_CMAP, vmin=0, vmax=1, aspect="auto",
                     interpolation="nearest")
            if layer == 0:
                a.set_title(title, fontsize=10)
            if c == 0:
                a.set_ylabel(f"L{layer}", rotation=0, ha="right", va="center", fontsize=11)
    h = fig.get_figheight()
    fig.suptitle(f"{module}_proj ({MODULES[module]}), all 28 layers: {family} family", fontsize=14, y=1 - 0.25 / h)
    fig.subplots_adjust(left=0.05, right=0.995, top=1 - 0.85 / h, bottom=0.005)
    out = os.path.join(AL, f"{family}_{module}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    print(out, "(skipped, not computed:", [m for m in FAMILIES[family][1:] if m not in rls], ")" if len(rls) < len(FAMILIES[family]) - 1 else "")


for family in sys.argv[1:] or ["medium", "hard"]:
    for module in MODULES:
        plot(family, module)
