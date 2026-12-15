"""Interactive mask viewer for the blog: pick a layer and a matrix type, see every model's masks.

Rows: SFT vs base; RL vs SFT-medium; RL vs SFT-hard. In each row the start's principal and low-magnitude masks
(alpha = 0.3, k = 64), then each fine-tuned model's update mask (eta = 1e-3, alpha-free). Under each update panel:
the share of entries updated and the overlap with the low-magnitude / principal masks, exact, from
output/weight_analysis/paper_style/mask_overlaps.csv.

Inputs (scripts/weight_analysis/all_layer_masks.py, counts of 1s in 8 x 8 blocks):
  update masks:              output/weight_analysis/all_layers/masks_update_*.npz
  principal / low, alpha 0.3: output/weight_analysis/all_layers_a03/masks_{principal,low}_*.npz
Each mask is shown as the share of 1s in 32 x 32 blocks of entries (4 x 4 of the saved blocks), quantized to 16
levels and packed 2 per byte: one binary file per matrix type (masks_<module>.bin, under 3 MB each) next to the
HTML, loaded when that type is picked.

    python scripts/blog/mask_viewer.py output/blog/html
"""
import json, os, sys
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WA = os.path.join(REPO, "output", "weight_analysis")
MODULES = {"q": [2048, 2048], "k": [1024, 2048], "v": [1024, 2048], "o": [2048, 2048],
           "gate": [6144, 2048], "up": [6144, 2048], "down": [2048, 6144]}   # rows x cols of the weight
ROWS = [  # (start, its fine-tuned models)
    ("base", ["sft_medium", "sft_hard"]),
    ("sft_medium", ["rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7"]),
    ("sft_hard", ["rl_hard_1-2", "rl_hard_5-7"]),
]
NAMES = {"base": "Base", "sft_medium": "SFT-medium", "sft_hard": "SFT-hard", "rl_medium_1-2": "RL medium 1-2",
         "rl_medium_3-4": "RL medium 3-4", "rl_medium_5-7": "RL medium 5-7", "rl_hard_1-2": "RL hard 1-2",
         "rl_hard_5-7": "RL hard 5-7"}
F = 4          # saved 8 x 8 blocks -> 32 x 32 entries per pixel
LEVELS = 15    # 4-bit


def masks():
    """Ordered list of (kind, model, npz) in the order the viewer reads them."""
    out = []
    for start, fts in ROWS:
        out.append(("principal", start, np.load(os.path.join(WA, "all_layers_a03", f"masks_principal_{start}.npz"))))
        out.append(("low", start, np.load(os.path.join(WA, "all_layers_a03", f"masks_low_{start}.npz"))))
        out += [("update", m, np.load(os.path.join(WA, "all_layers", f"masks_update_{m}.npz"))) for m in fts]
    return out


def down(a):
    """8 x 8 block counts (0-64) -> share of 1s in F x F groups of blocks, as 0..LEVELS."""
    r, c = a.shape
    s = a.reshape(r // F, F, c // F, F).astype(np.float32).sum((1, 3)) / (64 * F * F)
    return np.rint(s * LEVELS).astype(np.uint8)


def pack(q):
    q = q.ravel()
    if len(q) % 2:
        q = np.append(q, 0)
    return (q[0::2] << 4 | q[1::2]).astype(np.uint8)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    ms = masks()
    layout = {}
    for mod in MODULES:
        chunks, off = [], 0
        for layer in range(28):
            for kind, model, z in ms:
                q = down(z[f"{layer}_{mod}"])
                if mod not in layout:
                    layout[mod] = list(q.shape)
                chunks.append(q)
        flat = np.concatenate([c.ravel() for c in chunks])
        open(os.path.join(out, f"masks_{mod}.bin"), "wb").write(pack(flat).tobytes())
        print(mod, layout[mod], os.path.getsize(os.path.join(out, f"masks_{mod}.bin")) // 1024, "KB")

    ov = pd.read_csv(os.path.join(WA, "paper_style", "mask_overlaps.csv"))
    stats = {}
    for r in ov.itertuples():
        stats.setdefault(r.model, {})[f"{r.layer}_{r.module}"] = [round(r.frac_changed, 4), round(r.overlap_low, 3),
                                                                  round(r.overlap_prin, 3)]
    data = {"modules": MODULES, "grid": layout, "levels": LEVELS, "names": NAMES,
            "rows": [[s, f] for s, f in ROWS], "order": [[k, m] for k, m, _ in ms], "stats": stats}
    tpl = open(os.path.join(REPO, "scripts", "blog", "mask_template.html")).read()
    open(os.path.join(out, "mask_viewer.html"), "w").write(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print("wrote", os.path.join(out, "mask_viewer.html"))
