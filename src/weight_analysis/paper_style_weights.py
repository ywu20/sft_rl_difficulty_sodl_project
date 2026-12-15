"""Numbers for Zhu et al.-style Figs 1(c), 4 and 5 that the existing CSVs lack.

Per model, every layer x module (k = 64, alpha = 0.3, bf16 as in principal_analysis.py):
  overlap with M_low, M_prin, M_prin AND NOT M_low, the density of that intersection
  (= its random baseline) and its magnitude null.
For one exemplar matrix: sorted principal angles at K = 256 (U and V), singular values,
and the update / principal / low-magnitude masks.
"""
import glob, os, sys, time
import numpy as np, pandas as pd, torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from src.weight_analysis.principal import (changed_mask, principal_mask, low_magnitude_mask, overlap,
                                           magnitude_null_overlap, principal_angles, MODULES, tensor_name)
from safetensors import safe_open

HUB = os.path.expanduser("~/.cache/huggingface/hub")
def path(repo, snap, sub=""):
    return os.path.join(HUB, f"models--{repo.replace('/', '--')}", "snapshots", snap, sub, "model.safetensors")

BASE = path("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1")
SFT_M = path("yuqing-wu/sodl-sft-medium", "a6af1286e72fef0e1b36c24e73b50403a5f001bf", "checkpoint-120")
SFT_H = path("yuqing-wu/sodl-sft-hard", "a7da0d035134dfacc62bcb197855bbc893925013", "checkpoint-120")
RL = {
    "rl_medium_1-2": path("yuqing-wu/sodl-rl-sft-medium-1-2", "edffb583b029b6789497c92519fbf36555160a3f", "checkpoint-300"),
    "rl_medium_5-7": path("yuqing-wu/sodl-rl-sft-medium-5-7", "d06a56d286aa0059eebe71be991948faeddab570", "checkpoint-300"),
    "rl_medium_3-4": glob.glob(os.path.join(HUB, "models--yuqing-wu--sodl-rl-sft-medium-3-4", "snapshots", "*",
                                            "checkpoint-300", "model.safetensors"))[0],
    "rl_hard_1-2": path("yuqing-wu/sodl-rl-sft-hard-1-2", "85df3cfcfe12cd61822fdac3b5242d66ad639b6d", "checkpoint-300"),
    "rl_hard_5-7": path("yuqing-wu/sodl-rl-sft-hard-5-7", "7dc2c2f3a48f7917595cd184e2a866ba3eb2ce64", "checkpoint-300"),
}
# start -> fine-tuned models compared against it
GROUPS = [
    (BASE, {"sft_medium": SFT_M, "sft_hard": SFT_H}),
    (SFT_M, {"rl_medium_1-2": RL["rl_medium_1-2"], "rl_medium_3-4": RL["rl_medium_3-4"], "rl_medium_5-7": RL["rl_medium_5-7"]}),
    (SFT_H, {"rl_hard_1-2": RL["rl_hard_1-2"], "rl_hard_5-7": RL["rl_hard_5-7"]}),
]
K_MASK, K_ANGLE, ALPHA = 64, 256, 0.3   # 30% masks, as in Zhu et al. Fig 5 ("Random-30%")
EXAMPLE = (3, "q")  # exemplar matrix, as in Zhu et al. Fig 5 (layer 3 q_proj)
# usage: paper_style_weights.py OUT_DIR [MODEL ...]; with models, only those are computed and their
# rows replace theirs in an existing mask_overlaps.csv
OUT = sys.argv[1]
ONLY = set(sys.argv[2:])
os.makedirs(OUT, exist_ok=True)
if ONLY:
    GROUPS = [(b, {n: p for n, p in f.items() if n in ONLY}) for b, f in GROUPS]
    GROUPS = [(b, f) for b, f in GROUPS if f]

def get(h, name):
    return h.get_tensor(name).to(torch.bfloat16).float()

rows, t0 = [], time.time()
for base_path, fts in GROUPS:
    hb = safe_open(base_path, "pt")
    hf = {n: safe_open(p, "pt") for n, p in fts.items()}
    for layer in range(28):
        for module in MODULES:
            name = tensor_name(layer, module)
            w0 = get(hb, name)
            U0, S0, Vh0 = torch.linalg.svd(w0.double(), full_matrices=False)
            prin = principal_mask(U0, S0, Vh0, K_MASK, ALPHA)
            low = low_magnitude_mask(w0, ALPHA)
            pnl = prin & ~low
            for n, h in hf.items():
                w1 = get(h, name)
                chg = changed_mask(w0, w1)
                rows.append(dict(model=n, layer=layer, module=module,
                                 frac_changed=float(chg.float().mean()),
                                 overlap_low=overlap(low, chg), overlap_prin=overlap(prin, chg),
                                 null_prin=magnitude_null_overlap(prin, chg, w0),
                                 overlap_prin_notlow=overlap(pnl, chg),
                                 density_prin_notlow=float(pnl.float().mean()),
                                 null_prin_notlow=magnitude_null_overlap(pnl, chg, w0)))
                if (layer, module) == EXAMPLE:
                    U1, S1, Vh1 = torch.linalg.svd(w1.double(), full_matrices=False)
                    np.savez_compressed(os.path.join(OUT, f"example_{n}.npz"),
                        angle_u=np.sort(principal_angles(U0, U1, K_ANGLE).numpy()),
                        angle_v=np.sort(principal_angles(Vh0.T, Vh1.T, K_ANGLE).numpy()),
                        s0=S0.numpy(), s1=S1.numpy(),
                        update=chg.numpy(), principal=prin.numpy(), low=low.numpy())
        print(f"{os.path.basename(os.path.dirname(base_path))} layer {layer} ({(time.time()-t0)/60:.1f} min)", flush=True)
new = pd.DataFrame(rows)
csv = os.path.join(OUT, "mask_overlaps.csv")
if ONLY and os.path.exists(csv):
    old = pd.read_csv(csv)
    new = pd.concat([old[~old.model.isin(ONLY)], new], ignore_index=True)
new.to_csv(csv, index=False)
print("done")
