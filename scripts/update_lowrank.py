"""Do the top singular directions of RL updates (dW = W_rl - W_sft) agree across runs?

For each linear matrix and each run, top-k left/right singular vectors of dW (randomized SVD, float32).
Overlap between runs a, b = ||U_a^T U_b||_F^2 / k  (1 = same subspace, k/d = random).
Also: share of ||dW||_F^2 in the top k (how low-rank the update is).
Same pairs as update_cosine.py.
"""
import os, sys
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

torch.manual_seed(0)
MODULES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
           "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
KS = [4, 16, 32]
KMAX = max(KS)


def opener(repo, sub):
    root = snapshot_download(repo, allow_patterns=[f"{sub}/*.safetensors", f"{sub}/*.json"])
    d = os.path.join(root, sub)
    return safe_open(os.path.join(d, [f for f in os.listdir(d) if f.endswith(".safetensors")][0]), "pt")


M = {}
for b in ["medium", "hard"]:
    M[f"sft_{b}"] = opener(f"yuqing-wu/sodl-sft-{b}", "checkpoint-120")
    for bin_ in ["1-2", "5-7"]:
        for step, ck in [(150, "checkpoint-300"), (80, "checkpoint-160")]:
            M[f"{b}_{bin_}_s{step}"] = opener(f"yuqing-wu/sodl-rl-sft-{b}-{bin_}", ck)
RUNS = [n for n in M if not n.startswith("sft_")]

PAIRS = [
    ("medium_1-2_s150", "medium_5-7_s150", "1-2 vs 5-7"),
    ("hard_1-2_s150", "hard_5-7_s150", "1-2 vs 5-7"),
    ("medium_1-2_s80", "medium_1-2_s150", "s80 vs s150"),
    ("medium_5-7_s80", "medium_5-7_s150", "s80 vs s150"),
    ("hard_1-2_s80", "hard_1-2_s150", "s80 vs s150"),
    ("hard_5-7_s80", "hard_5-7_s150", "s80 vs s150"),
    ("medium_1-2_s150", "hard_1-2_s150", "medium vs hard"),
    ("medium_5-7_s150", "hard_5-7_s150", "medium vs hard"),
]

prefix = "model.layers"
rows, energy = [], []
for layer in range(28):
    for mod, sub in MODULES.items():
        t = f"{prefix}.{layer}.{sub}.weight"
        base = {b: M[f"sft_{b}"].get_tensor(t).float() for b in ["medium", "hard"]}
        U, V = {}, {}
        for n in RUNS:
            dW = M[n].get_tensor(t).float() - base[n.split("_")[0]]
            u, s, v = torch.svd_lowrank(dW, q=KMAX + 16, niter=6)
            U[n], V[n] = u[:, :KMAX], v[:, :KMAX]
            tot = dW.pow(2).sum().item()
            for k in KS:
                energy.append(dict(layer=layer, module=mod, run=n, k=k, energy_share=(s[:k] ** 2).sum().item() / tot))
        d_out, d_in = base["medium"].shape
        for a, c, kind in PAIRS:
            for k in KS:
                rows.append(dict(layer=layer, module=mod, a=a, b=c, kind=kind, k=k,
                                 overlap_left=(U[a][:, :k].T @ U[c][:, :k]).pow(2).sum().item() / k,
                                 overlap_right=(V[a][:, :k].T @ V[c][:, :k]).pow(2).sum().item() / k,
                                 random_left=k / d_out, random_right=k / d_in))
    print("layer", layer, "done", flush=True)

out = sys.argv[1]
df, en = pd.DataFrame(rows), pd.DataFrame(energy)
df.to_csv(out, index=False)
en.to_csv(out.replace(".csv", "_energy.csv"), index=False)
pd.set_option("display.width", 220)
print(df.groupby(["k", "kind", "a", "b"])[["overlap_left", "overlap_right", "random_left", "random_right"]].mean().round(4))
print(en.groupby(["k", "run"]).energy_share.mean().unstack("k").round(4))
print(df[df.k == 16].pivot_table(index="module", columns="kind", values="overlap_left").round(4))
