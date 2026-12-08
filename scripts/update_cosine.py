"""Cosine similarity between RL weight updates (dW = W_rl - W_sft), per linear matrix, float32.

Pairs:
  1-2 vs 5-7 (same SFT start, step 150)       -> do the two difficulty bins push the same way?
  step 80 vs step 150 of one run                -> within-run reference
  medium vs hard, same bin (different starts)   -> reference across starts
Reads safetensors from the local HF cache (already downloaded by principal_analysis.py).
"""
import os, sys, itertools
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

MODULES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
           "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def path(repo, sub):
    root = snapshot_download(repo, allow_patterns=[f"{sub}/*.safetensors", f"{sub}/*.json"])
    d = os.path.join(root, sub)
    files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors")]
    assert len(files) == 1, files
    return safe_open(files[0], "pt")


M = {}
for b in ["medium", "hard"]:
    M[f"sft_{b}"] = path(f"yuqing-wu/sodl-sft-{b}", "checkpoint-120")
    for bin_ in ["1-2", "5-7"]:
        for step, ck in [(150, "checkpoint-300"), (80, "checkpoint-160")]:
            M[f"{b}_{bin_}_s{step}"] = path(f"yuqing-wu/sodl-rl-sft-{b}-{bin_}", ck)


def delta(name, t):
    b = name.split("_")[0]
    return M[name].get_tensor(t).float() - M[f"sft_{b}"].get_tensor(t).float()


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

keys = list(M[f"sft_medium"].keys())
prefix = "model.layers" if any(k.startswith("model.layers") for k in keys) else "layers"
rows = []
for layer in range(28):
    for mod, sub in MODULES.items():
        t = f"{prefix}.{layer}.{sub}.weight"
        cache = {}
        for a, c, kind in PAIRS:
            for n in (a, c):
                if n not in cache:
                    cache[n] = delta(n, t).flatten()
            x, y = cache[a], cache[c]
            rows.append(dict(layer=layer, module=mod, a=a, b=c, kind=kind,
                             cos=torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
                             norm_ratio=(x.norm() / y.norm()).item()))
    print("layer", layer, "done", flush=True)

df = pd.DataFrame(rows)
out = sys.argv[1]
df.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(df.groupby(["kind", "a", "b"])[["cos", "norm_ratio"]].agg(["mean", "min", "max"]).round(3))
print(df[df.kind == "1-2 vs 5-7"].pivot_table(index="module", columns="a", values="cos").round(3))
