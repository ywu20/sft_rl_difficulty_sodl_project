"""Do RL runs from the same SFT start move the weights in the same direction?

For every matrix (28 layers x 7 modules) and every pair of RL runs in a family (same SFT start W0):
  cosine   = <dW_a, dW_b> / (|dW_a| |dW_b|), dW = W_rl - W_sft, in float32 (the checkpoints' precision)
  jaccard  = |M_a & M_b| / |M_a | M_b| of the bf16 update masks (as elsewhere, eta = 1e-3)
  jaccard_random = expected Jaccard if the two masks were independent with the same densities
                   (p q / (p + q - p q), as Zhu et al. Sec. 2.2)
Pairs across families (different W0) are included for the update cosine only as a reference.

Output: output/weight_analysis/update_direction.csv
"""
import itertools, os, sys
import pandas as pd, torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from src.weight_analysis.principal import changed_mask, MODULES, tensor_name
from safetensors import safe_open

src = open(os.path.join(REPO, "scripts", "weight_analysis", "paper_style_weights.py")).read().split("K_MASK, K_ANGLE, ALPHA")[0]
ns = {"__file__": os.path.join(REPO, "scripts", "weight_analysis", "paper_style_weights.py")}
exec(src, ns)
SFT = {"medium": ns["SFT_M"], "hard": ns["SFT_H"]}
RL = ns["RL"]
FAM = {"medium": ["rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7"], "hard": ["rl_hard_1-2", "rl_hard_5-7"]}

h = {n: safe_open(p, "pt") for n, p in {**{f"sft_{f}": p for f, p in SFT.items()}, **RL}.items()}
rows = []
for layer in range(28):
    for module in MODULES:
        name = tensor_name(layer, module)
        dw, mask = {}, {}
        for fam, runs in FAM.items():
            w0 = h[f"sft_{fam}"].get_tensor(name).float()
            w0b = w0.to(torch.bfloat16).float()
            for r in runs:
                w1 = h[r].get_tensor(name).float()
                dw[r] = (w1 - w0).flatten()
                mask[r] = changed_mask(w0b, w1.to(torch.bfloat16).float()).flatten()
        for a, b in itertools.combinations([r for runs in FAM.values() for r in runs], 2):
            same = a.split("_")[1] == b.split("_")[1]
            cos = float(torch.dot(dw[a], dw[b]) / (dw[a].norm() * dw[b].norm()))
            row = dict(layer=layer, module=module, a=a, b=b, same_start=same, cosine=cos)
            if same:
                p, q = float(mask[a].float().mean()), float(mask[b].float().mean())
                inter = float((mask[a] & mask[b]).sum()); union = float((mask[a] | mask[b]).sum())
                row.update(jaccard=inter / union, jaccard_random=p * q / (p + q - p * q))
            rows.append(row)
    print(f"layer {layer} done", flush=True)
out = os.path.join(REPO, "output", "weight_analysis", "update_direction.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
