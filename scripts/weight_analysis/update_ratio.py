"""Row-wise (q_proj) and column-wise (o_proj) update ratios over RL training, after Zhu et al. (2025) Fig 3.

For every RL run (against its SFT start) and every SFT run (against the base model), every saved
checkpoint and every layer: which entries of q_proj and o_proj changed (bf16, relative tolerance 1e-3, as in src/weight_analysis/principal.py),
then the share changed in each row of q_proj and in each column of o_proj. Rows of q and columns
of o are grouped by attention head (Qwen3-1.7B: 16 heads x 128).

    python scripts/weight_analysis/update_ratio.py --out-dir output/weight_analysis/over_training
Writes update_ratio_{run}.npz: steps (n_steps), q_row and o_col (n_steps x 28 x 2048), and
q_row_null and o_col_null: the same ratios predicted from weight size alone. Each entry gets the
change rate of its |W0| bin (50 quantile bins, per matrix and step), then rows / columns are averaged.
In bf16 small weights change more easily, so rows or columns of small weights change more
whatever the update's direction; real minus null is what size does not explain.
Reads the checkpoints from the Hugging Face cache (download them first). CPU, a few minutes.
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.weight_analysis.principal import changed_mask, tensor_name  # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")
# run: (start repo, start checkpoint, run repo, checkpoints, step per checkpoint)
RL_CKPTS = [40, 80, 120, 160, 200, 240, 280, 300]  # optimizer updates; RL step = checkpoint / 2
RUNS = {"rl_medium_1-2": ("sft-medium", "checkpoint-120", "rl-sft-medium-1-2", RL_CKPTS, 0.5),
        "rl_medium_3-4": ("sft-medium", "checkpoint-120", "rl-sft-medium-3-4", RL_CKPTS, 0.5),
        "rl_medium_5-7": ("sft-medium", "checkpoint-120", "rl-sft-medium-5-7", RL_CKPTS, 0.5),
        "rl_hard_1-2": ("sft-hard", "checkpoint-120", "rl-sft-hard-1-2", RL_CKPTS, 0.5),
        "rl_hard_5-7": ("sft-hard", "checkpoint-120", "rl-sft-hard-5-7", RL_CKPTS, 0.5),
        # SFT against the base model; SFT checkpoint-N is step N
        "sft_medium": ("base", "", "sft-medium", [60, 120], 1),
        "sft_hard": ("base", "", "sft-hard", [60, 120], 1)}
N_LAYERS = 28


def model_file(repo, sub):
    folder = "models--Qwen--Qwen3-1.7B-Base" if repo == "base" else f"models--yuqing-wu--sodl-{repo}"
    paths = glob.glob(os.path.join(HUB, folder, "snapshots", "*", sub, "model.safetensors"))
    assert len(paths) == 1, (repo, sub, paths)
    return paths[0]


def get(h, name):
    return h.get_tensor(name).to(torch.bfloat16).float()


def size_null(w0, chg, axis, n_bins=50):
    """Row (axis=1) or column (axis=0) change ratios if each entry changed at its |W0| bin's rate."""
    mag = w0.abs().flatten()
    edges = torch.quantile(mag[:: max(1, mag.numel() // 200_000)], torch.linspace(0, 1, n_bins + 1))
    b = torch.bucketize(mag, edges[1:-1])
    rate = torch.zeros(n_bins).index_add_(0, b, chg.flatten().float()) / torch.bincount(b, minlength=n_bins).clamp(min=1).float()
    return rate[b].view_as(w0).mean(axis).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="output/weight_analysis/over_training")
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for run in args.runs:
        start, start_sub, repo, checkpoints, per_ckpt = RUNS[run]
        h0 = safe_open(model_file(start, start_sub), "pt")
        q_row = np.zeros((len(checkpoints), N_LAYERS, 2048), np.float32)
        o_col, q_row_null, o_col_null = np.zeros_like(q_row), np.zeros_like(q_row), np.zeros_like(q_row)
        for i, c in enumerate(checkpoints):
            h1 = safe_open(model_file(repo, f"checkpoint-{c}"), "pt")
            for layer in range(N_LAYERS):
                q, o = tensor_name(layer, "q"), tensor_name(layer, "o")
                q0, o0 = get(h0, q), get(h0, o)
                cq, co = changed_mask(q0, get(h1, q)), changed_mask(o0, get(h1, o))
                q_row[i, layer] = cq.float().mean(1).numpy()  # per row (output dim)
                o_col[i, layer] = co.float().mean(0).numpy()  # per column (input dim)
                q_row_null[i, layer] = size_null(q0, cq, 1)
                o_col_null[i, layer] = size_null(o0, co, 0)
            print(f"{run} checkpoint-{c} done", flush=True)
        out = os.path.join(args.out_dir, f"update_ratio_{run}.npz")
        np.savez_compressed(out, steps=(np.array(checkpoints) * per_ckpt).astype(int), q_row=q_row, o_col=o_col,
                            q_row_null=q_row_null, o_col_null=o_col_null)
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
