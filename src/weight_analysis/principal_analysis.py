"""Principal vs off-principal analysis of fine-tuned checkpoints against their start.

For every layer and every linear weight (q, k, v, o, gate, up, down), compares the
start model W0 with each fine-tuned model W1: which entries changed, how many of them
fall in W0's principal entries (and how many a magnitude-only update would put there),
how far the top-k singular subspaces rotated, and how much the singular values moved.
Definitions are in src/weight_analysis/principal.py. Runs on CPU; no GPU needed.

    python src/weight_analysis/principal_analysis.py \\
        --ft sft_medium=yuqing-wu/sodl-sft-medium:final \\
        --ft sft_hard=yuqing-wu/sodl-sft-hard:final

    # RL against its SFT start: --base yuqing-wu/sodl-sft-medium:final --ft rl_bin2=path/to/rl/final

A model is NAME=SOURCE, SOURCE a Hugging Face repo or a local folder, with an optional
:SUBFOLDER. Only the safetensors files and configs are downloaded.

Outputs in --out-dir (default output/weight_analysis):
    principal_{name}.csv   one row per layer x module x rank k
and a table per model printed at the end: each metric averaged over layers, per module.

--precision bf16 (default) rounds both models to bf16 before comparing, as Zhu et al.
compare bf16 checkpoints; an entry then counts as changed only if its stored bf16 value
changed. --precision fp32 compares the float32 values, which also counts changes too
small to show in bf16 (only meaningful for checkpoints saved in float32).
"""

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.weight_analysis.principal import MODULES, analyze_matrix, svd, tensor_name  # noqa: E402

N_LAYERS = 28  # Qwen3-1.7B


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B-Base", help="start model: SOURCE[:SUBFOLDER]")
    ap.add_argument("--ft", action="append", required=True, help="fine-tuned model: NAME=SOURCE[:SUBFOLDER]")
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 64, 256],
                    help="ranks k for the principal mask and subspace angles (Zhu et al. don't state theirs)")
    ap.add_argument("--alpha", type=float, default=0.5, help="share of entries in the principal / low-magnitude masks")
    ap.add_argument("--eta", type=float, default=1e-3, help="relative tolerance for 'changed'")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(N_LAYERS)))
    ap.add_argument("--modules", nargs="+", default=list(MODULES), choices=list(MODULES))
    ap.add_argument("--out-dir", default="output/weight_analysis")
    return ap.parse_args(argv)


def parse_source(spec):
    """'repo/name:final' -> ('repo/name', 'final'); a local folder may carry ':sub' too."""
    if ":" in spec and not os.path.exists(spec):
        source, sub = spec.rsplit(":", 1)
        return source, sub
    return spec, None


def local_folder(spec):
    """(local folder with the model's safetensors, Hugging Face commit or None).

    For a Hugging Face repo, asks the Hub for the current commit of the repo and
    downloads exactly that commit, so a stale cache can't stand in for a newer upload.
    """
    source, sub = parse_source(spec)
    if os.path.isdir(source):
        return (os.path.join(source, sub) if sub else source), None
    from huggingface_hub import HfApi, snapshot_download

    commit = HfApi().model_info(source).sha
    prefix = f"{sub}/" if sub else ""
    root = snapshot_download(source, revision=commit, allow_patterns=[f"{prefix}*.safetensors", f"{prefix}*.json"])
    return (os.path.join(root, sub) if sub else root), commit


class Weights:
    """Read single tensors from a model folder (one safetensors file or a sharded set)."""

    def __init__(self, folder):
        from safetensors import safe_open

        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = [f for f in os.listdir(folder) if f.endswith(".safetensors")]
        self.handles = [safe_open(os.path.join(folder, f), framework="pt") for f in files]
        self.where = {name: h for h in self.handles for name in h.keys()}

    def get(self, name, precision):
        w = self.where[name].get_tensor(name)
        if precision == "bf16":
            w = w.to(torch.bfloat16)
        return w.float()

    def fingerprint(self, names):
        """Short hash of a few tensors' values: two different trained models never match."""
        import hashlib

        h = hashlib.sha1()
        for name in names:
            h.update(self.where[name].get_tensor(name).float().numpy().tobytes())
        return h.hexdigest()[:12]


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    models = {}  # name -> (Weights, source, commit)
    for name, source in [("base", args.base)] + [spec.split("=", 1) for spec in args.ft]:
        folder, commit = local_folder(source)
        models[name] = (Weights(folder), source, commit)
        print(f"{name}: {source} at commit {commit or '(local folder)'}")

    # Stop if two models are the same weights (e.g. a repo name that still points at another model).
    probe = [tensor_name(args.layers[0], args.modules[0]), tensor_name(args.layers[-1], args.modules[-1])]
    prints = {name: w.fingerprint(probe) for name, (w, _, _) in models.items()}
    seen = {}
    for name, fp in prints.items():
        if fp in seen:
            sys.exit(f"{name} and {seen[fp]} have identical weights ({fp}): the same model under two names. "
                     "Check what each repo holds before comparing.")
        seen[fp] = name

    base = models["base"][0]
    fts = [(name, w) for name, (w, _, _) in models.items() if name != "base"]

    rows = {name: [] for name, _ in fts}
    t0 = time.time()
    for layer in args.layers:
        for module in args.modules:
            tname = tensor_name(layer, module)
            w0 = base.get(tname, args.precision)
            base_svd = svd(w0)  # once per matrix, shared by every fine-tuned model
            for name, ft in fts:
                for row in analyze_matrix(w0, ft.get(tname, args.precision), args.ranks,
                                          args.alpha, args.eta, base_svd):
                    rows[name].append({"layer": layer, "module": module, **row})
        print(f"layer {layer} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    settings = {k: v for k, v in vars(args).items() if k != "out_dir"}
    settings["models"] = {name: {"source": source, "commit": commit, "fingerprint": prints[name]}
                          for name, (_, source, commit) in models.items()}
    for name, _ in fts:
        df = pd.DataFrame(rows[name])
        path = os.path.join(args.out_dir, f"principal_{name}.csv")
        df.to_csv(path, index=False)
        with open(os.path.join(args.out_dir, f"principal_{name}.settings.json"), "w") as f:
            json.dump(settings, f, indent=2)
        cols = ["frac_changed", "overlap_principal", "null_overlap_principal", "overlap_low_magnitude",
                "max_angle_left", "nss"]
        print(f"\n{name}: mean over layers, per module and k (baseline overlap = alpha = {args.alpha})")
        print(df.groupby(["k", "module"])[cols].mean().round(4).to_string())
        print(f"saved {path}")


if __name__ == "__main__":
    main()
