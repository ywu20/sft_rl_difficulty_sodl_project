"""Interactive layer-wise overlap chart for the blog (same data and colors as final_weights_analysis.ipynb, section 1).

    python scripts/blog/overlap_viewer.py output/blog/html/overlap_layerwise.html

Input: output/weight_analysis/paper_style/mask_overlaps.csv (one row per model x layer x matrix).
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CSV = os.path.join(ROOT, "output", "weight_analysis", "paper_style", "mask_overlaps.csv")
MODS = ["q", "k", "v", "o", "gate", "up", "down"]
MODELS = [("sft_medium", "SFT-medium", "base"), ("rl_medium_1-2", "RL medium 1-2", "SFT-medium"),
          ("rl_medium_3-4", "RL medium 3-4", "SFT-medium"), ("rl_medium_5-7", "RL medium 5-7", "SFT-medium"),
          ("sft_hard", "SFT-hard", "base"), ("rl_hard_1-2", "RL hard 1-2", "SFT-hard"),
          ("rl_hard_5-7", "RL hard 5-7", "SFT-hard")]
COLS = ["overlap_low", "overlap_prin", "overlap_prin_notlow", "density_prin_notlow"]


def main():
    out = sys.argv[1]
    df = pd.read_csv(CSV)
    df["m"] = df.module.map(MODS.index)
    df = df.sort_values(["layer", "m"])
    data = {"mods": MODS, "models": [], "layers": int(df.layer.max()) + 1}
    for key, name, start in MODELS:
        d = df[df.model == key]
        assert len(d) == 7 * data["layers"], key
        data["models"].append({"key": key, "name": name, "start": start,
                               **{c: [round(float(v), 4) for v in d[c]] for c in COLS}})
    tpl = open(os.path.join(os.path.dirname(__file__), "overlap_template.html")).read()
    open(out, "w").write(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print("wrote", out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
