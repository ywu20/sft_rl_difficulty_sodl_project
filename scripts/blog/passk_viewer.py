"""Interactive pass@k explorer for the blog: one self-contained HTML file (data embedded).

Reads the same answers as notebooks/analysis/final_eval_pass_k.ipynb:
  T 1.0: yuqing-wu/sodl-eval-pass64-t1 (SFT-easy from TW3196/sodl-test-pass64-t1, same settings)
  T 0.6: TW3196/sodl-eval-rollouts (first 64 answers; not RL medium 3-4 or SFT-easy)
For every model, temperature and base-model group (and all 800 problems), the mean unbiased pass@k for k = 1..64
(Chen et al., 2021) and a 95% bootstrap interval of pass@1 and pass@64 over problems (2,000 resamples).

    python scripts/blog/passk_viewer.py output/blog/html/passk_explorer.html
"""
import glob, json, os, sys
from math import comb
import numpy as np, pandas as pd
from huggingface_hub import snapshot_download

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = {"base": "Base", "sft_easy": "SFT-easy", "sft_medium": "SFT-medium", "sft_hard": "SFT-hard",
          "rl_medium_1-2": "RL medium 1-2", "rl_medium_3-4": "RL medium 3-4", "rl_medium_5-7": "RL medium 5-7",
          "rl_hard_1-2": "RL hard 1-2", "rl_hard_5-7": "RL hard 5-7"}
NAME06 = {"base": "base", "sft_medium": "sft_medium", "sft_hard": "sft_hard", "rl_medium_1-2": "rl_sftmed_1-2",
          "rl_medium_5-7": "rl_sftmed_5-7", "rl_hard_1-2": "rl_sfthard_1-2", "rl_hard_5-7": "rl_sfthard_5-7"}
GROUPS = ["easy", "medium", "hard", "never"]
GROUP_SCORE = {"easy": "7-10", "medium": "3-6", "hard": "1-2", "never": "0"}
COLOR = {"base": "#8a8985", "sft_easy": "#74c9a0", "sft_medium": "#1b9e6b", "sft_hard": "#0b5e3f",
         "1-2": "#2a78d6", "3-4": "#b4489a", "5-7": "#eb6834"}   # same colors as the notebooks
N = 64
KS = list(range(1, N + 1))
# Regrouping: the same 800 test problems, binned by an SFT model's own score (10 fresh tries at T 1.0,
# yuqing-wu/sodl-rescore-test-sft, separate from the 64 evaluation answers), with the same cut-offs as the base groups (as in final_eval_pass_k.ipynb, Part 3).
REBINS = [("0", 0, 0), ("1-2", 1, 2), ("3-6", 3, 6), ("7-10", 7, 10)]   # same cut-offs as the base groups
SCORERS = {"m": "sft_medium", "h": "sft_hard"}


def color(m):
    return COLOR[m] if m in COLOR else COLOR[m.rsplit("_", 1)[1]]


def pass_curve(c):
    """Mean over problems of unbiased pass@k, k = 1..64; c = right answers out of 64 per problem."""
    c = np.asarray(c)
    return [float(np.mean([1.0 if N - x < k else 1 - comb(N - x, k) / comb(N, k) for x in c])) for k in KS]


def boot(c, k, rng, reps=2000):
    c = np.asarray(c)
    v = np.array([1.0 if N - x < k else 1 - comb(N - x, k) / comb(N, k) for x in c])
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load():
    t06 = snapshot_download("TW3196/sodl-eval-rollouts", repo_type="dataset")
    t10 = snapshot_download("yuqing-wu/sodl-eval-pass64-t1", repo_type="dataset")
    se = snapshot_download("TW3196/sodl-test-pass64-t1", repo_type="dataset", allow_patterns=["sft_easy/*"])
    cols = ["id", "sample", "correct", "truncated"]
    rows = []
    for m in MODELS:
        for g in GROUPS:
            b = pd.read_parquet(os.path.join(se if m == "sft_easy" else t10, m, f"{g}.parquet"), columns=cols)
            rows.append(b.assign(model=m, group=g, T="1.0"))
            if m in NAME06:
                f = glob.glob(os.path.join(t06, f"{NAME06[m]}_n*", g, "responses.parquet"))
                assert len(f) == 1, (m, g, f)
                a = pd.read_parquet(f[0], columns=cols)
                rows.append(a[a["sample"] < N].assign(model=m, group=g, T="0.6"))
    ans = pd.concat(rows, ignore_index=True)
    per = ans.groupby(["T", "model", "group", "id"]).agg(c=("correct", "sum"), n=("correct", "size"),
                                                         cut=("truncated", "mean")).reset_index()
    assert (per.n == N).all()
    rs = snapshot_download("yuqing-wu/sodl-rescore-test-sft", repo_type="dataset", allow_patterns=["*/*.parquet"])
    for key, sc in SCORERS.items():
        r = pd.concat([pd.read_parquet(os.path.join(rs, sc, f"{g}.parquet"), columns=["id", "correct"]) for g in GROUPS])
        s = r.groupby("id").correct.agg(["sum", "size"])
        assert (s["size"] == 10).all() and len(s) == 800
        per = per.merge(s["sum"].rename("score_" + key), left_on="id", right_index=True, how="left")
    assert per.filter(like="score_").notna().all().all()
    return per


def build(per):
    rng = np.random.default_rng(0)
    series = []
    for (T, m), d in per.groupby(["T", "model"], sort=False):
        s = {"model": m, "T": T, "curves": {}, "ci1": {}, "ci64": {}, "cut": {}}
        sel = {g: d.group == g for g in GROUPS}
        sel["all"] = d.group.notna()
        for key in SCORERS:
            for b, lo, hi in REBINS:
                sel[f"{key}:{b}"] = d["score_" + key].between(lo, hi)
        for g, mask in sel.items():
            dg = d[mask]
            s["curves"][g] = [round(v, 4) for v in pass_curve(dg.c)]
            s["ci1"][g] = [round(v, 4) for v in boot(dg.c, 1, rng)]
            s["ci64"][g] = [round(v, 4) for v in boot(dg.c, 64, rng)]
            s["cut"][g] = round(float(dg.cut.mean()), 4)
        series.append(s)
    one = per.drop_duplicates("id")
    counts = {"all": len(one), **{g: int((one.group == g).sum()) for g in GROUPS}}
    flow = {}
    for key in SCORERS:
        for b, lo, hi in REBINS:
            counts[f"{key}:{b}"] = int(one["score_" + key].between(lo, hi).sum())
        flow[key] = {g: [int(one[one.group == g]["score_" + key].between(lo, hi).sum()) for _, lo, hi in REBINS]
                     for g in GROUPS}
    return {"models": MODELS, "colors": {m: color(m) for m in MODELS}, "groups": GROUP_SCORE, "ks": KS,
            "series": series, "counts": counts, "flow": flow, "rebins": [b for b, _, _ in REBINS]}


if __name__ == "__main__":
    out = sys.argv[1]
    data = build(load())
    tpl = open(os.path.join(REPO, "scripts", "blog", "passk_template.html")).read()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print("wrote", out, os.path.getsize(out) // 1024, "KB")
