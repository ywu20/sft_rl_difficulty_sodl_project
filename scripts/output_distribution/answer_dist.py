"""The 64 test answers per problem for every model, one figure per problem.

Shen et al. style: three panels, Base | SFT (easy, medium, hard side by side) | RL (all five runs side by side,
hatched = started from SFT-hard). x = the most common answers over all models, y = share of the model's 64 answers (base T 0.6, fine-tuned T 1.0). The right
answer (any equivalent form) is marked ✓ and outlined in red; "no answer" (no \\boxed{}, almost always a response cut
off at 4,096 tokens) comes last.

    from answer_dist import load, plot_problem       # notebook: one problem
    python scripts/output_distribution/answer_dist.py png OUT_DIR         # all 800 problems as PNGs
    python scripts/output_distribution/answer_dist.py html OUT.html       # the blog's interactive viewer (data embedded)
"""
import json, os, sys, textwrap
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANSWERS = os.path.join(REPO, "output", "output_distribution", "answers_test.parquet")
MODELS = {"base": "Base", "sft_easy": "SFT-easy", "sft_medium": "SFT-medium", "rl_medium_1-2": "RL medium 1-2",
          "rl_medium_3-4": "RL medium 3-4", "rl_medium_5-7": "RL medium 5-7",
          "sft_hard": "SFT-hard", "rl_hard_1-2": "RL hard 1-2", "rl_hard_5-7": "RL hard 5-7"}
GROUPS = ["easy", "medium", "hard", "never"]
GROUP_SCORE = {"easy": "7-10", "medium": "3-6", "hard": "1-2", "never": "0"}
N_ANS = 8  # candidate answers shown: the most common over all models (the right one always included)
RIGHT_EDGE = "#e0312b"
# SFT: one blue ramp by SFT data difficulty; RL: one ramp by RL data difficulty, hatched when started from SFT-hard
COLOR = {"base": "#8a8985", "sft_easy": "#74c9a0", "sft_medium": "#1b9e6b", "sft_hard": "#0b5e3f",
         "1-2": "#2a78d6", "3-4": "#b4489a", "5-7": "#eb6834"}   # same colors as the notebooks
SFTS = ["sft_easy", "sft_medium", "sft_hard"]
RLS = ["rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7", "rl_hard_1-2", "rl_hard_5-7"]


def color(m):
    return COLOR[m] if m in COLOR else COLOR[m.rsplit("_", 1)[1]]


def load():
    """Answer counts per (problem, model, answer) and the problems' text, right answer and base group."""
    from huggingface_hub import snapshot_download
    t = pd.read_parquet(ANSWERS, columns=["id", "group", "model", "key"])
    cnt = t.groupby(["id", "model", "key"]).size()
    root = snapshot_download("yuqing-wu/sodl-test-set", repo_type="dataset", allow_patterns=["problems.parquet"])
    probs = pd.read_parquet(os.path.join(root, "problems.parquet")).set_index("id")
    probs = probs.loc[sorted(t.id.unique())].join(t.drop_duplicates("id").set_index("id").group)
    return cnt, probs


def candidates(cnt, pid):
    """The answers on the x axis, in order of total count over all models, and each model's share of each.
    "<correct>" is the right answer in any form; "<none>" (no answer) always comes last."""
    c = cnt.loc[pid]
    tot = c.groupby("key").sum().drop("<none>", errors="ignore").sort_values(ascending=False)
    keys = tot.index[:N_ANS].tolist()
    if "<correct>" not in keys:
        keys = keys[: N_ANS - 1] + ["<correct>"]
    keys.append("<none>")
    share = {m: [float(c.get((m, k), 0)) / 64 for k in keys] for m in MODELS}
    return keys, share


def label(k, answer, n=14):
    if k == "<correct>":
        return short(answer, n) + " ✓"
    return "no answer" if k == "<none>" else short(k, n)


def short(s, n=18):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def plot_problem(cnt, probs, pid, save=None, show_text=True):
    """Shen et al. (2026, Fig. 20) layout: Base | SFT (easy, medium, hard side by side) | RL (all five runs side by
    side; hatched = started from SFT-hard). x = the most common answers; the right answer's bars are outlined in red."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    p = probs.loc[pid]
    keys, share = candidates(cnt, pid)
    names = [label(k, p.answer) for k in keys]
    ri = keys.index("<correct>")
    x = np.arange(len(keys))
    text = textwrap.fill(" ".join(p.problem.split()), 150)
    if len(text) > 800:
        text = text[:800].rsplit(" ", 1)[0] + " …"
    n_lines = text.count("\n") + 1 if show_text else 0
    head_in = 0.45 + 0.16 * n_lines
    H = 4.6 + head_in
    fig, axes = plt.subplots(1, 3, figsize=(18, H), sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1.4, 2], left=0.045, right=0.87, bottom=1.25 / H,
                                              top=1 - (head_in + 0.35) / H, wspace=0.05))

    def bars(ax, models):
        w = 0.82 / len(models)
        for j, m in enumerate(models):
            ys = share[m]
            ax.bar(x + (j - (len(models) - 1) / 2) * w, ys, w, color=color(m),
                   hatch="///" if m.startswith("rl_hard") else None,
                   edgecolor=[RIGHT_EDGE if i == ri else "#33332f" for i in range(len(ys))],
                   linewidth=[1.8 if i == ri else 0.5 for i in range(len(ys))])

    for ax, models, title in zip(axes, [["base"], SFTS, RLS], ["Base", "SFT", "RL"]):
        bars(ax, models)
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xticks(x, names, rotation=40, ha="right", fontsize=8.5)
        for i, lab in enumerate(ax.get_xticklabels()):
            lab.set_parse_math(False)
            if i == ri:
                lab.set_color(RIGHT_EDGE)
        ax.set_ylim(0, 1); ax.grid(axis="y", color="#e6e5e0", lw=0.6, ls="--"); ax.set_axisbelow(True)
    axes[0].set_ylabel("probability (share of 64 answers)", fontsize=9)
    handles = [Patch(facecolor=color(m), edgecolor="#33332f", hatch="///" if m.startswith("rl_hard") else None,
                     label=MODELS[m]) for m in SFTS + RLS]
    handles += [Patch(facecolor="white", edgecolor=RIGHT_EDGE, linewidth=2, label="right answer")]
    axes[2].legend(handles=handles, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.02))
    head = f"{pid}   base group: {p.group} (base solved {GROUP_SCORE[p.group]}/10 when binned)   right answer: {p.answer}"
    fig.text(0.01, 1 - 0.12 / H, head, va="top", fontsize=11, weight="bold", parse_math=False)
    if show_text:
        fig.text(0.01, 1 - 0.42 / H, text, va="top", fontsize=8.5, color="#333", parse_math=False, family="monospace")
    if save:
        fig.savefig(save, dpi=100)
        plt.close(fig)
    return fig


def blog_json(cnt, probs):
    rows = []
    for pid, p in probs.iterrows():
        keys, share = candidates(cnt, pid)
        rows.append({"id": pid, "group": p.group, "problem": p.problem, "answer": str(p.answer), "keys": keys,
                     "counts": {m: [round(v * 64) for v in share[m]] for m in MODELS}})
    return {"models": MODELS, "groups": GROUP_SCORE, "sfts": SFTS, "rls": RLS, "colors": COLOR, "problems": rows}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    what, out = sys.argv[1], sys.argv[2]
    cnt, probs = load()
    if what == "png":
        os.makedirs(out, exist_ok=True)
        for i, pid in enumerate(probs.index):
            plot_problem(cnt, probs, pid, save=os.path.join(out, f"{probs.loc[pid, 'group']}_{pid}.png"))
            if i % 100 == 0:
                print(i, flush=True)
    elif what == "html":  # self-contained interactive page for the blog (assets/html/<SLUG>/)
        tpl = open(os.path.join(REPO, "scripts", "output_distribution", "answer_viewer_template.html")).read()
        data = json.dumps(blog_json(cnt, probs), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        kx = os.path.join(REPO, "scripts", "output_distribution", "vendor", "katex")
        css = open(os.path.join(kx, "katex.min.css")).read().replace(
            "url(fonts/", "url(https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/fonts/")
        js = open(os.path.join(kx, "katex.min.js")).read() + "\n" + open(os.path.join(kx, "auto-render.min.js")).read()
        tpl = tpl.replace("/*KATEX_CSS*/", css).replace("/*KATEX_JS*/", js.replace("</script", "<\\/script"))
        open(out, "w").write(tpl.replace("/*DATA*/null", data))
    print("done")
