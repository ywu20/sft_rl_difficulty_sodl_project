"""Per problem, how each RL run's 64 test answers changed from its SFT start's 64.

Shen et al. (2026, "Understanding Reasoning from Pretraining to Post-Training", Sec. 4.1 and Table 13) categories,
`shen_classify()`. A problem's answer probabilities are its counts out of 64 (Shen et al.: move probabilities from 128
sampled traces); the top-k set is the k = 3 most common answers (no answer is not an answer; ties at the 3rd place are
all in the set; an answer given 0 times is never in it); a* is the right answer (any equivalent form).
    ground-truth amplification  a* in top-3 before and after, and its probability rises
    tail discovery              a* not in top-3 before (probability < 0.05, i.e. at most 3 of 64), in top-3 after
    top-k correction            a* not in top-3 before (probability >= 0.05), in top-3 after
    ground-truth regression     a* in top-3 before, not after
    wrong-mode amplification    a* out of top-3 before and after; SFT's most common answer w is still in RL's top-3 and
                                its probability rises
    other                       everything else (a* in top-3 with no gain, wrong-answer switches, ...)
Our addition, only with suppression=True (taken out of "other"; the mirror of wrong-mode amplification):
    wrong-mode suppression      a* out of top-3 before and after; the probability of SFT's most common answer w falls
                                (whether or not w stays in RL's top-3)
"Before" is the SFT start, "after" the RL run's final checkpoint (step 150); with pairs=SFT_START, "before" is the
base model and "after" each SFT model (checkpoint 120).

    from answer_types import shen_classify, SFT_START     # one row per (run, problem)
    shen_classify()            RL runs vs their SFT start
    shen_classify(SFT_START)   SFT models vs the base model
    shen_classify(suppression=True)   adds wrong-mode suppression; categories in SHEN_EXT
"""
import os
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANSWERS = os.path.join(REPO, "output", "output_distribution", "answers_test.parquet")
SFT_START = {"sft_easy": "base", "sft_medium": "base", "sft_hard": "base"}  # SFT vs the base model
START = {"rl_medium_1-2": "sft_medium", "rl_medium_3-4": "sft_medium", "rl_medium_5-7": "sft_medium",
         "rl_hard_1-2": "sft_hard", "rl_hard_5-7": "sft_hard"}


SHEN = ["ground-truth amplification", "tail discovery", "top-k correction", "ground-truth regression",
        "wrong-mode amplification", "other"]
SUPPRESSION = "wrong-mode suppression"
SHEN_EXT = SHEN[:5] + [SUPPRESSION, "other"]  # with suppression=True
K, EPS_TAIL = 3, 0.05


def top_k(c, k=K):
    """Answers (no answer excluded) whose count is at least the k-th largest; ties at the k-th place all count."""
    c = c.drop("<none>", errors="ignore")
    c = c[c > 0].sort_values(ascending=False)
    return set(c.index) if len(c) <= k else set(c[c >= c.iloc[k - 1]].index)


def shen_type(a, b, n=64, suppression=False):
    """a, b: answer counts of the SFT start and the RL run on one problem."""
    ta, tb = top_k(a), top_k(b)
    pa, pb = a.get("<correct>", 0) / n, b.get("<correct>", 0) / n
    ina, inb = "<correct>" in ta, "<correct>" in tb
    if ina and inb:
        return SHEN[0] if pb > pa else SHEN[5]
    if not ina and inb:
        return SHEN[1] if pa < EPS_TAIL else SHEN[2]
    if ina and not inb:
        return SHEN[3]
    aa = a.drop("<none>", errors="ignore")
    if aa.sum():
        w = aa.idxmax()  # SFT's most common answer: wrong here, since a* is not in its top-3
        if w in tb and b.get(w, 0) > a[w]:
            return SHEN[4]
        if suppression and b.get(w, 0) < a[w]:
            return SUPPRESSION
    return SHEN[5]


def shen_classify(pairs=START, answers=None, suppression=False):
    t = pd.read_parquet(answers or ANSWERS, columns=["id", "group", "model", "key"])
    cnt = t.groupby(["model", "id", "key"]).size()
    grp = t.drop_duplicates("id").set_index("id").group
    rows = []
    for rl, sft in pairs.items():
        for pid in grp.index:
            a, b = cnt.loc[sft, pid], cnt.loc[rl, pid]
            rows.append({"run": rl, "id": pid, "group": grp[pid], "c_sft": int(a.get("<correct>", 0)),
                         "c_rl": int(b.get("<correct>", 0)), "top3_sft": "<correct>" in top_k(a),
                         "top3_rl": "<correct>" in top_k(b), "type": shen_type(a, b, suppression=suppression)})
    return pd.DataFrame(rows)
