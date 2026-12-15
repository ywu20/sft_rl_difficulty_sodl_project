"""Pull each response's final answer, for the output-distribution analysis.

Uses math-verify's parse on the full response, the same parser as the grading
(src/grading.py), and keeps a canonical string of the parsed answer, so answers
that parse to the same expression (1/2, 0.5 written as \\frac{1}{2}) share a key.
Correct responses (the existing `correct` column) all get the key "<correct>", so
every equivalent form of the right answer counts as one answer. A wrong response
with no \\boxed{} gets "<none>" (no answer): math-verify falls back to the last
expression anywhere in the text, which for a truncated response is not an answer.

Two sources:
    test  yuqing-wu/sodl-eval-pass64-t1, and TW3196/sodl-test-pass64-t1 for SFT-easy: 9 models x 800 test
          problems x 64 answers (T 1.0, same settings and seed), except base: T 0.6 / top-p 0.95 (its better
          temperature), from output/test_pass64_t06/base/ (run on Colab)
    val   yuqing-wu/sodl-rl-sft-*/val/step_*.parquet: 5 RL runs x steps 0-150 x 500
          validation problems x 8 answers (T 0.6); step 0 is the SFT start

    python scripts/output_distribution/extract_answers.py --out-dir output/output_distribution
    python scripts/output_distribution/extract_answers.py --add-models sft_easy   # add one model to answers_test
Writes answers_test.parquet and answers_val.parquet (no response text).
"""

import argparse
import glob
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

TEST_REPO = "yuqing-wu/sodl-eval-pass64-t1"
TEST_MODELS = ["base", "sft_easy", "sft_medium", "sft_hard", "rl_medium_1-2", "rl_medium_3-4", "rl_medium_5-7",
               "rl_hard_1-2", "rl_hard_5-7"]
TEST_SOURCE = {"sft_easy": "TW3196/sodl-test-pass64-t1"}  # every other model: TEST_REPO
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_LOCAL = {"base": os.path.join(REPO, "output", "test_pass64_t06")}  # base at T 0.6, read from disk
GROUPS = ["easy", "medium", "hard", "never"]
RUN_REPOS = {"rl_medium_1-2": "yuqing-wu/sodl-rl-sft-medium-1-2", "rl_medium_3-4": "yuqing-wu/sodl-rl-sft-medium-3-4",
             "rl_medium_5-7": "yuqing-wu/sodl-rl-sft-medium-5-7",
             "rl_hard_1-2": "yuqing-wu/sodl-rl-sft-hard-1-2", "rl_hard_5-7": "yuqing-wu/sodl-rl-sft-hard-5-7"}
KEEP = ["id", "sample", "correct", "n_tokens", "truncated"]


def answer_key(response):
    from math_verify import parse
    try:
        pred = parse(response)
        if not pred:
            return "<none>"
        try:
            return str(pred[0])
        except Exception:  # some sympy objects fail to print (e.g. PrecisionExhausted)
            return str(pred[-1])  # math-verify's second item: the answer as written
    except Exception:
        return "<none>"


def load_test(models=TEST_MODELS):
    parts = []
    for m in models:
        root = TEST_LOCAL.get(m) or snapshot_download(TEST_SOURCE.get(m, TEST_REPO), repo_type="dataset",
                                                      allow_patterns=[f"{m}/{g}.parquet" for g in GROUPS])
        for g in GROUPS:
            d = pd.read_parquet(os.path.join(root, m, f"{g}.parquet"), columns=KEEP + ["response"])
            parts.append(d.assign(model=m, step=-1, group=g))
    return pd.concat(parts, ignore_index=True)


def load_val():
    parts = []
    for run, repo in RUN_REPOS.items():
        root = snapshot_download(repo, allow_patterns=["val/step_*.parquet"])
        for f in sorted(glob.glob(os.path.join(root, "val", "step_*.parquet"))):
            d = pd.read_parquet(f, columns=KEEP + ["response", "step", "n_correct"])
            # group = the SFT start's score out of 10, as in notebooks/rl/rl_validation.ipynb
            d["group"] = np.select([d.n_correct <= 2, d.n_correct <= 6], ["1-2", "3-6"], "7-10")
            parts.append(d.drop(columns="n_correct").assign(model=run))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="output/output_distribution")
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--only", choices=["val", "test"], help="extract one source only")
    ap.add_argument("--add-models", nargs="+", choices=TEST_MODELS,
                    help="test only: extract these models and add them to the existing answers_test.parquet")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name, loader in [("val", load_val), ("test", load_test)]:
        if (args.only or args.add_models) and name != (args.only or "test"):
            continue
        d = load_test(args.add_models) if args.add_models else loader()
        print(f"{name}: {len(d):,} responses", flush=True)
        with get_context("spawn").Pool(args.processes) as pool:
            keys = pool.map(answer_key, d.response.tolist(), chunksize=256)
        boxed = d.response.str.contains("\\boxed", regex=False)
        d["has_boxed"] = boxed
        d["key"] = np.where(d.correct, "<correct>", np.where(boxed, keys, "<none>"))
        d = d.drop(columns="response")
        out = os.path.join(args.out_dir, f"answers_{name}.parquet")
        if args.add_models:
            old = pd.read_parquet(out)
            d = pd.concat([old[~old.model.isin(args.add_models)], d[old.columns]], ignore_index=True)
        d.to_parquet(out, index=False)
        print(f"saved {out}: no answer {(d.key == '<none>').mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
