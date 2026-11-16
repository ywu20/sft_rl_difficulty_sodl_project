"""Score problems on the base model, then bin and split them.

Steps:
    1. load_problems      -> pick N DeepScaleR problems
    2. generate           -> base model tries each one K times     (vLLM, GPU)
    3. grade_many         -> grade every try                       (math-verify)
    4. assign_bin         -> never / hard / medium / easy
    5. make_splits        -> test / val / train / leftover in each bin; never-solved -> never

Outputs in OUT_DIR:
    responses/chunk_XXXX.parquet  saved as it goes; a rerun skips finished chunks
    responses.parquet             every try: id, sample, response, answer, n_tokens, truncated, correct
    problems.parquet / .csv       one row per problem: id, problem, answer, n_correct, bin, split, ...
    summary.json                  counts per bin and split

Run (from the project folder):
    python scripts/difficulty_bins.py --n 200  --out-dir OUT   # test run (T4 is fine)
    python scripts/difficulty_bins.py --n 8700 --n-train-per-bin N_TRAIN --out-dir OUT   # real run (A100)

Scoring other problems with another model (e.g. an SFT checkpoint, before RL):
    python scripts/difficulty_bins.py --model output/sft/hard/final --temperature 1.0 --top-p 1.0 \
        --skip 8500 --n 10000 --no-splits --out-dir output/rescore_sft_hard
    --skip 8500   leaves out the 8,500 problems scored in step 1 (same shuffled order)
    --no-splits   stops after counting correct tries: problems.parquet gets n_correct,
                  mean_tokens and frac_truncated, but no bin or split
"""

import argparse
import glob
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.difficulty_bins.difficulty_bins import (
    BINS,
    assign_bin,
    load_problems,
    make_splits,
)  # noqa: E402
from src.generate import generate, load_model  # noqa: E402
from src.grading import grade_many  # noqa: E402
from src.prompt import STOP_STRINGS, build_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of problems")
    ap.add_argument(
        "--skip",
        type=int,
        default=0,
        help="leave out the first SKIP problems of the shuffled order (8500 = those scored in step 1)",
    )
    ap.add_argument(
        "--no-splits",
        action="store_true",
        help="only score: write n_correct per problem, without bins or test/val/train splits",
    )
    ap.add_argument("--k", type=int, default=10, help="tries per problem")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="0.6 = evaluation setting of Yue et al.",
    )
    ap.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="0.95 = evaluation setting of Yue et al.",
    )
    ap.add_argument("--chunk", type=int, default=500, help="problems per saved file")
    ap.add_argument(
        "--n-test-per-bin",
        type=int,
        default=200,
        help="test problems taken from each bin",
    )
    ap.add_argument(
        "--n-val-per-bin",
        type=int,
        default=100,
        help="validation problems taken from each bin",
    )
    ap.add_argument(
        "--n-train-per-bin",
        type=int,
        default=1200,
        help="SFT training problems taken from each bin; the same for every bin",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    resp_dir = os.path.join(args.out_dir, "responses")
    os.makedirs(resp_dir, exist_ok=True)

    # Every chunk in out_dir must come from the same sampling settings.
    settings = {
        "model": args.model,
        "k": args.k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    # Chunks hold problems by position, so a folder's chunks only fit one --skip.
    # Recorded only when used, so folders from before --skip existed still match.
    if args.skip:
        settings["skip"] = args.skip
    settings_path = os.path.join(args.out_dir, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path) as f:
            saved = json.load(f)
        if saved != settings:
            sys.exit(
                f"{args.out_dir} holds results for {saved}, not {settings}. Use a new --out-dir."
            )
    else:
        with open(settings_path, "w") as f:
            json.dump(settings, f, indent=2)

    # 1. Problems
    problems = load_problems(args.n, args.seed, skip=args.skip)
    problems.to_parquet(os.path.join(args.out_dir, "problems_raw.parquet"), index=False)
    print(f"{len(problems)} problems loaded")

    # 2-3. Generate and grade, one chunk at a time
    llm = None
    for start in range(0, len(problems), args.chunk):
        path = os.path.join(resp_dir, f"chunk_{start // args.chunk:04d}.parquet")
        part = problems.iloc[start : start + args.chunk]
        # Reuse a saved chunk only if it holds exactly this chunk's problems.
        if os.path.exists(path) and set(
            pd.read_parquet(path, columns=["id"])["id"]
        ) == set(part["id"]):
            print(f"skip {path} (already done)")
            continue
        if llm is None:
            llm = load_model(args.model, args.max_tokens, args.seed)

        t0 = time.time()
        samples = generate(
            llm,
            [build_prompt(p) for p in part["problem"]],
            k=args.k,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            stop=STOP_STRINGS,
            seed=args.seed,
        )
        secs = time.time() - t0

        rows = [
            {
                "id": pid,
                "sample": i,
                "response": s.text,
                "answer": ans,
                "n_tokens": s.n_tokens,
                "truncated": s.truncated,
            }
            for pid, ans, group in zip(part["id"], part["answer"], samples)
            for i, s in enumerate(group)
        ]
        df = pd.DataFrame(rows)
        df["correct"] = grade_many(
            list(zip(df["response"], df["answer"])), processes=os.cpu_count() or 2
        )
        df.to_parquet(path, index=False)
        print(
            f"{path}: accuracy {df['correct'].mean():.2f}, {df['n_tokens'].sum() / secs:.0f} tokens/s, "
            f"{secs / 60:.1f} min (3000 problems at this speed = {secs / len(part) * 3000 / 3600:.1f} h)"
        )

    # Combine all chunks
    files = sorted(glob.glob(os.path.join(resp_dir, "chunk_*.parquet")))
    responses = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    responses = responses[responses["id"].isin(problems["id"])]
    responses.to_parquet(os.path.join(args.out_dir, "responses.parquet"), index=False)

    # 4. Count and bin
    per_problem = (
        responses.groupby("id")
        .agg(
            n_correct=("correct", "sum"),
            mean_tokens=("n_tokens", "mean"),
            frac_truncated=("truncated", "mean"),
        )
        .reset_index()
    )
    problems = problems.merge(per_problem, on="id")

    if args.no_splits:
        # Scores only: buckets are made later from n_correct, for the step that needs them.
        problems.to_parquet(os.path.join(args.out_dir, "problems.parquet"), index=False)
        problems.to_csv(os.path.join(args.out_dir, "problems.csv"), index=False)
        summary = {
            "n_problems": len(problems),
            "k": args.k,
            "accuracy_overall": round(float(responses["correct"].mean()), 4),
            "frac_truncated": round(float(responses["truncated"].mean()), 4),
            "n_correct_histogram": {
                int(k): int(v)
                for k, v in problems["n_correct"].value_counts().sort_index().items()
            },
        }
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"\n{len(problems)} problems, {len(responses)} tries, accuracy {summary['accuracy_overall']}, "
            f"cut off at max length {summary['frac_truncated']:.1%}"
        )
        print("\nProblems by number correct:")
        print(problems["n_correct"].value_counts().sort_index().to_string())
        return

    problems["bin"] = problems["n_correct"].apply(assign_bin)

    # 5. Splits
    problems["split"] = make_splits(
        problems,
        n_test=args.n_test_per_bin,
        n_val=args.n_val_per_bin,
        n_train=args.n_train_per_bin,
        seed=args.seed,
    )

    problems.to_parquet(os.path.join(args.out_dir, "problems.parquet"), index=False)
    problems.to_csv(os.path.join(args.out_dir, "problems.csv"), index=False)

    crosstab = (
        pd.crosstab(problems["bin"], problems["split"])
        .reindex(BINS)
        .fillna(0)
        .astype(int)
    )
    summary = {
        "n_problems": len(problems),
        "k": args.k,
        "accuracy_overall": round(float(responses["correct"].mean()), 4),
        "frac_truncated": round(float(responses["truncated"].mean()), 4),
        "n_correct_histogram": {
            int(k): int(v)
            for k, v in problems["n_correct"].value_counts().sort_index().items()
        },
        "bin_by_split": {
            b: {s: int(v) for s, v in crosstab.loc[b].items()} for b in BINS
        },
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n{len(problems)} problems, {len(responses)} tries, accuracy {summary['accuracy_overall']}, "
        f"cut off at max length {summary['frac_truncated']:.1%}"
    )
    print("\nProblems by number correct:")
    print(problems["n_correct"].value_counts().sort_index().to_string())
    print("\nBins x splits:")
    print(crosstab.to_string())


if __name__ == "__main__":
    main()
