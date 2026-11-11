"""Generate SFT targets: Qwen3-8B solutions for every train and validation problem.

The data processing it calls is in src/generate_teacher_solutions/generate_teacher_solutions.py.

Steps:
    1. read problems.parquet, keep train + val rows     -> selected           (pandas)
    2. per bin, sample_bin: attempt 0, 1, 2, ... for    -> every attempt      (src/generate.py + src/grading.py)
       every problem still unsolved, until it is
       solved or has had MAX_ATTEMPTS
    3. generate_solutions, keep_rates                    -> earliest usable try per problem, and how many were lost
    4. build_sft                                         -> same train size in every bin, student prompts
    5. write one file per bin and split                  -> output/sft_data/{bin}_{split}.parquet

Outputs in --out-dir (default output/sft_data):
    responses/{bin}/attempt{A}_chunk_XXXX.parquet every try, saved as it goes (id, sample, response, answer, n_tokens, truncated, correct)
    responses.parquet                             every try, all bins, in one file: the copy to keep
    {bin}_{split}.parquet                         the SFT data: id, bin, split, prompt, response, n_tokens
    settings.json                                 the sampling settings used

Run (from the project folder, on an A100; Qwen3-8B does not fit on a T4):
    python scripts/generate_teacher_solutions.py --problems output/difficulty_bins_base_model/problems.parquet

Generate all three bins before training any SFT run: build_sft can only size the
training sets once every bin's losses are known.

Testable on a laptop: the tests put saved chunk files in place and a fake vLLM, so
sample_bin skips what is saved and main runs end to end without a GPU.
"""

import argparse
import functools
import glob
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.generate_teacher_solutions.generate_teacher_solutions import (  # noqa: E402, F401
    MAX_ATTEMPTS,
    build_sft,
    keep_rates,
    generate_solutions,
    teacher_prompt,
)
from src.generate import generate, load_model  # noqa: E402, F401
from src.grading import grade_many  # noqa: E402, F401
from src.prompt import STOP_STRINGS  # noqa: E402, F401

BINS = ["easy", "medium", "hard"]
ATTEMPT_COLUMNS = [
    "id",
    "sample",
    "response",
    "answer",
    "n_tokens",
    "truncated",
    "correct",
]


def read_chunks(paths):
    """Every saved chunk file in `paths`, as one DataFrame (empty, with ATTEMPT_COLUMNS, if none)."""
    if not paths:
        return pd.DataFrame(columns=ATTEMPT_COLUMNS)
    return pd.concat([pd.read_parquet(f) for f in sorted(paths)], ignore_index=True)


def parse_args():
    """Command-line flags. Dashes become underscores: --out-dir is args.out_dir."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--problems",
        type=str,
        required=True,
        help="problems.parquet from the difficulty-bins step",
    )
    ap.add_argument("--out-dir", type=str, default="output/sft_data")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    # Qwen3 model card, non-thinking mode: temperature 0.7, top_p 0.8, top_k 20.
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="the student's cap, so no target is longer than it can write",
    )
    ap.add_argument("--chunk", type=int, default=200, help="problems per saved file")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def sample_bin(rows_of_bin, bin_dir, get_llm, args):
    """Rejection-sample one bin, attempt by attempt; return every attempt it made.

    rows_of_bin: the bin's train + val problems (columns id, problem, answer, ...).
    bin_dir:     the folder for this bin's chunk files (exists already).
    get_llm:     get_llm() returns the model, loading it on the first call only. Call it
                 only when a chunk really needs generating, so a rerun with everything
                 saved never loads the 16 GB model.
    args:        the parsed flags (temperature, top_p, top_k, max_tokens, seed, chunk).

    How one bin goes, e.g. three problems A, B, C:
        attempt 0: read nothing     -> todo A B C -> generate, grade, save  (A wrong, B right, C wrong)
        attempt 1: read attempt 0   -> todo A C   -> generate, grade, save  (A right, C wrong)
        attempt 2: read attempts 0-1 -> todo C    -> generate, grade, save  (C wrong) ... up to attempt 7
    Each attempt's answers are graded right after they are generated, then saved with
    a `correct` column. The next attempt only reads that column; nothing is re-graded.
    A rerun after a crash reads the same files, so it skips what is saved and redoes
    only the missing chunk.
    """
    for attempt in range(MAX_ATTEMPTS):
        # --- 1. Read the EARLIER attempts (0 .. attempt-1), already graded --------------
        # Not this attempt's own files: on a rerun they exist, and counting them would
        # change which problems this attempt was supposed to sample.
        earlier = read_chunks(
            [
                f
                for a in range(attempt)
                for f in glob.glob(os.path.join(bin_dir, f"attempt{a}_chunk_*.parquet"))
            ]
        )

        # --- 2. Which problems still need an answer --------------------------------------
        # generate_solutions only filters the saved `correct` column: no model, no grading.
        done = generate_solutions(earlier)["id"]  # ids with a usable answer already
        todo = rows_of_bin[~rows_of_bin["id"].isin(done)].reset_index(drop=True)

        if len(todo) == 0:  # every problem has a usable answer
            break
        print(f"{bin_dir} attempt {attempt}: {len(todo)} of {len(rows_of_bin)} still unsolved")

        # --- 3. Generate, grade and save `todo`, one chunk at a time ------------------------
        for start in range(0, len(todo), args.chunk):
            path = os.path.join(bin_dir, f"attempt{attempt}_chunk_{start // args.chunk:04d}.parquet")
            part = todo.iloc[start : start + args.chunk]
            # Reuse a saved chunk only if it holds exactly this chunk's problems. Checked
            # before get_llm(), so a rerun with everything saved never loads the model.
            if os.path.exists(path) and set(
                pd.read_parquet(path, columns=["id"])["id"]
            ) == set(part["id"]):
                print(f"skip {path} (already done)")
                continue

            t0 = time.time()
            samples = generate(
                get_llm(),
                [teacher_prompt(p) for p in part["problem"]],
                k=1,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                stop=STOP_STRINGS,
                seed=args.seed + attempt,  # a new seed each attempt, or it repeats itself
            )
            secs = time.time() - t0

            # sample = attempt, so the earliest answer has the lowest sample number.
            rows = [
                {
                    "id": pid,
                    "sample": attempt,
                    "response": s.text,
                    "answer": ans,
                    "n_tokens": s.n_tokens,
                    "truncated": s.truncated,
                }
                for pid, ans, group in zip(part["id"], part["answer"], samples)
                for s in group
            ]
            df = pd.DataFrame(rows)
            # Graded once, here, and saved with the answers.
            df["correct"] = grade_many(
                list(zip(df["response"], df["answer"])), processes=os.cpu_count() or 2
            )
            df.to_parquet(path, index=False)
            print(
                f"{path}: accuracy {df['correct'].mean():.2f}, {df['n_tokens'].sum() / secs:.0f} tokens/s, "
                f"{secs / 60:.1f} min"
            )

    # --- 4. Every attempt of this bin, from all its files --------------------------------------
    return read_chunks(glob.glob(os.path.join(bin_dir, "attempt*_chunk_*.parquet")))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Every chunk in out_dir must come from the same sampling settings.
    settings = {
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "max_attempts": MAX_ATTEMPTS,
        "seed": args.seed,
    }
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

    # 1. Problems: train + val get a teacher answer; test, leftover and never don't.
    problems = pd.read_parquet(args.problems)
    selected = problems[problems["split"].isin(["train", "val"])].reset_index(drop=True)
    print(f"{len(selected)} problems need a teacher answer")
    print(pd.crosstab(selected["bin"], selected["split"]).reindex(BINS).to_string())

    # 2. Sample every bin. get_llm() loads the model on its first call only, so a rerun
    #    with every chunk saved never loads it.
    get_llm = functools.lru_cache(maxsize=None)(
        lambda: load_model(args.model, args.max_tokens, args.seed)
    )
    parts = []
    for b in BINS:
        bin_dir = os.path.join(args.out_dir, "responses", b)
        os.makedirs(bin_dir, exist_ok=True)
        rows_of_bin = selected[selected["bin"] == b].reset_index(drop=True)
        parts.append(sample_bin(rows_of_bin, bin_dir, get_llm, args))

    # Combine every attempt into one file, the raw record to keep (as in difficulty_bins).
    responses = pd.concat(parts, ignore_index=True)
    responses = responses[responses["id"].isin(selected["id"])]
    responses.to_parquet(os.path.join(args.out_dir, "responses.parquet"), index=False)

    # 3. The earliest usable answer per problem, and what was lost.
    chosen = generate_solutions(responses)
    print(f"\n{len(responses)} attempts, accuracy {responses['correct'].mean():.3f}, "
          f"cut off at max length {responses['truncated'].mean():.1%}")
    print("\nShare of problems with a usable answer:")
    print(keep_rates(selected, chosen).round(3).to_string())
    print("\nAttempt each kept answer came from (0 = first try):")
    attempt_of = chosen.merge(selected[["id", "bin"]], on="id")
    print(pd.crosstab(attempt_of["bin"], attempt_of["sample"]).reindex(BINS).fillna(0).astype(int).to_string())
    n_think = responses[responses["correct"]]["response"].str.contains("<think>", regex=False).sum()
    print(f"\ncorrect answers dropped for containing <think>: {n_think}")

    # 4. The SFT table: same train size in every bin, student prompts.
    sft = build_sft(selected, chosen, args.seed)
    print("\nSFT rows by bin and split:")
    print(pd.crosstab(sft["bin"], sft["split"]).reindex(BINS).to_string())

    # 5. One file per bin and split.
    for (b, s), group in sft.groupby(["bin", "split"]):
        group.to_parquet(os.path.join(args.out_dir, f"{b}_{s}.parquet"), index=False)

    # Read one: is it what we want the 1.7B model to learn to write?
    row = sft.iloc[0]
    print(f"\nExample ({row['id']}, {row['bin']} {row['split']}):\n{row['prompt']}{row['response']}")


if __name__ == "__main__":
    main()
