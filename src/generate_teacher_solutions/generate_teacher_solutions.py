"""Pick the SFT targets: one correct Qwen3-8B solution per train and validation problem.

The GPU part (generating and grading attempts) is in
scripts/generate_teacher_solutions.py. This file holds the decisions about which
attempts become SFT data.

Sampling is rejection sampling: every train and val problem gets attempts until it has
one usable attempt or has had MAX_ATTEMPTS.

Functions (tests: `python tests/test_generate_teacher_solutions.py`):
    generate_solutions   the earliest usable attempt per problem
    keep_rates           what share of problems got one, per bin and split
    build_sft            the final SFT table: same train size in every bin, student prompts
"""

import pandas as pd
import os

from src.prompt import build_prompt
from src.grading import grade_many

# Sample until a problem has one usable attempt, at most MAX_ATTEMPTS, the same cap for
# every bin. Attempt 0 is every problem's first try; attempt 1 is a second try for the
# problems still unsolved; and so on. Each attempt number is one batched vLLM call over
# all those problems, and an attempt's sample number is its attempt number. Easy
# problems usually finish at attempt 0. A problem solved early is never sampled again,
# so no attempts are wasted.
MAX_ATTEMPTS = 8

# Qwen3's chat template with enable_thinking=False ends the prompt with an empty
# think block, which tells the model to answer directly. The student never sees
# this: its SFT prompt is plain build_prompt(problem), and the target is the
# teacher's response.
THINKING_OFF = "<think>\n\n</think>\n\n"

SFT_COLUMNS = ["id", "bin", "split", "prompt", "response", "n_tokens"]


def teacher_prompt(problem):
    """The prompt string given to Qwen3-8B: our usual prompt with thinking turned off."""
    return build_prompt(problem) + THINKING_OFF


def generate_solutions(responses):
    """The earliest usable attempt for each problem.

    `responses` has one row per attempt, with at least the columns
    id, sample, response, correct, truncated. It may hold several attempts per problem.

    1. Usable attempts only. An attempt is usable if it is correct, not truncated,
       and its response does not contain "<think>" (the teacher started thinking
       despite THINKING_OFF).
    2. For each id, keep the usable attempt with the lowest sample number.

    Return those rows of `responses`, with all columns and a fresh index. Ids with no
    usable attempt are left out. The script also uses this between attempts: an id
    that appears in generate_solutions(attempts so far) needs no more attempts.

    Why the lowest sample number is fair: attempts are independent draws from the
    teacher, so the first usable one in sample order is a random draw from "the
    teacher's correct solutions", the same as picking at random among them. What
    would NOT be fair is the first to finish generating, or the shortest: short
    answers would win more often and teach the student a terser style.
    """
    # astype(bool): an empty `responses` (no attempts yet) has object columns, and ~ on
    # those would fail.
    usable = (
        responses["correct"].astype(bool)
        & ~responses["truncated"].astype(bool)
        & ~responses["response"].str.contains("<think>", regex=False)
    )
    return (
        responses[usable]
        .sort_values("sample", kind="stable")
        .drop_duplicates("id", keep="first")
        .reset_index(drop=True)
    )


def keep_rates(selected, chosen):
    """Share of problems that got a solution, per bin and split.

    `selected` has one row per train or val problem (columns id, bin, split);
    `chosen` is the output of generate_solutions. Return a DataFrame with one row per bin
    (index "easy", "medium", "hard", in that order) and one column per split
    ("train", "val"), holding the fraction of that bin's problems in that split whose
    id is in `chosen`.
    """
    kept = selected.assign(kept=selected["id"].isin(chosen["id"]))
    rates = kept.groupby(["bin", "split"])["kept"].mean().unstack()
    return rates.reindex(["easy", "medium", "hard"])


def build_sft(selected, chosen, seed=0):
    """The SFT table: one row per problem with a solution, same train size in every bin.

    `selected` has one row per train or val problem (columns id, problem, answer, bin,
    split); `chosen` is the output of generate_solutions (columns id, sample, response,
    n_tokens, ...).

    1. Join: give each chosen attempt its problem's problem text, bin and split.
    2. Equalize: some problems got no solution, mostly hard ones, so the bins' train
       rows no longer match in size. Keep a random subset of each bin's train rows,
       all the size of the smallest bin's train rows. Keep every val row.
    3. Student prompt: prompt = build_prompt(problem). Not teacher_prompt: the student
       was scored, and will be evaluated, without the think block.

    Return the columns SFT_COLUMNS, in that order, with a fresh index. The same seed
    must give the same rows.

    Why step 2: the data-quantity confound. If SFT-easy trained on 1000 problems and
    SFT-hard on 900, a difference between them could come from the amount of data.
    """
    # Only these columns from `selected`: both tables have "answer", and merge would
    # rename the clash to answer_x / answer_y.
    sft = chosen.merge(selected[["id", "problem", "bin", "split"]], on="id")

    train = sft[sft["split"] == "train"]
    val = sft[sft["split"] != "train"]
    n_per_bin = int(train["bin"].value_counts().min())
    train = train.groupby("bin").sample(n=n_per_bin, random_state=seed)

    sft = pd.concat([train, val])
    sft["prompt"] = sft["problem"].map(build_prompt)
    return sft[SFT_COLUMNS].reset_index(drop=True)
