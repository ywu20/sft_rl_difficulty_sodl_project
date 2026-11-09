"""Problem selection, difficulty bins and splits.

Method and design choices are in README.md in this folder.
"""

import os

import numpy as np
import pandas as pd

# Difficulty bins by correct attempts out of 10, from the proposal.
BINS = ["never", "hard", "medium", "easy"]

# Problems found by reading to be unfair to grade (wrong labels, answers the grader
# can't match, missing diagrams), one row each with id, reason and note. Add rows
# as curation of the never-solved set finds them.
EXCLUDED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "excluded_problems.csv")


def is_excluded(problems):
    """Boolean mask over `problems` (columns "id" and "problem"): problems to drop.

    Two kinds, neither of which can be graded right or wrong fairly:
      - estimation questions ("Estimate ... An estimate of E will earn ... points"),
        which their contests score by closeness, so there is no exact answer;
      - problems listed by hand in excluded_problems.csv.

    Excluded problems are still scored, so the scoring order and saved chunks don't
    change; drop them before binning, splitting or evaluation.
    """
    estimation = (problems["problem"].str.contains(r"\bEstimate\b", regex=True)
                  & problems["problem"].str.contains("points", regex=False))
    listed = problems["id"].isin(pd.read_csv(EXCLUDED_PATH)["id"])
    return estimation | listed


def assign_bin(c):
    """Bin for `c` correct attempts out of 10: 0 never, 1-2 hard, 3-6 medium, 7-10 easy."""
    if c == 0:
        return "never"
    elif c <= 2:
        return "hard"
    elif c <= 6:
        return "medium"
    else:
        return "easy"


def load_problems(n, seed=0):
    """Return `n` randomly chosen DeepScaleR problems as columns id, problem, answer.

    `id` is "dsr_" plus the row number in the original dataset, assigned before
    any filtering so it always refers to the same row. Problems and answers are
    stripped; rows with an empty problem or answer are dropped (they can't be
    graded), as are exact duplicate problems, keeping the first.

    With a fixed seed the first rows don't depend on `n`, so load_problems(3000)
    starts with the same problems as load_problems(200).
    """
    from datasets import load_dataset

    df = load_dataset(
        "agentica-org/DeepScaleR-Preview-Dataset", split="train"
    ).to_pandas()

    rng = np.random.default_rng(seed)

    df["id"] = [f"dsr_{i:05d}" for i in df.index]

    df["problem"] = df["problem"].str.strip()
    df["answer"] = df["answer"].str.strip()
    df = df[(df["problem"] != "") & (df["answer"] != "")]

    df = df.drop_duplicates(subset="problem", keep="first")
    perm = rng.permutation(len(df))
    df = df.iloc[perm[:n]]
    df = df[["id", "problem", "answer"]].reset_index(drop=True)
    return df


def make_splits(problems, n_test=0, n_val=0, n_train=None, seed=0):
    """Label each problem (needs a "bin" column) test, val, train or leftover.

    Within each of easy, medium and hard, rows are shuffled and the first `n_test`
    become test, the next `n_val` val, the next `n_train` train (all the rest if
    `n_train` is None), and anything left over leftover. A short bin fills test
    first, then val. Never-solved rows are labeled "never": nothing trains on them.

    The same function serves both scorings:
      - base model, for SFT: make_splits(problems, n_test=100, n_val=100, n_train=1000)
      - RL, after re-scoring the RL candidates with the shared SFT checkpoint and
        binning by the new score: make_splits(rl_candidates, n_train=1000).
        RL uses the base-model test and val sets, so it takes none of its own.

    Use the same sizes in every bin; otherwise differences between runs could come
    from data quantity, not difficulty. Changing any size can move problems between
    splits, so fix them before training.

    Example: a bin of 1,300 rows with n_test=100, n_val=100, n_train=1000
    -> 100 test, 100 val, 1000 train, 100 leftover.
    """
    rng = np.random.default_rng(seed)
    splits = pd.Series("never", index=problems.index)

    for b in ["easy", "medium", "hard"]:
        rows = problems.index[problems["bin"] == b].to_numpy()
        rows = rows[rng.permutation(len(rows))]

        train_start = n_test + n_val
        train_end = len(rows) if n_train is None else train_start + n_train
        splits[rows[:n_test]] = "test"
        splits[rows[n_test:train_start]] = "val"
        splits[rows[train_start:train_end]] = "train"
        splits[rows[train_end:]] = "leftover"

    return splits
