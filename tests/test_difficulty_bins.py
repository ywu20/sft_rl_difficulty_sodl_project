"""Tests for src/difficulty_bins/data.py, on small made-up data (no GPU or internet).

    python tests/test_difficulty_bins.py
"""

import os
import sys
import traceback
import types

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.difficulty_bins import data  # noqa: E402


def check_assign_bin():
    want = {0: "never", 1: "hard", 2: "hard", 3: "medium", 4: "medium", 6: "medium",
            7: "easy", 9: "easy", 10: "easy"}
    for c, w in want.items():
        got = data.assign_bin(c)
        assert got == w, f"assign_bin({c}) returned {got!r}, expected {w!r}"


def _fake_dataset():
    rows = [
        {"problem": " What is 1+1? ", "answer": "2", "solution": "..."},
        {"problem": "No answer here", "answer": "  ", "solution": "..."},   # empty answer: drop
        {"problem": "What is 2+2?", "answer": " 4 ", "solution": "..."},
        {"problem": "What is 1+1?", "answer": "2", "solution": "..."},     # duplicate of row 0: drop
        {"problem": "", "answer": "5", "solution": "..."},                 # empty problem: drop
    ] + [{"problem": f"Problem {i}", "answer": str(i), "solution": "..."} for i in range(5, 40)]

    class FakeDS:
        def to_pandas(self):
            return pd.DataFrame(rows)

    return FakeDS()


def check_load_problems():
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _fake_dataset()
    real = sys.modules.get("datasets")
    sys.modules["datasets"] = fake
    try:
        df = data.load_problems(10, seed=0)
        df_again = data.load_problems(10, seed=0)
        df_big = data.load_problems(20, seed=0)
        df_all = data.load_problems(1000, seed=0)
    finally:
        if real is not None:
            sys.modules["datasets"] = real
        else:
            del sys.modules["datasets"]

    assert isinstance(df, pd.DataFrame), "should return a pandas DataFrame"
    assert list(df.columns) == ["id", "problem", "answer"], f"columns are {list(df.columns)}, expected ['id', 'problem', 'answer']"
    assert len(df) == 10, f"asked for 10 problems, got {len(df)}"
    assert list(df.index) == list(range(10)), "index should be 0..n-1"
    assert df.equals(df_again), "same seed should give the same problems"
    assert df_big.head(10).equals(df), "load_problems(20) should start with the same 10 problems as load_problems(10)"
    assert len(df_all) == 37, f"there are 37 usable problems in the fake data (3 should be dropped), got {len(df_all)}"
    ids = set(df_all["id"])
    assert "dsr_00000" in ids and "dsr_00002" in ids, "ids should be dsr_ + original row number, 5 digits (row 2 -> dsr_00002)"
    assert not ({"dsr_00001", "dsr_00003", "dsr_00004"} & ids), "rows with empty answer/problem and duplicates should be dropped"
    row0 = df_all[df_all["id"] == "dsr_00000"].iloc[0]
    assert row0["problem"] == "What is 1+1?", "problems should be stripped of spaces at both ends"
    assert df_all[df_all["id"] == "dsr_00002"].iloc[0]["answer"] == "4", "answers should be stripped too"


def check_make_splits():
    bins = ["easy"] * 700 + ["medium"] * 300 + ["hard"] * 50 + ["never"] * 40
    problems = pd.DataFrame({"id": [f"p{i}" for i in range(len(bins))], "bin": bins})
    s = data.make_splits(problems, n_test=100, seed=0)
    assert isinstance(s, pd.Series), "should return a pandas Series"
    assert s.index.equals(problems.index), "the Series should have the same index as the problems"

    def counts(splits, b):
        return splits[problems["bin"] == b].value_counts().to_dict()

    assert counts(s, "easy") == {"test": 100, "train": 600}, f"easy (700 problems) split is {counts(s, 'easy')}, expected 100 test / 600 train"
    assert counts(s, "medium") == {"test": 100, "train": 200}, f"medium (300 problems) split is {counts(s, 'medium')}, expected 100 test / 200 train"
    assert counts(s, "hard") == {"test": 50}, f"hard (50 problems) split is {counts(s, 'hard')}, expected all 50 in test"
    assert counts(s, "never") == {"never": 40}, "never-solved problems should be labeled never"
    assert s.equals(data.make_splits(problems, n_test=100, seed=0)), "same seed should give the same splits"
    easy_test = problems.loc[(problems["bin"] == "easy") & (s == "test"), "id"]
    assert list(easy_test) != [f"p{i}" for i in range(100)], "the split should be random, not just the first rows"

    full = data.make_splits(problems, n_test=100, n_val=100, n_train=150, seed=0)
    assert counts(full, "easy") == {"test": 100, "val": 100, "train": 150, "leftover": 350}, f"easy split is {counts(full, 'easy')}, expected 100 test / 100 val / 150 train / 350 leftover"
    assert counts(full, "medium") == {"test": 100, "val": 100, "train": 100}, f"medium split is {counts(full, 'medium')}, expected 100 test / 100 val / 100 train"
    assert (full[s == "test"] == "test").all(), "adding val or capping train should not change which problems are test"

    rl = data.make_splits(problems, n_train=250, seed=0)  # the RL use: training problems only
    assert counts(rl, "easy") == {"train": 250, "leftover": 450}, f"RL split of easy is {counts(rl, 'easy')}, expected 250 train / 450 leftover"
    assert counts(rl, "hard") == {"train": 50}, f"RL split of hard is {counts(rl, 'hard')}, expected all 50 in train"


def check_excluded_problems():
    listed = pd.read_csv(data.EXCLUDED_PATH)
    assert list(listed.columns) == ["id", "reason", "note"], f"columns are {list(listed.columns)}, expected id, reason, note"
    assert listed["id"].str.fullmatch(r"dsr_\d{5}").all(), "every id should look like dsr_00042"
    assert listed["id"].is_unique, "an id is listed twice"
    reasons = {"wrong_label", "grader_miss", "unanswerable", "needs_diagram"}
    assert set(listed["reason"]) <= reasons, f"unknown reasons: {set(listed['reason']) - reasons}"
    assert listed["note"].notna().all(), "every excluded problem needs a note saying why"

    problems = pd.DataFrame({
        "id": [listed["id"].iloc[0], "dsr_99990", "dsr_99991", "dsr_99992"],
        "problem": ["a listed problem",
                    "Estimate N. An estimate of E will earn 20 points.",
                    "Estimate the area of the triangle.",  # no scoring rule: an ordinary question
                    "What is 2+2?"],
    })
    got = data.is_excluded(problems).tolist()
    assert got == [True, True, False, False], f"is_excluded gave {got}, expected [True, True, False, False]"

if __name__ == "__main__":
    n_pass = 0
    for name, fn in [("assign_bin", check_assign_bin), ("load_problems", check_load_problems), ("make_splits", check_make_splits),
                     ("excluded_problems", check_excluded_problems)]:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name} crashed:")
            traceback.print_exc()
    print(f"\n{n_pass}/4 passing")
