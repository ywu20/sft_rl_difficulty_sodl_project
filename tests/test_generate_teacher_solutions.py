"""Tests for src/generate_teacher_solutions/generate_teacher_solutions.py, on small made-up data (no GPU or internet).

    python tests/test_generate_teacher_solutions.py
"""

import os
import sys
import traceback

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.generate_teacher_solutions import generate_teacher_solutions as teacher  # noqa: E402
from src.prompt import build_prompt  # noqa: E402


def check_teacher_prompt():
    p = teacher.teacher_prompt("What is 1+1?")
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "teacher prompt should end with the empty think block"


def _responses():
    rows = [
        # a: two usable attempts (0 and 2); 1 is wrong
        ("a", 0, "long answer \\boxed{1}", True, False),
        ("a", 1, "wrong \\boxed{2}", False, False),
        ("a", 2, "short \\boxed{1}", True, False),
        # b: correct but cut off, and correct but thinking: nothing usable
        ("b", 0, "cut off", True, True),
        ("b", 1, "<think>hmm</think> \\boxed{3}", True, False),
        # c: one usable attempt
        ("c", 0, "wrong", False, False),
        ("c", 1, "right \\boxed{5}", True, False),
    ]
    return pd.DataFrame(rows, columns=["id", "sample", "response", "correct", "truncated"])


def check_generate_solutions():
    responses = _responses()
    got = teacher.generate_solutions(responses)
    assert isinstance(got, pd.DataFrame), "should return a pandas DataFrame"
    assert sorted(got["id"]) == ["a", "c"], f"picked ids {sorted(got['id'])}, expected a and c (b has no usable attempt)"
    assert list(got.columns) == list(responses.columns), "keep all the columns of responses"
    assert list(got.index) == list(range(len(got))), "index should be 0..n-1"
    picks = got.set_index("id")["sample"]
    assert picks["a"] == 0, f"a's usable attempts are samples 0 and 2; picked {picks['a']}, expected the lowest, 0"
    assert picks["c"] == 1, "c's only usable attempt is sample 1"
    assert got["correct"].all() and not got["truncated"].any(), "every pick should be correct and not truncated"
    backwards = teacher.generate_solutions(responses.iloc[::-1]).set_index("id")["sample"]
    assert backwards["a"] == 0, "pick the lowest sample number, whatever order the rows come in (sort first)"


def check_keep_rates():
    selected = pd.DataFrame({
        "id": ["e1", "e2", "e3", "e4", "h1", "h2", "h3", "h4", "m1", "m2"],
        "bin": ["easy", "easy", "easy", "easy", "hard", "hard", "hard", "hard", "medium", "medium"],
        "split": ["train", "train", "val", "val", "train", "train", "train", "val", "train", "val"],
    })
    chosen = pd.DataFrame({"id": ["e1", "e2", "e3", "e4", "h1", "m1", "m2"]})
    got = teacher.keep_rates(selected, chosen)
    assert isinstance(got, pd.DataFrame), "should return a pandas DataFrame"
    assert list(got.index) == ["easy", "medium", "hard"], f"rows are {list(got.index)}, expected easy, medium, hard"
    assert list(got.columns) == ["train", "val"], f"columns are {list(got.columns)}, expected train, val"
    want = {("easy", "train"): 1.0, ("easy", "val"): 1.0, ("medium", "train"): 1.0, ("medium", "val"): 1.0,
            ("hard", "train"): 1 / 3, ("hard", "val"): 0.0}
    for (b, s), w in want.items():
        assert abs(got.loc[b, s] - w) < 1e-9, f"keep rate for {b} {s} is {got.loc[b, s]}, expected {w:.3f}"


def check_build_sft():
    # train: easy 4, medium 3, hard 2 (the smallest); val: easy 1, hard 1
    sel_rows = ([("e%d" % i, "easy", "train") for i in range(4)] + [("m%d" % i, "medium", "train") for i in range(3)]
                + [("h%d" % i, "hard", "train") for i in range(4)] + [("ev", "easy", "val"), ("hv", "hard", "val")])
    selected = pd.DataFrame(sel_rows, columns=["id", "bin", "split"])
    selected["problem"] = "Problem " + selected["id"]
    selected["answer"] = "1"
    selected = selected[["id", "problem", "answer", "bin", "split"]]
    solved = [i for i in selected["id"] if i not in {"h2", "h3"}]          # two hard problems got no solution
    chosen = pd.DataFrame({"id": solved, "sample": 0, "response": ["sol " + i for i in solved],
                           "answer": "1", "n_tokens": 7, "truncated": False, "correct": True})

    got = teacher.build_sft(selected, chosen, seed=0)
    assert isinstance(got, pd.DataFrame), "should return a pandas DataFrame"
    assert list(got.columns) == teacher.SFT_COLUMNS, f"columns are {list(got.columns)}, expected {teacher.SFT_COLUMNS}"
    assert list(got.index) == list(range(len(got))), "index should be 0..n-1"
    counts = got.groupby(["bin", "split"]).size().to_dict()
    want = {("easy", "train"): 2, ("medium", "train"): 2, ("hard", "train"): 2, ("easy", "val"): 1, ("hard", "val"): 1}
    assert counts == want, f"counts are {counts}, expected 2 train per bin (hard's 2 solved) and val unchanged"
    row = got[got["id"] == "ev"].iloc[0]
    assert row["prompt"] == build_prompt("Problem ev"), "prompt should be build_prompt(problem), without the think block"
    assert row["response"] == "sol ev", "response should be the chosen attempt for that problem"
    assert teacher.build_sft(selected, chosen, seed=0).equals(got), "same seed should give the same rows"
    easy_sets = {tuple(sorted(teacher.build_sft(selected, chosen, seed=k).query("bin == 'easy' and split == 'train'")["id"]))
                 for k in range(20)}
    assert len(easy_sets) > 1, "the easy train rows kept should be random (they never changed over 20 seeds)"


if __name__ == "__main__":
    n_pass = 0
    checks = [("teacher_prompt", check_teacher_prompt), ("generate_solutions", check_generate_solutions),
              ("keep_rates", check_keep_rates), ("build_sft", check_build_sft)]
    for name, fn in checks:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except NotImplementedError:
            print(f"TODO  {name}")
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name} crashed:")
            traceback.print_exc()
    print(f"\n{n_pass}/{len(checks)} passing")
