"""Tests for scripts/eval_pass_k.py, offline (no GPU, vLLM or internet).

    python tests/test_eval_script.py

load_model, generate and grade_many are replaced by fakes, and the problems come
from a small made-up problems.parquet.
"""

import importlib.util
import json
import os
import sys
import tempfile
import traceback
import types

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

try:  # the script imports src/grading.py, which needs math-verify; this test never grades for real
    import math_verify  # noqa: F401
except ImportError:
    sys.modules["math_verify"] = types.SimpleNamespace(parse=None, verify=None)


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_script", os.path.join(ROOT, "scripts", "eval_pass_k.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
NEVER = script.read_never_ids()


def _fake_problems(path):
    rows = []
    for level in ["easy", "medium", "hard"]:
        for i in range(3):
            rows.append({"id": f"{level}_{i}", "problem": f"{level} problem {i}", "answer": str(i),
                         "n_correct": 5, "bin": level, "split": "test"})
        rows.append({"id": f"{level}_train", "problem": "x", "answer": "0", "n_correct": 5,
                     "bin": level, "split": "train"})  # must not be picked
    for pid in NEVER:
        rows.append({"id": pid, "problem": f"never {pid}", "answer": "1", "n_correct": 0,
                     "bin": "never", "split": "never"})
    rows.append({"id": "never_other", "problem": "x", "answer": "1", "n_correct": 0,
                 "bin": "never", "split": "never"})  # not in the curated list: must not be picked
    pd.DataFrame(rows).to_parquet(path, index=False)


class _Calls:
    loads = 0
    levels = []


def _fake_generate(llm, prompts, k, **kw):
    # sample s of problem i is correct when (i + s) is even; every sample has 100 tokens
    _Calls.levels.append(len(prompts))
    return [[types.SimpleNamespace(text=f"ok {(i + s) % 2 == 0}", n_tokens=100, truncated=(s == 0))
             for s in range(k)] for i in range(len(prompts))]


def _fake_load_model(*args, **kwargs):
    _Calls.loads += 1
    return "llm"


def _install_fakes():
    script.load_model = _fake_load_model
    script.generate = _fake_generate
    script.grade_many = lambda pairs, processes=None: [r.endswith("True") for r, _ in pairs]


def check_problem_selection():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "problems.parquet")
        _fake_problems(path)
        p = script.load_test_problems(path, script.LEVELS)
        counts = p["level"].value_counts().to_dict()
        assert counts == {"easy": 3, "medium": 3, "hard": 3, "never": 200}, f"level counts {counts}"
        assert not p["id"].str.endswith("_train").any(), "train problems must not be evaluated"
        assert "never_other" not in set(p["id"]), "only the curated never problems"
        assert list(p.loc[p["level"] == "never", "id"]) == NEVER, "never problems in the file's order"


def check_run_and_summary():
    _install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        probs = os.path.join(tmp, "problems.parquet")
        _fake_problems(probs)
        argv = ["--name", "m", "--model", "some/model", "--k", "4", "--problems", probs, "--out-dir", tmp,
                "--problem-set", "step1"]
        _Calls.loads, _Calls.levels = 0, []
        script.main(argv)
        out = os.path.join(tmp, "m")
        assert _Calls.loads == 1, "the model should load once for all levels"
        easy = pd.read_parquet(os.path.join(out, "easy.parquet"))
        assert len(easy) == 3 * 4 and set(easy.columns) >= {"id", "sample", "response", "n_tokens", "truncated", "correct"}
        s = pd.read_csv(os.path.join(out, "summary.csv"), index_col="level")
        assert abs(s.loc["easy", "pass_at_1"] - 0.5) < 1e-9, "half the samples are correct"
        assert s.loc["easy", "pass_at_4"] == 1.0, "every problem has a correct sample among 4"
        assert abs(s.loc["easy", "frac_truncated"] - 0.25) < 1e-9, "sample 0 of each problem is cut off"
        assert list(s.index) == ["easy", "medium", "hard", "never"]

        # A rerun skips every saved level and loads no model.
        _Calls.loads = 0
        script.main(argv)
        assert _Calls.loads == 0, "a rerun with all levels saved should not load the model"

        # A rerun with other settings into the same folder stops.
        try:
            script.main(argv[:5] + ["8"] + argv[6:])  # --k 8
        except SystemExit:
            pass
        else:
            raise AssertionError("a rerun with a different --k into the same folder should stop")
        assert json.load(open(os.path.join(out, "settings.json")))["k"] == 4


def _fake_test_set(folder):
    rows = [{"id": f"{b}_{i}", "problem": f"{b} {i}", "answer": str(i), "n_correct": n, "mean_tokens": 100.0,
             "frac_truncated": 0.0, "bin": b, "split": "test"}
            for b, n in [("never", 0), ("hard", 1), ("medium", 4), ("easy", 9)] for i in range(5)]
    rows += [{"id": f"extra_{i}", "problem": "x", "answer": "1", "n_correct": 0, "mean_tokens": 100.0,
              "frac_truncated": 0.0, "bin": "never", "split": "leftover"} for i in range(7)]
    rows += [{"id": "hard_left", "problem": "x", "answer": "1", "n_correct": 2, "mean_tokens": 100.0,
              "frac_truncated": 0.0, "bin": "hard", "split": "leftover"}]  # must never be picked
    path = os.path.join(folder, "problems.parquet")
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def check_final_selection():
    with tempfile.TemporaryDirectory() as tmp:
        path = _fake_test_set(tmp)
        p = script.load_final_problems(path)
        assert p["level"].value_counts().to_dict() == {"easy": 5, "medium": 5, "hard": 5, "never": 5}
        assert not p["id"].str.contains("extra|left").any(), "only the test split by default"
        e = script.load_final_problems(path, ["never_leftover"])
        assert sorted(e["id"]) == [f"extra_{i}" for i in range(7)], "never_leftover = never problems not in test"
        assert (e["n_correct"] == 0).all()
        args = script.parse_args(["--name", "m", "--model", "x"])
        assert args.problem_set == "final" and args.levels == script.FINAL_LEVELS
        try:
            script.parse_args(["--name", "m", "--model", "x", "--problem-set", "step1", "--levels", "never_leftover"])
        except SystemExit:
            pass
        else:
            raise AssertionError("never_leftover is not a level of the step-1 set")


def check_final_chunks_and_resume():
    _install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "ts")
        os.makedirs(folder)
        path = _fake_test_set(folder)
        argv = ["--name", "m", "--model", "some/model", "--k", "4", "--problems", path, "--out-dir", tmp,
                "--chunk", "2", "--levels", "never"]
        _Calls.loads, _Calls.levels = 0, []
        script.main(argv)
        out = os.path.join(tmp, "m")
        assert _Calls.levels == [2, 2, 1], f"5 problems in chunks of 2: {_Calls.levels}"
        assert len(os.listdir(os.path.join(out, "never_parts"))) == 3
        assert len(pd.read_parquet(os.path.join(out, "never.parquet"))) == 5 * 4

        # Stopped mid-level: the level file and one chunk are missing; a rerun redoes only that chunk.
        os.remove(os.path.join(out, "never.parquet"))
        os.remove(os.path.join(out, "never_parts", "part_0001.parquet"))
        _Calls.loads, _Calls.levels = 0, []
        script.main(argv)
        assert _Calls.levels == [2] and _Calls.loads == 1, f"only the missing chunk: {_Calls.levels}"
        u = pd.read_parquet(os.path.join(out, "never.parquet"))
        assert sorted(u["id"].unique()) == [f"never_{i}" for i in range(5)] and len(u) == 20

        s = json.load(open(os.path.join(out, "settings.json")))
        assert s["problem_set"] == "final"


if __name__ == "__main__":
    n_pass = 0
    checks = [("problem selection", check_problem_selection), ("run, summary, rerun", check_run_and_summary),
              ("final set selection", check_final_selection),
              ("final set chunks and resume", check_final_chunks_and_resume)]
    for name, fn in checks:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name} crashed:")
            traceback.print_exc()
    print(f"\n{n_pass}/{len(checks)} passing")
