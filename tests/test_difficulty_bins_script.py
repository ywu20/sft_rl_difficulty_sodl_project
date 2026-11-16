"""Tests for scripts/difficulty_bins.py main(), offline (no GPU, internet or vLLM).

    python tests/test_difficulty_bins_script.py

Every chunk is saved in advance, so main() never loads a model: it only reads the
chunks, counts correct tries, and writes problems.parquet.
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

try:  # the script imports src/grading.py, which needs math-verify; this test never grades
    import math_verify  # noqa: F401
except ImportError:
    sys.modules["math_verify"] = types.SimpleNamespace(parse=None, verify=None)


def _load_script():
    path = os.path.join(ROOT, "scripts", "difficulty_bins.py")
    spec = importlib.util.spec_from_file_location("difficulty_bins_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()

ALL = pd.DataFrame({"id": [f"dsr_{i:05d}" for i in range(30)],
                    "problem": [f"problem {i}" for i in range(30)],
                    "answer": [str(i) for i in range(30)]})


def _fake_load_problems(n, seed=0, skip=0):
    return ALL.iloc[skip : skip + n].reset_index(drop=True)


def _write_chunks(out_dir, problems, chunk, k=10):
    """Saved tries for every problem: problem i of the selection gets (i % 11) correct of k."""
    resp_dir = os.path.join(out_dir, "responses")
    os.makedirs(resp_dir)
    for start in range(0, len(problems), chunk):
        part = problems.iloc[start : start + chunk]
        rows = [{"id": pid, "sample": s, "response": "x", "answer": ans, "n_tokens": 100,
                 "truncated": False, "correct": s < (int(ans) % 11)}
                for pid, ans in zip(part["id"], part["answer"]) for s in range(k)]
        pd.DataFrame(rows).to_parquet(os.path.join(resp_dir, f"chunk_{start // chunk:04d}.parquet"), index=False)


def _run_main(argv):
    saved_argv, saved_load = sys.argv, script.load_problems
    sys.argv = ["difficulty_bins.py"] + argv
    script.load_problems = _fake_load_problems
    script.load_model = lambda *a, **k: (_ for _ in ()).throw(AssertionError("main should not load a model: every chunk is saved"))
    try:
        script.main()
    finally:
        sys.argv, script.load_problems = saved_argv, saved_load


def check_skip_and_no_splits():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rescore")
        selection = _fake_load_problems(12, skip=10)
        _write_chunks(out, selection, chunk=5)
        _run_main(["--model", "some/checkpoint", "--temperature", "1.0", "--top-p", "1.0",
                   "--skip", "10", "--n", "12", "--no-splits", "--chunk", "5", "--out-dir", out])

        problems = pd.read_parquet(os.path.join(out, "problems.parquet"))
        assert list(problems["id"]) == list(selection["id"]), \
            "--skip 10 --n 12 should score problems 11-22 of the order, in that order"
        assert "bin" not in problems and "split" not in problems, "--no-splits should write no bin or split column"
        assert {"n_correct", "mean_tokens", "frac_truncated"} <= set(problems.columns), "n_correct and friends should be there"
        want = {pid: int(a) % 11 for pid, a in zip(selection["id"], selection["answer"])}
        assert dict(zip(problems["id"], problems["n_correct"])) == want, "n_correct should count correct tries per problem"
        assert os.path.exists(os.path.join(out, "problems.csv")), "problems.csv should be written too"

        settings = json.load(open(os.path.join(out, "settings.json")))
        assert settings.get("skip") == 10 and settings["model"] == "some/checkpoint" and settings["temperature"] == 1.0, \
            f"settings.json should record model, temperature and skip, got {settings}"
        summary = json.load(open(os.path.join(out, "summary.json")))
        assert "bin_by_split" not in summary and summary["n_problems"] == 12

        # A rerun into the same folder with a different --skip must stop: the saved chunks are other problems.
        try:
            _run_main(["--skip", "0", "--n", "12", "--no-splits", "--model", "some/checkpoint",
                       "--temperature", "1.0", "--top-p", "1.0", "--chunk", "5", "--out-dir", out])
        except SystemExit:
            pass
        else:
            raise AssertionError("a rerun with a different --skip into the same --out-dir should stop (settings.json guard)")


def check_default_settings_unchanged():
    """Without --skip, settings.json has no skip key, so step 1's existing folder still matches."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "base")
        selection = _fake_load_problems(6)
        _write_chunks(out, selection, chunk=500)
        _run_main(["--n", "6", "--no-splits", "--out-dir", out])
        settings = json.load(open(os.path.join(out, "settings.json")))
        assert "skip" not in settings, f"without --skip, settings.json should not mention skip, got {settings}"


if __name__ == "__main__":
    n_pass = 0
    checks = [("--skip and --no-splits", check_skip_and_no_splits),
              ("default settings unchanged", check_default_settings_unchanged)]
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
