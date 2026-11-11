"""Tests for src/evaluation/pass_at_k.py (no GPU or internet).

    python tests/test_evaluation.py
"""

import math
import os
import sys
import traceback

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.evaluation import pass_at_k as pk  # noqa: E402


def close(a, b):
    return abs(a - b) < 1e-9


def check_pass_at_k():
    assert close(pk.pass_at_k(4, 1, 2), 0.5), f"pass_at_k(4, 1, 2) returned {pk.pass_at_k(4, 1, 2)}, expected 0.5"
    assert close(pk.pass_at_k(10, 0, 5), 0.0), "no correct attempts should give 0"
    assert close(pk.pass_at_k(10, 10, 5), 1.0), "all attempts correct should give 1"
    assert close(pk.pass_at_k(10, 8, 3), 1.0), "with n - c < k, every set of k attempts contains a correct one, so it should be 1"
    for c in range(11):
        assert close(pk.pass_at_k(10, c, 1), c / 10), f"pass@1 should equal c / n; pass_at_k(10, {c}, 1) returned {pk.pass_at_k(10, c, 1)}"

    want = 1 - math.comb(253, 128) / math.comb(256, 128)
    got = pk.pass_at_k(256, 3, 128)
    assert close(got, want), f"pass_at_k(256, 3, 128) returned {got}, expected {want:.6f}"

    curve = [pk.pass_at_k(256, 5, k) for k in [1, 2, 4, 8, 16, 32, 64, 128]]
    assert all(a <= b for a, b in zip(curve, curve[1:])), "pass@k should never go down as k grows"


def check_pass_at_k_curve():
    table = pd.DataFrame({
        "bin": ["easy", "easy", "hard", "hard"],
        "n": [4, 4, 4, 4],
        "n_correct": [4, 2, 1, 0],
    })
    curve = pk.pass_at_k_curve(table, [1, 2])
    assert isinstance(curve, pd.DataFrame), "should return a pandas DataFrame"
    assert set(curve.index) == {"easy", "hard"}, f"rows should be the bins, got {list(curve.index)}"
    assert list(curve.columns) == [1, 2], f"columns should be the ks, got {list(curve.columns)}"
    # easy: pass@1 = (1 + 0.5) / 2; pass@2 = (1 + (1 - 1/6)) / 2
    assert close(curve.loc["easy", 1], 0.75), f"easy pass@1 is {curve.loc['easy', 1]}, expected 0.75"
    assert close(curve.loc["easy", 2], (1 + 5 / 6) / 2), f"easy pass@2 is {curve.loc['easy', 2]}, expected {(1 + 5 / 6) / 2:.4f}"
    # hard: pass@1 = (0.25 + 0) / 2; pass@2 = (0.5 + 0) / 2
    assert close(curve.loc["hard", 1], 0.125), f"hard pass@1 is {curve.loc['hard', 1]}, expected 0.125"
    assert close(curve.loc["hard", 2], 0.25), f"hard pass@2 is {curve.loc['hard', 2]}, expected 0.25"


if __name__ == "__main__":
    n_pass = 0
    checks = [("pass_at_k", check_pass_at_k), ("pass_at_k_curve", check_pass_at_k_curve)]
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
