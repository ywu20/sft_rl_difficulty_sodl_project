"""Tests for src/sft/sft.py, on small made-up files (no GPU or internet).

    python tests/test_sft.py
"""

import os
import sys
import tempfile
import traceback

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.sft import sft  # noqa: E402


def _write_sft_files(folder):
    # Each file: n rows labeled with its split, then 2 rows labeled "leftover" that must be skipped.
    for b, n_train in [("easy", 3), ("medium", 3), ("hard", 3)]:
        for split, n in [("train", n_train), ("val", 2)]:
            pd.DataFrame({
                "id": [f"{b}{split}{i}" for i in range(n + 2)],
                "bin": b,
                "split": [split] * n + ["leftover"] * 2,
                "prompt": [f"<|im_start|>user\n{b} problem {i}<|im_end|>\n<|im_start|>assistant\n" for i in range(n + 2)],
                "response": [f"{b} solution {i} \\boxed{{{i}}}" for i in range(n + 2)],
                "n_tokens": 10,
            }).to_parquet(os.path.join(folder, f"{b}_{split}.parquet"), index=False)


def check_load_sft_splits():
    with tempfile.TemporaryDirectory() as tmp:
        _write_sft_files(tmp)
        train, evals = sft.load_sft_splits(tmp, "medium")
    assert train.column_names == ["prompt", "completion"], f"train columns are {train.column_names}"
    assert len(train) == 3 and train[0]["completion"] == "medium solution 0 \\boxed{0}", \
        "train should be the bin's train-file rows labeled train (leftover rows skipped)"
    assert sorted(evals) == ["easy", "hard", "medium"], "validation should cover every bin"
    assert all(len(d) == 2 and d.column_names == ["prompt", "completion"] for d in evals.values())
    assert evals["hard"][1]["prompt"].endswith("<|im_start|>assistant\n"), "prompt should be kept exactly"
    try:
        sft.load_sft_splits(tmp, "never")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown bin should raise ValueError")


if __name__ == "__main__":
    n_pass = 0
    checks = [("load_sft_splits", check_load_sft_splits)]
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
