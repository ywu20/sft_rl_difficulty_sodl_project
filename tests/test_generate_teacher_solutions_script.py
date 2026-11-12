"""Tests for scripts/generate_teacher_solutions.py, with a fake vLLM (no GPU or internet).

    python tests/test_generate_teacher_solutions_script.py

Do src/generate_teacher_solutions/generate_teacher_solutions.py first: the main() test uses those functions.
"""

import importlib.util
import os
import sys
import tempfile
import traceback
import types

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.prompt import STOP_STRINGS, build_prompt  # noqa: E402


try:  # the script imports src/grading.py, which needs math-verify; the offline test never grades
    import math_verify  # noqa: F401
except ImportError:
    sys.modules["math_verify"] = types.SimpleNamespace(parse=None, verify=None)


def _load_script():
    path = os.path.join(ROOT, "scripts", "generate_teacher_solutions.py")
    spec = importlib.util.spec_from_file_location("generate_teacher_solutions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


# --- a fake vllm module ----------------------------------------------------------
# Records what your code passed in, and hands back objects shaped like vLLM's.

_last_llm = None


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeLLM:
    created_with = None

    def __init__(self, **kwargs):
        global _last_llm
        FakeLLM.created_with = kwargs
        self.calls = []
        _last_llm = self

    def generate(self, prompts, params):
        assert isinstance(prompts, list), "llm.generate should get a list of prompt strings"
        assert isinstance(params, FakeSamplingParams), "llm.generate's second argument should be a SamplingParams"
        self.calls.append((prompts, params))
        n = params.kwargs.get("n", 1)
        outputs = []
        for p in prompts:
            completions = [
                types.SimpleNamespace(
                    text=f"answer {j} to {p[-30:]!r}",
                    token_ids=list(range(5 + j)),                         # attempt j is 5 + j tokens long
                    finish_reason="length" if j == n - 1 else "stop",     # the last attempt is cut off
                )
                for j in range(n)
            ]
            outputs.append(types.SimpleNamespace(prompt=p, outputs=completions))
        return outputs


class fake_vllm:
    """Puts a fake vllm (and torch) in sys.modules for the duration of a `with` block."""

    def __enter__(self):
        self.real = {name: sys.modules.get(name) for name in ("vllm", "torch")}
        fake = types.ModuleType("vllm")
        fake.LLM = FakeLLM
        fake.SamplingParams = FakeSamplingParams
        sys.modules["vllm"] = fake
        # load_model asks torch which GPU it is on; pretend an A100 (compute capability 8.0).
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(get_device_capability=lambda: (8, 0))
        sys.modules["torch"] = fake_torch

    def __exit__(self, *exc):
        for name, real in self.real.items():
            if real is not None:
                sys.modules[name] = real
            else:
                del sys.modules[name]


# --- parse_args ------------------------------------------------------------------

def _parse(argv):
    saved = sys.argv
    sys.argv = ["generate_teacher_solutions.py"] + argv
    try:
        return script.parse_args()
    finally:
        sys.argv = saved


def check_parse_args():
    args = _parse(["--problems", "p.parquet"])
    want = {"problems": "p.parquet", "out_dir": "output/sft_data", "model": "Qwen/Qwen3-8B",
            "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 4096, "chunk": 500, "seed": 0}
    for name, value in want.items():
        assert hasattr(args, name), f"args has no {name}; flags with dashes are read with underscores (--out-dir -> args.out_dir)"
        got = getattr(args, name)
        assert got == value, f"default for {name} is {got!r}, expected {value!r}"
    args = _parse(["--problems", "p.parquet", "--chunk", "50", "--temperature", "1"])
    assert args.chunk == 50, "--chunk 50 should give the int 50; did you set type=int?"
    assert args.temperature == 1.0 and isinstance(args.temperature, float), "--temperature should be a float"
    try:
        _parse([])
    except SystemExit:
        pass
    else:
        raise AssertionError("--problems should be required: running without it should stop with an error")


# --- src/generate.py: top_k -----------------------------------------------------
# Not an exercise: checks that the shared generate() passes the teacher's top_k through,
# and leaves it out for the base-model runs.

def check_generate_top_k():
    from src.generate import generate
    with fake_vllm():
        llm = FakeLLM()
        generate(llm, ["p"], k=2, temperature=0.7, top_p=0.8, top_k=20, stop=STOP_STRINGS, seed=1)
        generate(llm, ["p"], k=2)
    assert llm.calls[0][1].kwargs.get("top_k") == 20, "generate(top_k=20) should pass top_k=20 to SamplingParams"
    assert "top_k" not in llm.calls[1][1].kwargs, "generate() without top_k should leave it out"


# --- main, offline ---------------------------------------------------------------
# Saved chunks already exist, so main() must skip generation entirely (the fake LLM
# refuses to load) and go straight to picking, equalizing and writing.

def _fake_problems():
    rows = []
    for b, n_train in [("easy", 6), ("medium", 5), ("hard", 7)]:
        for i in range(n_train + 2):                       # last 2 of each bin are val
            rows.append({"id": f"{b}{i}", "problem": f"{b} problem {i}", "answer": str(i),
                         "bin": b, "split": "train" if i < n_train else "val"})
    rows.append({"id": "t0", "problem": "a test problem", "answer": "0", "bin": "easy", "split": "test"})
    rows.append({"id": "n0", "problem": "never solved", "answer": "0", "bin": "never", "split": "never"})
    return pd.DataFrame(rows)


def _fake_attempt(problems_of_bin, a, never_right=("hard0", "hard1")):
    """Attempt a (sample number a) for each problem: right except for never_right ids."""
    rows = []
    for _, p in problems_of_bin.iterrows():
        i = int(p["answer"])
        correct = p["id"] not in never_right
        rows.append({"id": p["id"], "sample": a, "response": f"solution {a} of {p['id']} \\boxed{{{i}}}",
                     "answer": p["answer"], "n_tokens": 10 + a, "truncated": False, "correct": correct})
    return pd.DataFrame(rows)


def _write_attempts(problems, out_dir, last_attempt_for_hard01):
    """Attempt 0 for every selected problem; later attempts for hard0/hard1 only, up to last_attempt_for_hard01."""
    for b in ["easy", "medium", "hard"]:
        bin_dir = os.path.join(out_dir, "responses", b)
        os.makedirs(bin_dir)
        selected = problems[(problems["bin"] == b) & problems["split"].isin(["train", "val"])]
        _fake_attempt(selected, 0).to_parquet(os.path.join(bin_dir, "attempt0_chunk_0000.parquet"), index=False)
        if b == "hard":
            stuck = selected[selected["id"].isin(["hard0", "hard1"])]
            for a in range(1, last_attempt_for_hard01 + 1):
                _fake_attempt(stuck, a).to_parquet(os.path.join(bin_dir, f"attempt{a}_chunk_0000.parquet"), index=False)


def _run_main(argv):
    saved = sys.argv
    sys.argv = ["generate_teacher_solutions.py"] + argv
    try:
        script.main()
    finally:
        sys.argv = saved


def check_main_offline():
    problems = _fake_problems()
    with tempfile.TemporaryDirectory() as tmp:
        problems_path = os.path.join(tmp, "problems.parquet")
        problems.to_parquet(problems_path, index=False)
        out_dir = os.path.join(tmp, "sft_data")
        _write_attempts(problems, out_dir, last_attempt_for_hard01=script.MAX_ATTEMPTS - 1)   # every attempt already saved

        argv = ["--problems", problems_path, "--out-dir", out_dir, "--chunk", "1000"]
        with fake_vllm():
            FakeLLM.created_with = None
            _run_main(argv)
        assert FakeLLM.created_with is None, "main loaded the model although every attempt was already saved (or kept sampling problems that were solved)"

        assert os.path.exists(os.path.join(out_dir, "settings.json")), "main should write settings.json"
        assert os.path.exists(os.path.join(out_dir, "responses.parquet")), "main should write responses.parquet (every attempt, all bins)"
        all_attempts = pd.read_parquet(os.path.join(out_dir, "responses.parquet"))
        n_attempts = sum(len(pd.read_parquet(os.path.join(out_dir, "responses", b, f)))
                         for b in ["easy", "medium", "hard"] for f in os.listdir(os.path.join(out_dir, "responses", b)))
        assert len(all_attempts) == n_attempts, f"responses.parquet has {len(all_attempts)} rows, expected every attempt ({n_attempts})"

        files = sorted(f for f in os.listdir(out_dir) if f.endswith(".parquet") and f != "responses.parquet")
        want_files = sorted(f"{b}_{s}.parquet" for b in ["easy", "medium", "hard"] for s in ["train", "val"])
        assert files == want_files, f"main wrote {files}, expected {want_files}"

        out = {f[:-len(".parquet")]: pd.read_parquet(os.path.join(out_dir, f)) for f in files}
        for name, df in out.items():
            assert list(df.columns) == ["id", "bin", "split", "prompt", "response", "n_tokens"], \
                f"{name} has columns {list(df.columns)}, expected id, bin, split, prompt, response, n_tokens"
        sizes = {name: len(df) for name, df in out.items()}
        # hard: 7 train - 2 with no usable attempt = 5; medium has 5; so every train set is 5.
        want_sizes = {"easy_train": 5, "medium_train": 5, "hard_train": 5, "easy_val": 2, "medium_val": 2, "hard_val": 2}
        assert sizes == want_sizes, f"rows per file are {sizes}, expected {want_sizes}"
        assert not {"hard0", "hard1"} & set(out["hard_train"]["id"]), "problems with no usable attempt should be dropped"

        row = out["easy_val"].iloc[0]
        problem = problems.set_index("id").loc[row["id"], "problem"]
        assert row["prompt"] == build_prompt(problem), "prompt should be build_prompt(problem): the student's prompt, without the think block"
        assert row["response"].startswith("solution 0 of " + row["id"]), "response should be the chosen (correct) attempt for that problem"

        # Rerunning with different sampling settings into the same folder must stop.
        try:
            with fake_vllm():
                _run_main(argv + ["--temperature", "1.0"])
        except SystemExit:
            pass
        else:
            raise AssertionError("a rerun with a different --temperature into the same --out-dir should stop (settings.json guard)")


# --- main, generating the missing attempts -----------------------------------------
# Only attempt 0 is saved. hard0 and hard1 have no usable attempt, so main must sample
# just those two again, attempt after attempt, with a new seed each time, until MAX_ATTEMPTS.
# The fake teacher's answers are never right, so they stay unsolved and drop out.

def check_main_attempts():
    global _last_llm
    _last_llm = None
    problems = _fake_problems()
    with tempfile.TemporaryDirectory() as tmp:
        problems_path = os.path.join(tmp, "problems.parquet")
        problems.to_parquet(problems_path, index=False)
        out_dir = os.path.join(tmp, "sft_data")
        _write_attempts(problems, out_dir, last_attempt_for_hard01=0)

        with fake_vllm():
            _run_main(["--problems", problems_path, "--out-dir", out_dir, "--chunk", "1000", "--seed", "5"])
            llm_calls = _last_llm.calls if _last_llm else []

        n_new = script.MAX_ATTEMPTS - 1
        assert len(llm_calls) == n_new, f"llm.generate was called {len(llm_calls)} times, expected {n_new} (attempts 1..{n_new}, one chunk each)"
        for a, (prompts, params) in enumerate(llm_calls, start=1):
            assert len(prompts) == 2, f"attempt {a} sampled {len(prompts)} problems, expected only the 2 unsolved ones (hard0, hard1)"
            assert all(p.endswith("<think>\n\n</think>\n\n") for p in prompts), "sample with teacher_prompt (thinking off)"
            assert params.kwargs.get("n") == 1, f"attempt {a} asked for n={params.kwargs.get('n')}, expected 1"
            assert params.kwargs.get("seed") == 5 + a, f"attempt {a} used seed {params.kwargs.get('seed')}, expected seed + attempt = {5 + a}"

        last = pd.read_parquet(os.path.join(out_dir, "responses", "hard", f"attempt{n_new}_chunk_0000.parquet"))
        assert set(last["sample"]) == {n_new}, f"attempt {n_new}'s sample numbers are {sorted(set(last['sample']))}, expected {n_new} (sample = attempt number)"
        hard_train = pd.read_parquet(os.path.join(out_dir, "hard_train.parquet"))
        assert not {"hard0", "hard1"} & set(hard_train["id"]), "problems never solved within MAX_ATTEMPTS should be dropped"


if __name__ == "__main__":
    n_pass = 0
    checks = [("generate top_k", check_generate_top_k), ("parse_args", check_parse_args),
              ("main (offline)", check_main_offline),
              ("main (attempts)", check_main_attempts)]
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
