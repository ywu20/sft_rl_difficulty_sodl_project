"""Tests for the RL step's data choice, reward, checkpoint pruning and flags (no GPU, TRL or internet).

    python tests/test_rl.py
"""

import importlib.util
import os
import sys
import tempfile
import traceback

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.prompt import build_prompt  # noqa: E402
from src.rl import rl  # noqa: E402


def _problems(per_score=100):
    """per_score made-up problems for every score 0-10, ids shuffled so file order != id order."""
    rows = []
    for s in range(11):
        for i in range(per_score):
            rows.append({"id": f"dsr_{s:02d}{i:04d}", "problem": f"What is {s}+{i}?", "answer": str(s + i),
                         "n_correct": s})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_parse_mix():
    assert rl.parse_mix("1-2") == {1: None, 2: None}
    assert rl.parse_mix("5-7") == {5: None, 6: None, 7: None}
    assert rl.parse_mix("3") == {3: None}
    assert rl.parse_mix("1:300, 2:700") == {1: 300, 2: 700}
    for bad in ["2-1", "0-11", "1-2,3:4"]:
        try:
            rl.parse_mix(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


def check_counts_for():
    assert rl.counts_for(rl.parse_mix("1-2"), 1000) == {1: 500, 2: 500}
    assert rl.counts_for(rl.parse_mix("5-7"), 1000) == {5: 334, 6: 333, 7: 333}, "remainder goes to the lowest score"
    assert rl.counts_for(rl.parse_mix("1:300,2:700"), 1000) == {1: 300, 2: 700}
    try:
        rl.counts_for(rl.parse_mix("1:300,2:600"), 1000)
    except ValueError:
        pass
    else:
        raise AssertionError("exact counts that don't add up to the total should be rejected")


def check_pick():
    p = _problems()
    got = rl.pick(p, {1: 40, 2: 60}, seed=0)
    assert got["n_correct"].value_counts().to_dict() == {1: 40, 2: 60}
    assert got["id"].is_unique
    # same draw whatever the row order of the file
    again = rl.pick(p.sample(frac=1, random_state=7), {1: 40, 2: 60}, seed=0)
    assert set(got["id"]) == set(again["id"]), "the draw should not depend on row order"
    # each score drawn on its own: changing score 2's count leaves score 1's problems alone
    other = rl.pick(p, {1: 40, 2: 10}, seed=0)
    assert set(other[other.n_correct == 1]["id"]) == set(got[got.n_correct == 1]["id"])
    # exclusion and shortage
    excl = rl.pick(p, {1: 40}, seed=0, exclude=got["id"])
    assert not set(excl["id"]) & set(got["id"])
    try:
        rl.pick(p, {1: 101}, seed=0)
    except ValueError:
        pass
    else:
        raise AssertionError("asking for more problems than a score has should raise")


def check_val_set_locked():
    p = _problems()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "val", "sft_medium.parquet")
        v1 = rl.load_or_make_val_set(p, path)
        assert len(v1) == 500 and v1["n_correct"].value_counts().to_dict() == {s: 50 for s in range(1, 11)}
        # a bigger pool later (more problems scored) must not change the saved set
        bigger = pd.concat([p, _problems(200).assign(id=lambda d: d["id"] + "x")])
        v2 = rl.load_or_make_val_set(bigger, path)
        assert list(v1["id"]) == list(v2["id"]), "the validation set must be locked once saved"
        assert not [f for f in os.listdir(os.path.dirname(path)) if f.endswith(".tmp")], "temp file left behind"
        try:
            rl.load_or_make_val_set(_problems().assign(id=lambda d: d["id"] + "y"), path)
        except ValueError:
            pass
        else:
            raise AssertionError("a validation file from other problems should be rejected")


def check_to_grpo_rows():
    p = _problems(3)
    rows = rl.to_grpo_rows(p)
    assert list(rows.columns) == ["prompt", "answer", "id", "n_correct"]
    assert rows["prompt"][0] == build_prompt(p["problem"][0]), "prompts must come from prompt.py"


def check_reward():
    eos = [151643, 151645]
    with tempfile.TemporaryDirectory() as tmp:
        reward = rl.make_reward(os.path.join(tmp, "rollouts"), max_completion_length=5, eos_ids=eos, processes=2)

        class State:
            global_step = 4  # 2 rollout steps done -> this is rollout step 3

        completions = ["so \\boxed{3}", "so \\boxed{4}", "long \\boxed{3}", "so \\boxed{\\frac{6}{2}}"]
        ids = [[1, 2, 151643], [1, 2, 151645], [1, 2, 3, 4, 5], [1, 2, 3, 4, 151643]]
        r = reward(prompts=["p"] * 4, completions=completions, completion_ids=ids, answer=["3"] * 4,
                   id=["a"] * 4, n_correct=[1] * 4, trainer_state=State())
        assert r == [1.0, 0.0, 0.0, 1.0], f"rewards {r}: right, wrong, cut off (0 though correct), right"
        saved = pd.read_parquet(os.path.join(tmp, "rollouts", "step_00003.parquet"))
        assert len(saved) == 4 and saved["rollout_step"].iloc[0] == 3
        assert saved["cut_off"].tolist() == [False, False, True, False], "5 tokens ending in a stop token is not cut off"
        assert saved["correct_text"].tolist() == [True, False, True, True]


def check_random_reward():
    eos = [151643, 151645]
    with tempfile.TemporaryDirectory() as tmp:
        reward = rl.make_reward(os.path.join(tmp, "rollouts"), max_completion_length=5, eos_ids=eos, processes=2,
                                kind="random", p=0.5, seed=0)
        assert reward.kind == "random"

        class State:
            global_step = 4

        n = 400
        completions = ["so \\boxed{3}"] * n
        ids = [[1, 2, 151643]] * (n - 100) + [[1, 2, 3, 4, 5]] * 100  # the last 100 are cut off
        kw = dict(prompts=["p"] * n, completions=completions, completion_ids=ids, answer=["3"] * n,
                  id=["a"] * n, n_correct=[5] * n, trainer_state=State())
        r = reward(**kw)
        assert all(x == 0.0 for x in r[-100:]), "cut-off answers must get 0 under the random reward too"
        first = r[:-100]
        assert set(first) <= {0.0, 1.0} and 0.4 < sum(first) / len(first) < 0.6, \
            f"all answers are correct, yet about half should get 1: mean {sum(first) / len(first):.2f}"
        assert reward(**kw) == r, "the same rollout step must give the same draws (resumed jobs)"
        State.global_step = 6
        assert reward(**kw) != r, "a new rollout step must give new draws"
        saved = pd.read_parquet(os.path.join(tmp, "rollouts", "step_00004.parquet"))
        assert saved["correct_text"].all(), "the true correctness is still saved"


def check_random_flags():
    train = _load_script("rl")
    a = train.parse_args(["--mix", "5-7", "--reward", "random", "--tokenizer", "tok"])
    assert a.run_dir == os.path.join("output", "rl", "sft_medium_5-7_random"), a.run_dir
    assert (a.random_p, a.seed, a.val_file) == (0.5, 0, "output/rl_val/sft_medium.parquet")
    b = train.parse_args(["--mix", "5-7", "--tokenizer", "tok"])
    assert b.reward == "correct" and b.run_dir == os.path.join("output", "rl", "sft_medium_5-7")


def check_settings_from_older_runs():
    """A run started before --reward existed must resume with the new code (default reward)."""
    import json
    train = _load_script("rl")
    with tempfile.TemporaryDirectory() as run:
        a = train.parse_args(["--mix", "3-4", "--tokenizer", "tok", "--run-dir", run])
        old = {k: v for k, v in vars(a).items() if k not in ("reward", "random_p")}
        with open(os.path.join(run, "run_settings.json"), "w") as f:
            json.dump(old, f)
        train.check_settings(run, a)  # must not raise
        a.reward = "random"
        try:
            train.check_settings(run, a)
        except SystemExit:
            pass
        else:
            raise AssertionError("switching an existing run to the random reward should be refused")


def check_prune_checkpoints():
    with tempfile.TemporaryDirectory() as run:
        def make(step, opt=True, complete=True):
            d = os.path.join(run, f"checkpoint-{step}")
            os.makedirs(d)
            open(os.path.join(d, "model.safetensors"), "w").close()
            if opt:
                open(os.path.join(d, "optimizer.pt"), "w").close()
            if complete:
                open(os.path.join(d, "trainer_state.json"), "w").close()
        make(40)
        make(58)  # saved early because a job hit its time limit
        make(80)
        rl.prune_checkpoints(run, save_steps=40)
        left = sorted(os.listdir(run))
        assert left == ["checkpoint-40", "checkpoint-80"], f"off-schedule checkpoint should go: {left}"
        assert not os.path.exists(os.path.join(run, "checkpoint-40", "optimizer.pt")), "old optimizer state kept"
        assert os.path.exists(os.path.join(run, "checkpoint-40", "model.safetensors")), "weights must stay"
        assert rl.latest_resumable(run).endswith("checkpoint-80")
        # newest is off-schedule: it stays, with its optimizer, until a newer one exists
        make(98)
        rl.prune_checkpoints(run, save_steps=40)
        assert rl.latest_resumable(run).endswith("checkpoint-98")
        # a job killed while saving: optimizer.pt written, trainer_state.json (written last) not.
        # Pruning only runs after a save completes, so checkpoint-98 still has its optimizer state.
        make(120, complete=False)
        assert rl.latest_resumable(run).endswith("checkpoint-98"), "resumed from a half-written checkpoint"


def check_script_flags():
    train = _load_script("rl")
    a = train.parse_args(["--mix", "1-2", "--tokenizer", "tok"])
    assert a.run_dir == os.path.join("output", "rl", "sft_medium_1-2")
    assert (a.start_model, a.rescore_dir, a.val_file) == (
        "output/sft_v2/medium/checkpoint-120", "output/rescore_sft_medium", "output/rl_val/sft_medium.parquet")
    assert (a.steps, a.problems_per_step, a.rollouts, a.updates_per_step, a.lr) == (150, 64, 8, 2, 3e-6)
    # --sft hard switches every SFT-specific path, so a hard run can't pick up medium's files
    h = train.parse_args(["--sft", "hard", "--mix", "3-4", "--tokenizer", "tok"])
    assert (h.start_model, h.rescore_dir, h.val_file, h.run_dir) == (
        "output/sft_v2/hard/checkpoint-120", "output/rescore_sft_hard", "output/rl_val/sft_hard.parquet",
        os.path.join("output", "rl", "sft_hard_3-4"))
    # an explicit path still wins
    e = train.parse_args(["--sft", "hard", "--mix", "1-2", "--tokenizer", "tok", "--val-file", "v.parquet"])
    assert e.val_file == "v.parquet" and e.rescore_dir == "output/rescore_sft_hard"
    try:
        train.parse_args(["--mix", "1-2", "--tokenizer", "tok", "--micro-batch", "3"])
    except SystemExit:
        pass
    else:
        raise AssertionError("256 answers per update can't be split into passes of 3")


def check_settings_locked():
    train = _load_script("rl")
    with tempfile.TemporaryDirectory() as run:
        a = train.parse_args(["--mix", "1-2", "--tokenizer", "tok", "--run-dir", run])
        train.check_settings(run, a)
        a.stop_after_hours = 3.0  # allowed to differ between jobs
        train.check_settings(run, a)
        a.lr = 2e-6
        try:
            train.check_settings(run, a)
        except SystemExit:
            pass
        else:
            raise AssertionError("resuming with a different learning rate should be refused")


def check_validate_pending_and_summary():
    val = _load_script("rl_validate")
    with tempfile.TemporaryDirectory() as run:
        for step, complete in [(40, True), (58, True), (80, False)]:
            d = os.path.join(run, f"checkpoint-{step}")
            os.makedirs(d)
            if complete:
                open(os.path.join(d, "trainer_state.json"), "w").close()
        todo = val.pending(run, "start", save_every=20, updates_per_step=2)
        assert todo == [(0, "start"), (20, os.path.join(run, "checkpoint-40"))], \
            f"step 0 + complete regular checkpoints only: {todo}"
        os.makedirs(os.path.join(run, "val"))
        rows = []
        for step in [0, 20]:
            for pid, score, correct in [("a", 1, [1, 0]), ("b", 2, [0, 0]), ("c", 5, [1, 1])]:
                for j, c in enumerate(correct):
                    rows.append({"step": step, "id": pid, "n_correct": score, "sample": j, "n_tokens": 100,
                                 "truncated": False, "correct": bool(c)})
            pd.DataFrame([r for r in rows if r["step"] == step]).to_parquet(
                os.path.join(run, "val", f"step_{step:05d}.parquet"))
        assert [s for s, _ in val.pending(run, "start", 20, 2)] == [], "validated steps should be skipped"
        out = {(r["step"], r["bin"]): r for r in val.summarize(run)}
        assert out[(0, "1-2")]["pass_at_1"] == 0.25 and out[(0, "1-2")]["pass_at_8"] == 0.5
        assert out[(0, "3-6")]["pass_at_1"] == 1.0 and out[(0, "all")]["problems"] == 3

    # The final checkpoint of a finished run is validated even off the 20-step grid (step 150 = checkpoint-300).
    with tempfile.TemporaryDirectory() as run:
        for step in [280, 300]:
            os.makedirs(os.path.join(run, f"checkpoint-{step}"))
            open(os.path.join(run, f"checkpoint-{step}", "trainer_state.json"), "w").close()
        steps = [s for s, _ in val.pending(run, "start", 20, 2)]
        assert steps == [0, 140], f"before DONE, an off-grid checkpoint (a time-limit save) is skipped: {steps}"
        open(os.path.join(run, "DONE"), "w").close()
        steps = [s for s, _ in val.pending(run, "start", 20, 2)]
        assert steps == [0, 140, 150], f"after DONE, the final checkpoint is validated: {steps}"
        os.makedirs(os.path.join(run, "checkpoint-310"))  # incomplete: no trainer_state.json
        steps = [s for s, _ in val.pending(run, "start", 20, 2)]
        assert steps == [0, 140, 150], f"an incomplete checkpoint is never the final one: {steps}"


def check_share_step0():
    val = _load_script("rl_validate")
    key = {"start_model": "m", "k": 8, "temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "seed": 0}
    with tempfile.TemporaryDirectory() as d:
        vf = os.path.join(d, "sft_medium.parquet")
        run1, run2, run3 = (os.path.join(d, r) for r in ("run1", "run2", "run3"))
        for r in (run1, run2, run3):
            os.makedirs(os.path.join(r, "val"))
        assert val.share_step0(run1, vf, key) is None, "nothing to share yet"
        pd.DataFrame({"step": [0], "correct": [True]}).to_parquet(os.path.join(run1, "val", "step_00000.parquet"))
        assert "saved" in val.share_step0(run1, vf, key)
        assert "copied" in val.share_step0(run2, vf, key)
        assert os.path.exists(os.path.join(run2, "val", "step_00000.parquet"))
        other = dict(key, temperature=1.0)
        assert "not copied" in val.share_step0(run3, vf, other), "different settings must not reuse step 0"
        assert not os.path.exists(os.path.join(run3, "val", "step_00000.parquet"))


def check_first_batch_stop_token():
    """check_first_batch passes when the stop token is the last loss token, and fails when it's masked out."""
    import types

    import torch

    train = _load_script("rl")
    EOT, IM_END = 151643, 151645

    class Tok:
        def decode(self, ids):
            return "PROMPT"

        def convert_ids_to_tokens(self, i):
            return {EOT: "<|endoftext|>", IM_END: "<|im_end|>"}.get(i, "x")

    def run(mask_row0):
        reward = types.SimpleNamespace(last={
            "completions": ["\\boxed{3}", "\\boxed{4}", "x", "x"], "answer": ["3"] * 4,
            "rewards": [1.0, 0.0, 0.0, 0.0], "cut_off": [False, False, True, True]})
        trainer = types.SimpleNamespace(processing_class=Tok(), reward_funcs=[reward], num_generations=2,
                                        eos_token_ids=[EOT, IM_END], max_completion_length=4)
        out = {"prompt_ids": torch.tensor([[7, 8]] * 4), "prompt_mask": torch.ones(4, 2, dtype=torch.long),
               "completion_ids": torch.tensor([[5, EOT, EOT, EOT], [5, 6, IM_END, EOT], [5, 6, 7, 8], [5, 6, 7, 8]]),
               "completion_mask": torch.tensor([mask_row0, [1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]])}
        inputs = [{"prompt": "PROMPT", "id": pid} for pid in ["a", "a", "b", "b"]]
        train.check_first_batch(trainer, inputs, out, n_show=0)

    run([1, 1, 0, 0])  # stop token inside the loss: passes
    try:
        run([1, 0, 0, 0])  # 1-token answer whose stop token is outside the loss
    except AssertionError:
        pass
    else:
        raise AssertionError("a stop token outside the loss mask should fail the check")


if __name__ == "__main__":
    n_pass = 0
    checks = [
        ("parse_mix", check_parse_mix),
        ("counts_for", check_counts_for),
        ("pick", check_pick),
        ("val_set_locked", check_val_set_locked),
        ("to_grpo_rows", check_to_grpo_rows),
        ("reward", check_reward),
        ("random_reward", check_random_reward),
        ("random_flags", check_random_flags),
        ("settings_from_older_runs", check_settings_from_older_runs),
        ("prune_checkpoints", check_prune_checkpoints),
        ("script_flags", check_script_flags),
        ("share_step0", check_share_step0),
        ("settings_locked", check_settings_locked),
        ("validate_pending_and_summary", check_validate_pending_and_summary),
        ("first_batch_stop_token", check_first_batch_stop_token),
    ]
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
