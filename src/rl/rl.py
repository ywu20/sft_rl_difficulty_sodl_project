"""RL (step 4): which problems GRPO trains and validates on, the reward, and run bookkeeping.

The problems come from re-scoring each SFT model (output/rescore_sft_{medium,hard}/problems.parquet):
10 tries per problem at temperature 1.0, top-p 1.0, so `n_correct` is "correct out of 10" on that SFT model.

A bin is given as a score mix:
    "1-2"           an equal share of each score: half 1s, half 2s
    "5-7"           a third each of 5, 6 and 7
    "1:300,2:700"   exact counts per score

Problems for each score are drawn with a fixed seed from that score's problems, sorted by id first, so the
draw doesn't depend on row order in the file.
"""

import glob
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd

from src.grading import grade_many
from src.prompt import build_prompt

# The validation set: 50 problems for every score 1-10, so every solved difficulty is covered:
# 500 problems. No never-solved (0) problems, matching SFT's validation, which has none either.
VAL_SCORES = list(range(1, 11))
VAL_PER_SCORE = 50
# Bins validation results are grouped by: step 1's difficulty cutoffs (hard 1-2, medium 3-6, easy 7-10),
# applied to the SFT model's scores. 100 / 200 / 200 problems. Regroup freely when plotting: every answer
# is saved with its problem's score.
VAL_BINS = {"1-2": [1, 2], "3-6": [3, 4, 5, 6], "7-10": [7, 8, 9, 10]}


# ---------------------------------------------------------------- choosing problems


def parse_mix(spec):
    """'1-2' -> {1: None, 2: None} (equal shares); '1:300,2:700' -> {1: 300, 2: 700}; '3' -> {3: None}."""
    spec = spec.replace(" ", "")
    if ":" in spec:
        mix = {}
        for part in spec.split(","):
            score, n = part.split(":")
            mix[int(score)] = int(n)
    else:
        lo, _, hi = spec.partition("-")
        lo, hi = int(lo), int(hi or lo)
        if hi < lo:
            raise ValueError(f"bad range {spec!r}")
        mix = {s: None for s in range(lo, hi + 1)}
    for s in mix:
        if not 0 <= s <= 10:
            raise ValueError(f"scores are 0-10, got {s} in {spec!r}")
    if any(n is None for n in mix.values()) and not all(n is None for n in mix.values()):
        raise ValueError(f"mix either a range or exact counts, not both: {spec!r}")
    return mix


def counts_for(mix, total):
    """Problems per score. Equal shares split `total`; any remainder goes to the lowest scores.

    Exact counts are returned as given (and must add up to `total` if `total` is set).
    """
    if all(n is None for n in mix.values()):
        if total is None:
            raise ValueError("an equal-share mix needs a total")
        scores = sorted(mix)
        per, extra = divmod(total, len(scores))
        return {s: per + (1 if i < extra else 0) for i, s in enumerate(scores)}
    if total is not None and sum(mix.values()) != total:
        raise ValueError(f"counts add up to {sum(mix.values())}, not {total}")
    return dict(mix)


def pick(problems, counts, seed=0, exclude=()):
    """`counts[s]` problems with n_correct == s for each score, leaving out ids in `exclude`.

    Each score is drawn on its own (seed + score), so changing one score's count never changes
    which problems another score gets. Raises if a score has too few problems.
    """
    exclude = set(exclude)
    parts = []
    for s, n in sorted(counts.items()):
        pool = problems[(problems["n_correct"] == s) & ~problems["id"].isin(exclude)]
        pool = pool.sort_values("id")
        if len(pool) < n:
            raise ValueError(f"score {s}: want {n} problems, only {len(pool)} available")
        parts.append(pool.sample(n=n, random_state=seed + s))
    return pd.concat(parts, ignore_index=True)


def make_val_set(problems, scores=VAL_SCORES, per_score=VAL_PER_SCORE, seed=0):
    """The validation problems: `per_score` of each score."""
    return pick(problems, {s: per_score for s in scores}, seed=seed)


def load_or_make_val_set(problems, path, seed=0):
    """The validation set at `path`; made and saved on first use, then never redrawn.

    Locked: later runs (and a larger re-scoring) reuse the same problems. Delete the file only
    if you mean to change the validation set for every run.
    """
    if os.path.exists(path):
        val = pd.read_parquet(path)
        missing = set(val["id"]) - set(problems["id"])
        if missing:
            raise ValueError(f"{len(missing)} validation ids are not in the scored problems (wrong rescore dir?)")
        return val
    val = make_val_set(problems, seed=seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Write then rename: a training job and a validation job may make it at the same moment. The draw
    # is deterministic, so both write the same file, and neither can read a half-written one.
    tmp = f"{path}.{os.getpid()}.tmp"
    val.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return val


def to_grpo_rows(df):
    """Rows for TRL's GRPOTrainer: `prompt` (the build_prompt string) plus columns the reward needs."""
    return pd.DataFrame({
        "prompt": [build_prompt(p) for p in df["problem"]],
        "answer": df["answer"].astype(str).tolist(),
        "id": df["id"].tolist(),
        "n_correct": df["n_correct"].astype(int).tolist(),
    })


# ---------------------------------------------------------------- reward


def make_reward(rollout_dir, max_completion_length, eos_ids, processes=8, kind="correct", p=0.5, seed=0):
    """The GRPO reward: 1.0 if the answer is correct (src.grading.is_correct), else 0.0.

    An answer cut off at max_completion_length gets 0 even if a \\boxed{} appears in it, so the
    model is never paid for running out of tokens.

    kind="random" (the random-reward control): every answer that was not cut off gets 1.0 with
    probability p, else 0.0, whatever it says. Cut-off answers still get 0, so the length pressure
    from the cap is the same as in a real run and only the link to correctness is removed. The
    draws are seeded by (seed, rollout step), so a resumed job gives the same rewards for a step.
    Answers are still graded, and the true result is saved as `correct_text`.

    Also saves every rollout (problem id, answer, reward, length, cut off) to
    {rollout_dir}/step_XXXXX.parquet, one file per rollout step, for per-problem analysis.
    The function keeps the last batch in `reward.last` for the first-batch check.
    """
    os.makedirs(rollout_dir, exist_ok=True)
    eos_ids = set(eos_ids)

    def correctness(prompts, completions, completion_ids, answer, id, n_correct, trainer_state=None, **kwargs):
        lengths = [len(ids) for ids in completion_ids]
        cut_off = [n >= max_completion_length and (not ids or ids[-1] not in eos_ids)
                   for n, ids in zip(lengths, completion_ids)]
        correct = grade_many(list(zip(completions, answer)), processes=processes)

        global_step = trainer_state.global_step if trainer_state is not None else -1
        # Rollout step k (counting from 1) is generated after 2(k-1) optimizer steps; checkpoint-40 = rollout step 20.
        rollout_step = global_step // 2 + 1 if global_step >= 0 else 0
        if kind == "random":
            draws = np.random.default_rng([seed, rollout_step]).random(len(completions)) < p
            rewards = [0.0 if c else float(d) for d, c in zip(draws, cut_off)]
        else:
            rewards = [0.0 if c else float(ok) for ok, c in zip(correct, cut_off)]
        rows = pd.DataFrame({
            "rollout_step": rollout_step,
            "global_step": global_step,
            "id": id,
            "n_correct": n_correct,
            "sample": list(range(len(completions))),
            "response": completions,
            "reward": rewards,
            "correct_text": correct,  # is_correct on the text, before the cut-off rule
            "n_tokens": lengths,
            "cut_off": cut_off,
        })
        rows.to_parquet(os.path.join(rollout_dir, f"step_{rollout_step:05d}.parquet"), index=False)
        correctness.last = {"completions": completions, "answer": answer, "rewards": rewards,
                            "completion_ids": completion_ids, "cut_off": cut_off}
        return rewards

    correctness.last = None
    correctness.kind = kind
    return correctness


# ---------------------------------------------------------------- checkpoints


def checkpoint_steps(run_dir):
    """{global_step: path} of the checkpoint-* folders in run_dir."""
    out = {}
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(path))
        if m and os.path.isdir(path):
            out[int(m.group(1))] = path
    return out


def latest_resumable(run_dir):
    """The newest complete checkpoint that still has its optimizer state, or None.

    Complete = trainer_state.json exists: the Trainer writes it last, so a job killed while saving
    (cancelled, preempted, node failure) leaves a checkpoint without it, which can't be resumed from.
    Older checkpoints keep their optimizer state until a newer save completes, so one is still there.
    """
    for step, path in sorted(checkpoint_steps(run_dir).items(), reverse=True):
        if all(os.path.exists(os.path.join(path, f)) for f in ("optimizer.pt", "trainer_state.json")):
            return path
    return None


def prune_checkpoints(run_dir, save_steps):
    """Keep disk use down after each save.

    - Every checkpoint but the newest loses optimizer.pt (it's only needed to resume).
    - Checkpoints saved off the regular schedule (when a job stops before its time limit) are deleted
      once a newer one exists: they were only there to resume from.
    Regular checkpoints keep their float32 weights for validation and the weight analysis.
    """
    steps = sorted(checkpoint_steps(run_dir).items())
    if not steps:
        return
    newest = steps[-1][0]
    for step, path in steps[:-1]:
        if step % save_steps != 0:
            shutil.rmtree(path, ignore_errors=True)
            continue
        opt = os.path.join(path, "optimizer.pt")
        if os.path.exists(opt):
            os.remove(opt)


# ---------------------------------------------------------------- callbacks (imported lazily: no transformers on a laptop)


def make_callbacks(run_dir, save_steps, stop_after_hours, progress_path):
    """Trainer callbacks: prune checkpoints, stop cleanly before the job's time limit, write progress.txt."""
    from transformers import TrainerCallback

    class PruneCheckpoints(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            prune_checkpoints(run_dir, save_steps)

    class StopBeforeTimeLimit(TrainerCallback):
        """Save and stop when the next rollout step might not finish before the job ends.

        Only stops on an even global step, the end of a rollout step (2 optimizer steps per rollout).
        """

        def __init__(self):
            self.start = time.time()
            self.first_step = None

        def on_step_end(self, args, state, control, **kwargs):
            if self.first_step is None:
                self.first_step = (state.global_step, time.time())
                return
            if state.global_step % 2 != 0 or stop_after_hours is None:
                return
            done = state.global_step - self.first_step[0]
            per_step = (time.time() - self.first_step[1]) / max(done, 1)
            elapsed = time.time() - self.start
            # one more rollout step = 2 optimizer steps; keep a 1.5x margin
            if elapsed + 1.5 * 2 * per_step > stop_after_hours * 3600:
                print(f"[time] {elapsed / 3600:.2f} h used; saving at step {state.global_step} and stopping")
                control.should_save = True
                control.should_training_stop = True

    class Progress(TrainerCallback):
        """One line per rollout step in progress.txt: the numbers to look at on a check-in."""

        COLS = [("reward", "reward", "{:.3f}"), ("frac_reward_zero_std", "zero_adv", "{:.2f}"),
                ("completions/clipped_ratio", "cut_off", "{:.2f}"),
                ("completions/mean_length", "len", "{:.0f}"), ("entropy", "entropy", "{:.3f}"),
                ("clip_ratio/region_mean", "clip", "{:.4f}"), ("grad_norm", "grad", "{:.3f}"),
                ("learning_rate", "lr", "{:.1e}")]

        def __init__(self):
            self.last = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            import torch

            if not logs or "reward" not in logs:
                return
            now = time.time()
            minutes = (now - self.last[1]) / 60 / max((state.global_step - self.last[0]) / 2, 1) if self.last else float("nan")
            self.last = (state.global_step, now)
            new = not os.path.exists(progress_path)
            with open(progress_path, "a") as f:
                if new:
                    f.write("rollout_step " + " ".join(name for _, name, _ in self.COLS) + " min_per_step peak_gb\n")
                vals = [fmt.format(logs[k]) if k in logs else "-" for k, _, fmt in self.COLS]
                peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                f.write(f"{(state.global_step + 1) // 2} " + " ".join(vals) + f" {minutes:.1f} {peak:.1f}\n")

    return [PruneCheckpoints(), StopBeforeTimeLimit(), Progress()]


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
