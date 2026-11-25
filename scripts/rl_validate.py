"""Validate an RL run's checkpoints on the locked validation set (step 4).

Takes the same flags as scripts/rl.py, so it finds the same run folder, start model and validation set:

    python scripts/rl_validate.py --mix 1-2

Validates step 0 (the SFT checkpoint the run starts from), every regular checkpoint and, once the run
is finished, its final checkpoint (e.g. step 150), whichever aren't validated yet, each in its own process (vLLM doesn't release the GPU cleanly within one process).
Safe to rerun at any time: finished steps are skipped, and checkpoints still being written are
left for next time.

Per checkpoint: 8 answers per validation problem at temperature 0.6, top-p 0.95 (the evaluation
setting), up to 4,096 tokens, graded with src.grading. Outputs in {run_dir}/val/:
    step_XXXXX.parquet   every answer: id, n_correct (SFT score), sample, response, n_tokens, truncated, correct
    val.json             one row per (rollout step, bin): pass@1, pass@8, share cut off, mean tokens
"""

import argparse
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import pandas as pd  # noqa: E402

from src.rl.rl import VAL_BINS, checkpoint_steps, load_or_make_val_set  # noqa: E402


def rl_flags(argv):
    """Parse scripts/rl.py's flags (one source of truth for run folder, model and validation file)."""
    spec = importlib.util.spec_from_file_location("rl_train_script", os.path.join(HERE, "rl.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_args(argv)


def pending(run_dir, start_model, save_every, updates_per_step):
    """[(rollout_step, model_path)] still to validate: step 0, each complete regular checkpoint, and
    the final checkpoint of a finished run.

    Regular = every save_every rollout steps. Off-grid checkpoints are usually the stop-before-the-time-
    limit saves, which are deleted once a regular one exists, so they're skipped. The one exception is
    the last checkpoint of a finished run (DONE exists): e.g. step 150 when checkpoints come every 20.
    """
    complete = {g: p for g, p in sorted(checkpoint_steps(run_dir).items())
                if os.path.exists(os.path.join(p, "trainer_state.json"))}  # written last
    final = max(complete) if complete and os.path.exists(os.path.join(run_dir, "DONE")) else None
    targets = [(0, start_model)]
    for gstep, path in complete.items():
        if gstep % (save_every * updates_per_step) == 0 or gstep == final:
            targets.append((gstep // updates_per_step, path))
    done = {int(m.group(1)) for f in glob.glob(os.path.join(run_dir, "val", "step_*.parquet"))
            if (m := re.search(r"step_(\d+)\.parquet$", f))}
    return [(s, p) for s, p in targets if s not in done]


def share_step0(run_dir, val_file, key):
    """Step 0 is the same SFT model on the same problems for every run from that model: validate it once.

    The first run's step-0 answers are saved next to the validation file ({val_file}_step0.parquet, with
    the model and sampling settings in a .json beside it). Other runs copy them instead of sampling again,
    but only if the model and settings match. Returns what it did, for the log.
    """
    import shutil

    mine = os.path.join(run_dir, "val", "step_00000.parquet")
    shared = val_file[: -len(".parquet")] + "_step0.parquet" if val_file.endswith(".parquet") else val_file + "_step0"
    meta = shared + ".json"
    if not os.path.exists(mine) and os.path.exists(shared) and os.path.exists(meta):
        with open(meta) as f:
            if json.load(f) == key:
                shutil.copyfile(shared, mine)
                return f"step 0 copied from {shared}"
            return f"step 0 not copied: {meta} has other settings"
    if os.path.exists(mine) and not os.path.exists(shared):
        shutil.copyfile(mine, shared)
        with open(meta, "w") as f:
            json.dump(key, f, indent=2)
        return f"step 0 saved for other runs: {shared}"
    return None


def validate_one(model_path, step, val, out_path, k, temperature, top_p, max_tokens, seed):
    """Sample, grade and save one checkpoint's answers."""
    from src.generate import generate, load_model
    from src.grading import grade_many
    from src.prompt import STOP_STRINGS, build_prompt

    llm = load_model(model_path, max_tokens=max_tokens, seed=seed)
    prompts = [build_prompt(p) for p in val["problem"]]
    samples = generate(llm, prompts, k=k, temperature=temperature, top_p=top_p,
                       max_tokens=max_tokens, stop=STOP_STRINGS, seed=seed)
    rows = []
    for (_, prob), outs in zip(val.iterrows(), samples):
        for j, s in enumerate(outs):
            rows.append({"step": step, "id": prob["id"], "n_correct": int(prob["n_correct"]), "sample": j,
                         "answer": str(prob["answer"]), "response": s.text, "n_tokens": s.n_tokens,
                         "truncated": s.truncated})
    df = pd.DataFrame(rows)
    df["correct"] = grade_many(list(zip(df["response"], df["answer"])))
    tmp = out_path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)  # a crash never leaves a half-written step behind


def bin_of(score):
    for name, scores in VAL_BINS.items():
        if score in scores:
            return name
    return str(score)


def summarize(run_dir):
    """val.json and a printed table: pass@1 and pass@8 per bin at each validated step."""
    files = sorted(glob.glob(os.path.join(run_dir, "val", "step_*.parquet")))
    if not files:
        return []
    df = pd.concat([pd.read_parquet(f, columns=["step", "id", "n_correct", "n_tokens", "truncated", "correct"])
                    for f in files])
    df["bin"] = df["n_correct"].map(bin_of)
    per_problem = df.groupby(["step", "bin", "id"]).agg(p1=("correct", "mean"), any=("correct", "max"),
                                                        cut=("truncated", "mean"), tokens=("n_tokens", "mean"))
    summary = per_problem.groupby(["step", "bin"]).agg(
        pass_at_1=("p1", "mean"), pass_at_8=("any", "mean"), cut_off=("cut", "mean"),
        mean_tokens=("tokens", "mean"), problems=("p1", "size")).reset_index()
    overall = per_problem.groupby("step").agg(
        pass_at_1=("p1", "mean"), pass_at_8=("any", "mean"), cut_off=("cut", "mean"),
        mean_tokens=("tokens", "mean"), problems=("p1", "size")).reset_index().assign(bin="all")
    summary = pd.concat([summary, overall]).sort_values(["step", "bin"]).round(4)
    rows = summary.to_dict("records")
    with open(os.path.join(run_dir, "val", "val.json"), "w") as f:
        json.dump(rows, f, indent=2)
    table = summary.pivot(index="step", columns="bin", values="pass_at_1")
    print("pass@1 by bin (rows: rollout step)")
    print(table.to_string())
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=8, help="answers per problem")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--one", nargs=2, metavar=("MODEL", "STEP"), help=argparse.SUPPRESS)  # internal: one checkpoint
    ours, rest = ap.parse_known_args()
    args = rl_flags(rest)

    problems = pd.read_parquet(os.path.join(args.rescore_dir, "problems.parquet"))
    val = load_or_make_val_set(problems, args.val_file, seed=args.seed)
    os.makedirs(os.path.join(args.run_dir, "val"), exist_ok=True)

    if ours.one:
        model, step = ours.one[0], int(ours.one[1])
        out = os.path.join(args.run_dir, "val", f"step_{step:05d}.parquet")
        validate_one(model, step, val, out, ours.k, ours.temperature, ours.top_p, args.max_tokens, args.seed)
        return

    key = {"start_model": args.start_model, "k": ours.k, "temperature": ours.temperature, "top_p": ours.top_p,
           "max_tokens": args.max_tokens, "seed": args.seed}
    note = share_step0(args.run_dir, args.val_file, key)
    if note:
        print(note)
    todo = pending(args.run_dir, args.start_model, args.save_every, args.updates_per_step)
    print(f"{args.run_dir}: {len(val)} validation problems; to validate: {[s for s, _ in todo] or 'nothing'}")
    for step, model in todo:
        print(f"--- rollout step {step}: {model}", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", model, str(step),
               "--k", str(ours.k), "--temperature", str(ours.temperature), "--top-p", str(ours.top_p), *rest]
        if subprocess.run(cmd).returncode != 0:
            print(f"step {step} failed; continuing with the rest", flush=True)
    note = share_step0(args.run_dir, args.val_file, key)  # the first run saves its new step 0 for the others
    if note:
        print(note)
    summarize(args.run_dir)


if __name__ == "__main__":
    main()
