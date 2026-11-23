"""Evaluate one model on the test problems: k samples per problem, pass@1 and pass@k.

Problems (the same for every model):
    easy, medium, hard   step 1's test split, 200 per level
    never                the 200 hand-checked never-solved problems in
                         src/evaluation/never_test_ids.txt

Sampling as in difficulty scoring: temperature 0.6, top-p 0.95, up to 4,096 tokens,
build_prompt from src/prompt.py, graded with src/grading.py. Seed 1, so the base
model's samples are fresh, not the seed-0 tries that sorted problems into levels.

Run (from the project folder):
    python scripts/eval_pass_k.py --name base --model Qwen/Qwen3-1.7B-Base
    python scripts/eval_pass_k.py --name sft_hard --model yuqing-wu/sodl-sft-hard --subfolder final

Outputs in --out-dir/{name} (default output/eval_pass{k}/{name}):
    {level}.parquet   one row per answer: id, level, sample, response, answer,
                      n_tokens, truncated, correct; saved per level, and a rerun
                      skips levels already saved
    summary.csv       per level: pass@1, pass@k, mean tokens, share cut off
    settings.json     model and sampling settings; a rerun with other settings stops

pass@1 is the share of correct answers; pass@k is the share of problems with at
least one correct answer among the k samples. With exactly k samples per problem,
no estimator is needed. For pass@j with j < k, use pass_at_k in
src/evaluation/pass_at_k.py on the saved answers.
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.generate import generate, load_model  # noqa: E402
from src.grading import grade_many  # noqa: E402
from src.prompt import STOP_STRINGS, build_prompt  # noqa: E402

LEVELS = ["easy", "medium", "hard", "never"]
NEVER_IDS_FILE = os.path.join(ROOT, "src", "evaluation", "never_test_ids.txt")
PROBLEMS_REPO = "yuqing-wu/sodl-difficulty-bins"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="folder name for this model, e.g. base, sft_hard")
    ap.add_argument("--model", required=True, help="Hugging Face repo or local folder")
    ap.add_argument("--subfolder", default=None, help='folder inside the repo, e.g. "final"')
    ap.add_argument("--k", type=int, default=4, help="samples per problem")
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1, help="1: fresh samples (step 1 used 0)")
    ap.add_argument("--problems", default=None,
                    help="problems.parquet from step 1; default: download it from Hugging Face")
    ap.add_argument("--out-dir", default=None, help="default output/eval_pass{k}")
    return ap.parse_args(argv)


def read_never_ids(path=NEVER_IDS_FILE):
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def load_test_problems(problems_path=None, levels=LEVELS):
    """The evaluation problems: columns id, problem, answer, level, n_correct (step 1)."""
    if problems_path is None:
        from huggingface_hub import hf_hub_download

        problems_path = hf_hub_download(PROBLEMS_REPO, "problems.parquet", repo_type="dataset")
    allp = pd.read_parquet(problems_path)
    parts = []
    for level in levels:
        if level == "never":
            ids = read_never_ids()
            pick = allp.set_index("id").loc[ids].reset_index()
            assert (pick["bin"] == "never").all(), "never_test_ids.txt holds problems that are not never-solved"
        else:
            pick = allp[(allp["bin"] == level) & (allp["split"] == "test")].sort_values("id")
        parts.append(pick.assign(level=level))
    out = pd.concat(parts, ignore_index=True)[["id", "problem", "answer", "level", "n_correct"]]
    assert out["id"].is_unique, "a problem appears in two levels"
    return out


def model_path(model, subfolder):
    """vLLM loads a repo or a local folder, not a folder inside a repo: download just that folder."""
    if subfolder is None:
        return model
    if os.path.isdir(model):
        return os.path.join(model, subfolder)
    from huggingface_hub import snapshot_download

    return os.path.join(snapshot_download(model, allow_patterns=[f"{subfolder}/*"]), subfolder)


def summarize(answers, k):
    """Per level: problems, pass@1, pass@k, mean tokens and share of answers cut off."""
    per_problem = answers.groupby(["level", "id"]).agg(acc=("correct", "mean"), any_correct=("correct", "max"))
    table = per_problem.groupby("level").agg(
        problems=("acc", "size"), pass_at_1=("acc", "mean"), **{f"pass_at_{k}": ("any_correct", "mean")}
    )
    table = table.join(answers.groupby("level").agg(
        mean_tokens=("n_tokens", "mean"), frac_truncated=("truncated", "mean")))
    order = [lvl for lvl in LEVELS if lvl in table.index]
    return table.reindex(order).round(4)


def main(argv=None):
    args = parse_args(argv)
    out_dir = os.path.join(args.out_dir or f"output/eval_pass{args.k}", args.name)
    os.makedirs(out_dir, exist_ok=True)

    settings = {"model": args.model, "subfolder": args.subfolder, "k": args.k,
                "temperature": args.temperature, "top_p": args.top_p,
                "max_tokens": args.max_tokens, "seed": args.seed}
    settings_path = os.path.join(out_dir, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path) as f:
            saved = json.load(f)
        if saved != settings:
            sys.exit(f"{out_dir} holds results for {saved}, not {settings}. Use another --name or --out-dir.")
    else:
        with open(settings_path, "w") as f:
            json.dump(settings, f, indent=2)

    problems = load_test_problems(args.problems, args.levels)
    print(problems["level"].value_counts().reindex(args.levels).to_string())

    llm = None
    for level in args.levels:
        path = os.path.join(out_dir, f"{level}.parquet")
        part = problems[problems["level"] == level]
        # Reuse a saved level only if it holds exactly this level's problems.
        if os.path.exists(path) and set(pd.read_parquet(path, columns=["id"])["id"]) == set(part["id"]):
            print(f"skip {level} (already done)")
            continue
        if llm is None:
            llm = load_model(model_path(args.model, args.subfolder), args.max_tokens, args.seed)

        t0 = time.time()
        samples = generate(llm, [build_prompt(p) for p in part["problem"]], k=args.k,
                           temperature=args.temperature, top_p=args.top_p,
                           max_tokens=args.max_tokens, stop=STOP_STRINGS, seed=args.seed)
        df = pd.DataFrame([
            {"id": pid, "level": level, "sample": i, "response": s.text, "answer": ans,
             "n_tokens": s.n_tokens, "truncated": s.truncated}
            for pid, ans, group in zip(part["id"], part["answer"], samples)
            for i, s in enumerate(group)
        ])
        df["correct"] = grade_many(list(zip(df["response"], df["answer"])), processes=os.cpu_count() or 2)
        df.to_parquet(path, index=False)
        print(f"{level}: pass@1 {df['correct'].mean():.3f}, cut off {df['truncated'].mean():.1%}, "
              f"{(time.time() - t0) / 60:.1f} min")

    answers = pd.concat([pd.read_parquet(os.path.join(out_dir, f"{lvl}.parquet")) for lvl in args.levels],
                        ignore_index=True)
    table = summarize(answers, args.k)
    table.to_csv(os.path.join(out_dir, "summary.csv"))
    print(f"\n{args.name}: {args.k} samples per problem")
    print(table.to_string())


if __name__ == "__main__":
    main()
