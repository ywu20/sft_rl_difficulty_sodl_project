"""Write the final test set: every problem of the evaluation block with a bin and a split column.

The evaluation block is problems 8,501-10,000 of the shuffled order, scored 10x by the base model
(output/eval_block). Same layout as yuqing-wu/sodl-difficulty-bins:
    bin     by base-model correct answers out of 10: never 0, hard 1-2, medium 3-6, easy 7-10
    split   test       200 per bin, picked at random (seed 0); evaluated at pass@256 (decided 2026-11-28)
            leftover   the rest (hard 139, medium 57, easy 53, never 451); the never leftovers are for a
                       smaller-k run on unsolved problems (k not decided)

    python scripts/make_test_set.py                    # writes output/test_set/
    python scripts/make_test_set.py --push             # and uploads to yuqing-wu/sodl-test-set (private)

Outputs in --out-dir:
    problems.parquet    all 1,500 block problems: id, problem, answer, n_correct, mean_tokens,
                        frac_truncated, bin, split
    responses.parquet   the base model's 10 labeling answers per problem (copied from the block)
    README.md           dataset card
"""

import argparse
import os
import shutil

import pandas as pd

BINS = {"never": [0], "hard": [1, 2], "medium": [3, 4, 5, 6], "easy": [7, 8, 9, 10]}
N_TEST = 200
REPO = "yuqing-wu/sodl-test-set"
COLUMNS = ["id", "problem", "answer", "n_correct", "mean_tokens", "frac_truncated", "bin", "split"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-dir", default="output/eval_block")
    ap.add_argument("--out-dir", default="output/test_set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--push", action="store_true")
    return ap.parse_args(argv)


def label(problems, seed):
    out = problems.copy()
    out["bin"] = None
    for b, scores in BINS.items():
        out.loc[out.n_correct.isin(scores), "bin"] = b
    out["split"] = "leftover"
    for b in BINS:
        pool = out[out["bin"] == b]
        if len(pool) < N_TEST:
            raise SystemExit(f"{b}: only {len(pool)} problems, need {N_TEST}")
        out.loc[pool.sample(N_TEST, random_state=seed).index, "split"] = "test"
    return out[COLUMNS]


CARD = """---
license: mit
---
# SoDL final test set

Math problems from DeepScaleR-Preview, positions 8,501-10,000 of the project's shuffled order (seed 0).
None are used for SFT data, RL data or step-1 binning. Same layout as `yuqing-wu/sodl-difficulty-bins`.

- `bin`: by Qwen3-1.7B-Base correct answers out of 10 (`n_correct`; T 0.6, top-p 0.95, 4,096 tokens, seed 0):
  never 0, hard 1-2, medium 3-6, easy 7-10
- `split`: `test` = {n_test} per bin picked at random (seed {seed}, `scripts/make_test_set.py`), evaluated at pass@256;
  `leftover` = the rest. The never leftovers are for a smaller-k run on unsolved problems.

| bin | problems | test | leftover |
|---|---|---|---|
{rows}

Evaluation sampling: T 0.6, top-p 0.95, 4,096 tokens, prompt from `src/prompt.py`; fresh samples (seed 1) for the base model.

- `problems.parquet`: all {n} problems (`id`, `problem`, `answer`, `n_correct`, `mean_tokens`, `frac_truncated`, `bin`, `split`)
- `responses.parquet`: the base model's 10 labeling answers per problem
"""


def main(argv=None):
    args = parse_args(argv)
    problems = pd.read_parquet(os.path.join(args.block_dir, "problems.parquet"))
    assert problems.id.is_unique and len(problems) == 1500
    out = label(problems, args.seed)

    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir)
    out.to_parquet(os.path.join(args.out_dir, "problems.parquet"), index=False)
    shutil.copyfile(os.path.join(args.block_dir, "responses.parquet"), os.path.join(args.out_dir, "responses.parquet"))

    table = out.groupby(["bin", "split"]).size().unstack(fill_value=0).reindex(list(BINS))
    rows = "\n".join(f"| {b} | {table.loc[b].sum()} | {table.loc[b, 'test']} | {table.loc[b, 'leftover']} |" for b in BINS)
    with open(os.path.join(args.out_dir, "README.md"), "w") as f:
        f.write(CARD.format(rows=rows, n_test=N_TEST, seed=args.seed, n=len(out)))
    print(table.to_string())
    print(f"wrote {args.out_dir}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        # delete_patterns removes files from an earlier layout that this folder no longer has
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=args.out_dir, delete_patterns=["*"],
                          commit_message=f"final test set: all block problems with bin and split (seed {args.seed})")
        print(f"uploaded to https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
