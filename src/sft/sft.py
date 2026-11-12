"""SFT data: the teacher-solution files from step 2, in TRL's prompt-completion format.

TRL's SFTTrainer computes the loss on the completion only when the dataset has
"prompt" and "completion" columns, so the prompt (our build_prompt string) is masked
out without any custom code.
"""

import os

import pandas as pd
from datasets import Dataset

BINS = ["easy", "medium", "hard"]


def to_prompt_completion(df):
    """A Dataset with the two columns TRL expects: prompt (build_prompt string) and completion."""
    return Dataset.from_pandas(
        df[["prompt", "response"]].rename(columns={"response": "completion"}),
        preserve_index=False,
    )


def load_sft_splits(sft_dir, bin_name):
    """Train data for one bin, and validation data for every bin.

    Returns (train, evals): `train` is the bin's {bin}_train.parquet as a Dataset;
    `evals` maps each bin to its {bin}_val.parquet, so one run reports a validation
    loss on easy, medium and hard alike.
    """
    if bin_name not in BINS:
        raise ValueError(f"bin must be one of {BINS}, got {bin_name!r}")
    train = to_prompt_completion(pd.read_parquet(os.path.join(sft_dir, f"{bin_name}_train.parquet")))
    evals = {
        b: to_prompt_completion(pd.read_parquet(os.path.join(sft_dir, f"{b}_val.parquet")))
        for b in BINS
    }
    return train, evals
