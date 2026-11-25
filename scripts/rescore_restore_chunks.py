"""Rebuild responses/chunk_*.parquet from a merged responses.parquet, so a larger re-scoring resumes.

scripts/difficulty_bins.py skips a chunk only if responses/chunk_XXXX.parquet exists and holds exactly
that chunk's problems. The re-scorings on Hugging Face (yuqing-wu/sodl-rescore-sft-{medium,hard}) keep
only the merged responses.parquet, so without this step a run with a larger --n would redo every
problem (~12 GPU-h per SFT model for the first 14,000).

    python scripts/rescore_restore_chunks.py output/rescore_sft_medium

Needs responses.parquet and problems_raw.parquet (the problem order) in that folder. Writes only full
chunks that don't exist yet; checks each one has every problem's k answers. With a fixed seed, the first
rows of load_problems don't depend on --n, so these chunks match the larger run's first chunks.
"""

import argparse
import os

import pandas as pd


def restore(out_dir, chunk=500):
    """Write the missing full chunks; returns how many were written."""
    raw = pd.read_parquet(os.path.join(out_dir, "problems_raw.parquet"), columns=["id"])
    responses = pd.read_parquet(os.path.join(out_dir, "responses.parquet"))
    k = responses.groupby("id").size()
    if k.nunique() != 1:
        raise ValueError(f"answers per problem vary: {k.value_counts().to_dict()}")
    k = int(k.iloc[0])

    resp_dir = os.path.join(out_dir, "responses")
    os.makedirs(resp_dir, exist_ok=True)
    written = 0
    for start in range(0, len(raw), chunk):
        ids = raw["id"].iloc[start : start + chunk]
        if len(ids) < chunk:
            print(f"rows {start}-{start + len(ids)}: partial chunk, left for the new run")
            break
        path = os.path.join(resp_dir, f"chunk_{start // chunk:04d}.parquet")
        if os.path.exists(path):
            continue
        part = responses[responses["id"].isin(set(ids))]
        if len(part) != len(ids) * k:
            raise ValueError(f"{path}: {len(part)} answers, expected {len(ids)} x {k}")
        tmp = f"{path}.tmp"
        part.to_parquet(tmp, index=False)
        os.replace(tmp, path)  # a crash never leaves a half-written chunk
        written += 1
    print(f"{out_dir}: wrote {written} chunks ({k} answers per problem); "
          f"{len(os.listdir(resp_dir))} chunk files now")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--chunk", type=int, default=500, help="must match difficulty_bins.py --chunk")
    restore(ap.parse_args().out_dir, ap.parse_args().chunk)
