"""SFT one difficulty level: Qwen3-1.7B-Base on that level's teacher solutions (step 2).

Standard TRL setup: SFTTrainer on a prompt-completion dataset, so the loss is on the
completion only. One run per level, all from the base model:

    python scripts/sft.py --bin easy      # then medium, hard

YOUR PARTS (the two things worth knowing well; the rest is done):
    build_trainer   the SFTConfig choices and the trainer
    check_masking   prove the loss is only on the teacher's answer, and that it ends
                    with the stop token

Outputs in --out-dir/{bin} (default output/sft/{bin}):
    final/                  the trained model and tokenizer (what evaluation and RL load)
    checkpoint-*/           per-epoch checkpoints (model only)
    log_history.json        training and validation losses, per bin
    val_loss.json           validation loss per epoch, per bin and averaged over the
                            three bins, and the checkpoint with the lowest average
    run_settings.json       the flags this run used

Before the three real runs: tune the learning rate on medium, choosing by validation
(see src/sft/README.md), then use the same settings for all three levels.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.sft.sft import BINS, load_sft_splits  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bin", required=True, choices=BINS, help="which level to train on"
    )
    ap.add_argument(
        "--sft-dir", default="output/sft_data", help="step 2's output folder"
    )
    ap.add_argument("--out-dir", default="output/sft")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    # Starting points from s1 (Muennighoff et al., 2025), the closest recipe: ~1k
    # distilled math traces, full fine-tune. Tune the learning rate on medium first.
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--batch-size", type=int, default=4, help="per device")
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="batch-size x grad-accum = 16 per step",
    )
    ap.add_argument("--warmup", type=float, default=0.05, help="share of steps")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument(
        "--max-length",
        type=int,
        default=5120,
        help="prompt (< 1,024 tokens) + teacher answer (<= 4,096); TRL's default of 1,024 would cut answers",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--report-to", default="none", help='"wandb" to log to Weights & Biases'
    )
    return ap.parse_args()


def build_trainer(args, train, evals, run_dir):
    """YOURS: the SFTConfig and the SFTTrainer for this run.

    Steps:
      1. SFTConfig from args. Settings that matter here, beyond the flags:
         - max_length = args.max_length. TRL's default (1,024) silently truncates.
         - eos_token = "<|im_end|>". TRL appends it to every completion. Our prompt
           format is Qwen's chat format, where an answer ends with <|im_end|>; it is
           also our first stop string. Without it the model never learns to stop.
         - Load the model in bfloat16 (model_init_kwargs), as s1 and Open-R1 do.
           TRL otherwise loads float32.
         - Learning-rate schedule: cosine with warmup.
         - Evaluate and save once per epoch; save the model only (no optimizer
           state: 3.4 GB instead of about 10 GB per checkpoint).
         - Keep the loss on the completion only. It is TRL's default for
           prompt-completion data; set it explicitly so a reader sees it.
      2. SFTTrainer(model=args.model, args=config, train_dataset=train, eval_dataset=evals).
         `evals` is a dict, so validation loss is logged per bin (eval_easy_loss, ...).
      3. Return the trainer.
    """
    # Imported here, not at the top, so the tests run on a laptop without trl.
    from trl import SFTConfig, SFTTrainer

    config = SFTConfig(
        output_dir=run_dir,
        # what the model sees
        max_length=args.max_length,  # TRL's default (1,024) would cut answers
        eos_token="<|im_end|>",  # appended to every completion: the model learns to stop
        completion_only_loss=True,  # loss on the teacher's answer only
        # precision
        model_init_kwargs={"dtype": "bfloat16"},  # TRL loads float32 otherwise
        bf16=True,
        # optimizer (s1 recipe)
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup,  # below 1 = share of all steps (Transformers v5)
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        # evaluate, save, log
        eval_strategy="epoch",  # validation loss on every bin, once per epoch
        save_strategy="epoch",
        save_only_model=True,  # no optimizer state: 3.4 GB per checkpoint, not ~10
        logging_steps=5,
        report_to=args.report_to,
        seed=args.seed,
    )
    return SFTTrainer(
        model=args.model,  # a name, so TRL loads it with model_init_kwargs
        args=config,
        train_dataset=train,
        eval_dataset=evals,  # a dict: eval_easy_loss, eval_medium_loss, eval_hard_loss
    )


def check_masking(trainer):
    """YOURS: print one prepared training example and show which tokens carry the loss.

    Run before training, and read the output once. It should show:
      - the prompt tokens excluded from the loss;
      - the teacher's answer included, ending with <|im_end|>;
      - the total length well under args.max_length (nothing cut off).

    Test: python tests/test_sft_script.py

    Steps:
      1. Take trainer.train_dataset[0]: one example after TRL's preparation. Print
         its keys first to see what TRL made. It holds "input_ids", plus which tokens
         count in the loss, in one of two forms depending on the TRL version:
         - "labels": the token id where the token counts, -100 where it doesn't
           (current TRL);
         - "completion_mask": 1 where the token counts, 0 where it doesn't (older).
         Handle both.
      2. From that, one True/False per token: "is this token in the loss?"
      3. Split input_ids into the tokens not in the loss and the tokens in the loss.
      4. Decode each with trainer.processing_class (the tokenizer). Print both with
         their token counts. For the answer, the last few hundred characters are enough.
      5. Assert three things, each with a message saying what went wrong:
         a. the tokens in the loss form one block at the end: no loss, then loss,
            never back again;
         b. the last token in the loss is <|im_end|> (look up its id with the
            tokenizer);
         c. the example is shorter than trainer.args.max_length.
    """
    example = trainer.train_dataset[0]
    print("prepared example keys:", list(example.keys()))
    ids = list(example["input_ids"])

    # 1-2. One True/False per token: does it count in the loss?
    if "labels" in example:
        in_loss = [label != -100 for label in example["labels"]]
    elif "completion_mask" in example:
        in_loss = [bool(m) for m in example["completion_mask"]]
    else:
        raise AssertionError(
            f"no 'labels' or 'completion_mask' in the prepared example (keys: {list(example.keys())})"
        )
    assert len(in_loss) == len(ids), "loss mask and input_ids have different lengths"

    # 3-4. Split and decode.
    tok = trainer.processing_class
    prompt_ids = [t for t, keep in zip(ids, in_loss) if not keep]
    answer_ids = [t for t, keep in zip(ids, in_loss) if keep]
    print(f"--- NOT in loss ({len(prompt_ids)} tokens) ---")
    print(tok.decode(prompt_ids))
    answer_text = tok.decode(answer_ids)
    print(f"--- IN loss ({len(answer_ids)} tokens), last 300 chars ---")
    print(answer_text[-300:])
    print(f"--- total {len(ids)} tokens, max_length {trainer.args.max_length} ---")

    # 5a. No loss, then loss, never back: once a True appears, no False follows.
    assert any(in_loss), "no token is in the loss"
    first = in_loss.index(True)
    assert all(in_loss[first:]), (
        "the loss tokens are not one block at the end: part of the prompt is in the "
        "loss, or part of the answer is masked out"
    )
    assert not any(in_loss[:first]), "loss on prompt tokens"
    # 5b. The model learns to stop.
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert answer_ids[-1] == im_end, (
        f"the answer ends with token {answer_ids[-1]}, not <|im_end|> ({im_end}): "
        "the model would not learn to stop (check eos_token in SFTConfig)"
    )
    # 5c. Nothing cut off.
    assert len(ids) < trainer.args.max_length, (
        f"example is {len(ids)} tokens, max_length is {trainer.args.max_length}: "
        "it was probably truncated"
    )
    print("masking OK")


def mean_val_loss(log_history, bins=BINS):
    """One row per evaluation: step, epoch, each level's validation loss, and their mean.

    The mean is a plain average of the three levels, so each level counts equally.
    Pooling all validation tokens instead would be mostly hard, whose answers are about
    2.7x as long as easy ones. Evaluations missing a level are skipped.
    """
    by_step = {}
    for entry in log_history:
        for b in bins:
            key = f"eval_{b}_loss"
            if key in entry:
                row = by_step.setdefault(
                    entry["step"], {"step": entry["step"], "epoch": entry.get("epoch")}
                )
                row[key] = entry[key]
    rows = []
    for step in sorted(by_step):
        row = by_step[step]
        if all(f"eval_{b}_loss" in row for b in bins):
            row["eval_mean_loss"] = sum(row[f"eval_{b}_loss"] for b in bins) / len(bins)
            rows.append(row)
    return rows


def best_checkpoint(rows):
    """The evaluation with the lowest mean validation loss, and its checkpoint folder.

    Evaluation and saving both happen once per epoch, so the evaluation at step S
    matches the folder checkpoint-S.
    """
    best = min(rows, key=lambda r: r["eval_mean_loss"])
    return best, f"checkpoint-{best['step']}"


def main():
    args = parse_args()
    run_dir = os.path.join(args.out_dir, args.bin)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_settings.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train, evals = load_sft_splits(args.sft_dir, args.bin)
    print(
        f"{args.bin}: {len(train)} training examples; validation "
        + ", ".join(f"{b} {len(d)}" for b, d in evals.items())
    )

    trainer = build_trainer(args, train, evals, run_dir)
    check_masking(trainer)
    trainer.train()

    final_dir = os.path.join(run_dir, "final")
    trainer.save_model(final_dir)
    trainer.processing_class.save_pretrained(final_dir)
    with open(os.path.join(run_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"saved {final_dir}")

    # Mean validation loss per epoch, and the checkpoint where it is lowest.
    rows = mean_val_loss(trainer.state.log_history)
    if rows:
        best, best_dir = best_checkpoint(rows)
        with open(os.path.join(run_dir, "val_loss.json"), "w") as f:
            json.dump({"per_eval": rows, "best_checkpoint": best_dir, "best": best}, f, indent=2)
        print("\nvalidation loss per epoch (mean = plain average of the three levels):")
        for r in rows:
            print(
                f"  epoch {r['epoch']:.2f}  step {r['step']:>5}  "
                + "  ".join(f"{b} {r[f'eval_{b}_loss']:.4f}" for b in BINS)
                + f"  mean {r['eval_mean_loss']:.4f}"
            )
        print(f"lowest mean validation loss: {best_dir} (epoch {best['epoch']:.2f})")


if __name__ == "__main__":
    main()
