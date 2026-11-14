"""Fine-tune Qwen3-1.7B-Base on one difficulty level's teacher solutions (step 3).

TRL's SFTTrainer on prompt-completion data, so the loss covers the teacher's answer
only. Each level is trained separately from the base model, with the same settings:

    python scripts/sft.py --bin easy      # likewise medium, hard

Before training, check_masking prints one prepared example and checks that the loss
covers only the answer and ends with <|im_end|>.

Outputs in --out-dir/{bin} (default output/sft/{bin}):
    final/                  the trained model and tokenizer (what evaluation and RL load)
    checkpoint-*/           per-epoch checkpoints (model only)
    log_history.json        training and validation losses, per bin
    val_loss.json           validation loss per epoch, per bin and averaged over the
                            three bins
    run_settings.json       the flags this run used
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
    ap.add_argument("--epochs", type=float, default=3)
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
    """The SFTConfig and SFTTrainer for one run.

    Settings beyond the command-line flags:
      - max_length = args.max_length: TRL's default (1,024) would cut long answers.
      - eos_token = "<|im_end|>": TRL appends it to every completion, so the model
        learns to stop. It ends an assistant turn in Qwen's chat format and is the
        first stop string at generation.
      - The model is loaded in bfloat16 (model_init_kwargs); TRL would otherwise
        load float32.
      - Cosine learning-rate schedule with warmup.
      - Evaluation and checkpoints once per epoch. Checkpoints hold the model only,
        no optimizer state: about 3.4 GB instead of 10 GB.
      - completion_only_loss=True: TRL's default for prompt-completion data, set
        explicitly so it's visible.

    `evals` is a dict of validation sets, so validation loss is logged per level
    (eval_easy_loss, eval_medium_loss, eval_hard_loss).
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
        eval_strategy="steps",  # validation loss on every bin...
        eval_steps=20,  # ...every 20 steps (60 steps = 1 epoch)
        save_strategy="steps",  # a checkpoint at the same steps
        save_steps=20,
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
    """Print one prepared training example and check which tokens count in the loss.

    Runs before training. Prints the decoded tokens outside the loss (the prompt) and
    the end of those inside it (the teacher's answer), then checks that:
      a. the loss tokens form one block at the end: prompt first, then answer;
      b. the last loss token is <|im_end|>, so the model learns to stop;
      c. the example is shorter than max_length, so nothing was cut off.

    TRL marks loss tokens in one of two ways, depending on its version: "labels"
    (-100 where a token doesn't count) or "completion_mask" (0 or 1). Both work.
    Tested in tests/test_sft_script.py.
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

    # Validation loss per epoch: each level and their mean. final/ is the model used.
    rows = mean_val_loss(trainer.state.log_history)
    if rows:
        with open(os.path.join(run_dir, "val_loss.json"), "w") as f:
            json.dump({"per_eval": rows}, f, indent=2)
        print("\nvalidation loss per epoch (mean = plain average of the three levels):")
        for r in rows:
            print(
                f"  epoch {r['epoch']:.2f}  step {r['step']:>5}  "
                + "  ".join(f"{b} {r[f'eval_{b}_loss']:.4f}" for b in BINS)
                + f"  mean {r['eval_mean_loss']:.4f}"
            )


if __name__ == "__main__":
    main()
