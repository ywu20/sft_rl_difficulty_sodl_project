"""GRPO on one difficulty bin, starting from an SFT checkpoint (step 4).

TRL's GRPOTrainer with vLLM on the same GPU (colocate mode). One rollout step = 64 problems x 8
answers = 512 answers, then 2 optimizer updates of 256 answers each. TRL counts optimizer updates,
so 200 rollout steps = 400 TRL steps, and checkpoint-40 is rollout step 20.

    python scripts/rl.py --mix 1-2                 # SFT-medium, problems scoring 1-2
    python scripts/rl.py --sft hard --mix 3-4      # SFT-hard, problems scoring 3-4
    python scripts/rl.py --mix 5-7 --reward random # random-reward control: reward 1 with p = 0.5, any answer

Resuming: rerun the same command. It continues from the newest checkpoint that has optimizer state.
Each job saves and stops by itself before --stop-after-hours, so a chain of 8-hour jobs runs the
whole pilot (scripts/rl_chain.sh). A finished run writes DONE and later jobs exit straight away.

Outputs in --run-dir:
    train.parquet           the training problems (locked on the first run)
    run_settings.json       the flags; a resumed job must use the same ones
    checkpoint-*/           every --save-every rollout steps, float32 weights; only the newest keeps optimizer.pt
    rollouts/step_*.parquet every answer of every rollout step: id, answer, reward, length, cut off
    progress.txt            one line per rollout step: reward, zero-advantage share, cut off, length, ...
    log_history.json        everything TRL logged
    DONE                    written when the last step is reached
The validation set (--val-file) is shared by every run from the same SFT model; scripts/rl_validate.py uses it.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pandas as pd  # noqa: E402

from src.rl.rl import (  # noqa: E402
    counts_for,
    latest_resumable,
    load_or_make_val_set,
    make_callbacks,
    make_reward,
    parse_mix,
    pick,
    to_grpo_rows,
    write_json,
)

STOP_TOKEN = "<|endoftext|>"  # what SFT taught the model to end with (see scripts/sft.py)
ALSO_STOP = "<|im_end|>"  # the chat end token; scoring and evaluation stop on it too (src/prompt.py)

# Flags that may differ between the jobs of one run; all others must match run_settings.json.
RUNTIME_FLAGS = {"stop_after_hours", "report_to"}
# Flags added after some runs started: a run_settings.json without them means these values.
ADDED_FLAGS = {"reward": "correct", "random_p": 0.5}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    # what to train
    ap.add_argument("--sft", default="medium", choices=["medium", "hard"],
                    help="the SFT model to start from; sets the four paths below unless they are given")
    ap.add_argument("--mix", required=True, help='score mix of the bin: "1-2" (equal shares) or "1:300,2:700"')
    ap.add_argument("--n-train", type=int, default=1000, help="training problems")
    ap.add_argument("--start-model", default=None, help="default: output/sft_v2/{sft}/checkpoint-120")
    ap.add_argument("--tokenizer", default=None,
                    help="default: --start-model if it has tokenizer files, else output/sft_v2/{sft}/final")
    ap.add_argument("--rescore-dir", default=None,
                    help="that SFT model's re-scoring (problems.parquet with n_correct); default: output/rescore_sft_{sft}")
    ap.add_argument("--val-file", default=None,
                    help="validation problems, made on first use (50 per score, scores 1-10), then locked; "
                         "default: output/rl_val/sft_{sft}.parquet")
    ap.add_argument("--run-dir", default=None,
                    help="default: output/rl/sft_{sft}_{mix} (with --reward random: ..._random)")
    ap.add_argument("--reward", default="correct", choices=["correct", "random"],
                    help="correct: 1 if the answer is right; random: the random-reward control, 1 with "
                         "probability --random-p whatever the answer (cut-off answers still get 0)")
    ap.add_argument("--random-p", type=float, default=0.5, help="with --reward random: chance of reward 1")
    # GRPO (see src/rl/README.md for sources)
    ap.add_argument("--steps", type=int, default=150, help="rollout steps")
    ap.add_argument("--problems-per-step", type=int, default=64)
    ap.add_argument("--rollouts", type=int, default=8, help="answers per problem")
    ap.add_argument("--updates-per-step", type=int, default=2, help="optimizer updates per rollout step")
    ap.add_argument("--micro-batch", type=int, default=2,
                    help="answers per forward/backward pass; memory only, the math doesn't change")
    ap.add_argument("--lr", type=float, default=3e-6,
                    help="3e-6: the 1e-6 pilot didn't move validation in 60 steps (src/rl/README.md)")
    ap.add_argument("--optim", default="adamw_bnb_8bit", choices=["adamw_bnb_8bit", "adamw_torch"],
                    help="8-bit AdamW states (float32 weights either way); adamw_torch = full float32 AdamW")
    ap.add_argument("--max-tokens", type=int, default=4096, help="answer length cap")
    ap.add_argument("--vllm-memory", type=float, default=0.5, help="share of GPU memory vLLM may use")
    ap.add_argument("--save-every", type=int, default=20, help="rollout steps between checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    # running
    ap.add_argument("--stop-after-hours", type=float, default=7.5,
                    help="save and stop before this; set below the job's --time")
    ap.add_argument("--report-to", default="none", help='"wandb" to log to Weights & Biases')
    args = ap.parse_args(argv)

    sft = args.sft
    if args.start_model is None:
        args.start_model = f"output/sft_v2/{sft}/checkpoint-120"
    if args.rescore_dir is None:
        args.rescore_dir = f"output/rescore_sft_{sft}"
    if args.val_file is None:
        args.val_file = f"output/rl_val/sft_{sft}.parquet"
    if args.run_dir is None:
        suffix = "_random" if args.reward == "random" else ""
        args.run_dir = os.path.join("output", "rl", f"sft_{sft}_{args.mix}{suffix}")
    if args.tokenizer is None:
        has_tok = os.path.exists(os.path.join(args.start_model, "tokenizer_config.json"))
        args.tokenizer = args.start_model if has_tok else f"output/sft_v2/{sft}/final"
    if (args.problems_per_step * args.rollouts) % args.updates_per_step:
        ap.error("answers per rollout step must split evenly into the updates")
    if ((args.problems_per_step * args.rollouts) // args.updates_per_step) % args.micro_batch:
        ap.error("answers per update must be a multiple of --micro-batch")
    return args


def check_settings(run_dir, args):
    """Save the flags on the first job; on later jobs refuse to continue with different ones."""
    path = os.path.join(run_dir, "run_settings.json")
    now = {k: v for k, v in vars(args).items()}
    if os.path.exists(path):
        with open(path) as f:
            before = json.load(f)
        diff = {k: (before.get(k, ADDED_FLAGS.get(k)), v) for k, v in now.items()
                if k not in RUNTIME_FLAGS and before.get(k, ADDED_FLAGS.get(k)) != v}
        if diff:
            raise SystemExit(f"settings differ from the run's first job (before, now): {diff}\n"
                             "Use a new --run-dir, or the original flags.")
    else:
        write_json(path, now)


def load_data(args):
    """(train, val) DataFrames. The training problems are drawn once and saved in the run folder."""
    problems = pd.read_parquet(os.path.join(args.rescore_dir, "problems.parquet"))
    val = load_or_make_val_set(problems, args.val_file, seed=args.seed)
    train_path = os.path.join(args.run_dir, "train.parquet")
    if os.path.exists(train_path):
        train = pd.read_parquet(train_path)
    else:
        counts = counts_for(parse_mix(args.mix), args.n_train)
        train = pick(problems, counts, seed=args.seed, exclude=val["id"])
        train.to_parquet(train_path, index=False)
    return train, val


def build_config(args, im_end_id):
    """The GRPOConfig. Every setting that matters is here, with where it comes from."""
    from trl import GRPOConfig

    answers_per_step = args.problems_per_step * args.rollouts  # 512
    answers_per_update = answers_per_step // args.updates_per_step  # 256
    return GRPOConfig(
        output_dir=args.run_dir,
        seed=args.seed,
        # --- batch: 64 problems x 8 answers generated at once, then 2 updates of 256 answers
        num_generations=args.rollouts,  # 8 per problem (e3, Dr. GRPO)
        generation_batch_size=answers_per_step,  # 512 answers per vLLM call
        per_device_train_batch_size=args.micro_batch,  # memory only
        gradient_accumulation_steps=answers_per_update // args.micro_batch,  # -> 256 answers per update
        num_iterations=1,  # each answer is used once
        max_steps=args.steps * args.updates_per_step,  # TRL counts updates: 200 rollout steps = 400
        shuffle_dataset=True,
        # --- loss: Dr. GRPO
        loss_type="dr_grpo",  # token sum / (batch x max length): no length bias (Liu et al., 2025)
        scale_rewards="none",  # advantages not divided by the group's std (Dr. GRPO)
        beta=0.0,  # no KL penalty, so no reference model in memory (DAPO, Dr. GRPO)
        epsilon=0.2,  # clip range; only acts on the 2nd update, whose answers are one update old
        epsilon_high=0.28,  # DAPO clip-higher
        mask_truncated_completions=False,  # cut-off answers stay in the loss with reward 0
        # --- optimizer
        learning_rate=args.lr,  # 3e-6 (1e-6, as in e3 / Dr. GRPO / DAPO, was too slow for 150 steps)
        lr_scheduler_type="constant",  # TRL's default decays linearly; we want constant
        warmup_steps=0,
        optim=args.optim,  # 8-bit AdamW states; weights stay float32
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.0,  # Dr. GRPO, ORZ
        max_grad_norm=1.0,
        # --- precision: float32 weights (loaded below), bf16 compute. At lr 1e-6 an update is
        # ~1/20,000 of a weight; bf16 weights (resolution ~1/256) would round every update away.
        bf16=True,
        gradient_checkpointing=True,
        disable_dropout=True,
        # --- sampling: the full policy (GRPO assumes it)
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_completion_length=args.max_tokens,  # 4,096, as in SFT data and evaluation
        generation_kwargs={"stop_token_ids": [im_end_id]},  # also stop on <|im_end|>, like scoring
        # --- vLLM on the same GPU; it sleeps (frees its memory) while the model trains
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_memory,
        vllm_enable_sleep_mode=True,
        vllm_max_model_length=1024 + args.max_tokens,  # prompts are under 1,024 tokens
        # --- saving and logging
        save_strategy="steps",
        save_steps=args.save_every * args.updates_per_step,  # every 20 rollout steps
        save_only_model=False,  # keep optimizer state so a job can resume; pruned on older checkpoints
        logging_steps=1,
        report_to=args.report_to,
        remove_unused_columns=False,  # the reward needs answer, id, n_correct
    )


def load_model(args, tok):
    """The SFT checkpoint in float32, with both stop tokens in its generation config."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.start_model, dtype=torch.float32)
    stop_ids = [tok.convert_tokens_to_ids(STOP_TOKEN), tok.convert_tokens_to_ids(ALSO_STOP)]
    model.generation_config.eos_token_id = stop_ids  # TRL reads this for masking and the cut-off count
    return model, stop_ids


def make_trainer_class():
    from trl import GRPOTrainer

    class CheckedGRPOTrainer(GRPOTrainer):
        """GRPOTrainer that runs check_first_batch on the first generated batch."""

        _checked = False

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            if not self._checked and self.model.training:
                self._checked = True
                check_first_batch(self, inputs, out)
            return out

    return CheckedGRPOTrainer


# ---------------------------------------------------------------- checks


def print_settings_check(trainer, args, train, val):
    """Before training: the settings as the trainer actually holds them. Fails on anything unexpected."""
    import torch

    a = trainer.args
    model = trainer.model
    dtypes = {str(p.dtype) for p in model.parameters()}
    tok = trainer.processing_class
    by_score = train["n_correct"].value_counts().sort_index().to_dict()
    overlap = len(set(train["id"]) & set(val["id"]))
    rows = [
        ("start model", args.start_model),
        ("tokenizer", args.tokenizer),
        ("weights dtype", ", ".join(sorted(dtypes))),
        ("train problems", f"{len(train)} by score {by_score}"),
        ("validation problems", f"{len(val)} by score {val['n_correct'].value_counts().sort_index().to_dict()}"),
        ("train/val overlap", overlap),
        ("answers per rollout step", f"{a.generation_batch_size} = {a.generation_batch_size // a.num_generations} problems x {a.num_generations}"),
        ("answers per update", f"{a.per_device_train_batch_size * a.gradient_accumulation_steps} "
                               f"({a.per_device_train_batch_size} per pass x {a.gradient_accumulation_steps})"),
        ("updates per rollout step", a.steps_per_generation // a.gradient_accumulation_steps),
        ("TRL steps (updates)", f"{a.max_steps} = {args.steps} rollout steps"),
        ("optimizer", f"{a.optim}, lr {a.learning_rate:g} {a.lr_scheduler_type}, warmup {a.warmup_steps}, "
                      f"wd {a.weight_decay}, betas ({a.adam_beta1}, {a.adam_beta2}), clip {a.max_grad_norm}"),
        ("loss", f"{a.loss_type}, scale_rewards {a.scale_rewards}, beta {a.beta}, eps {a.epsilon}/{a.epsilon_high}, "
                 f"mask cut-off {a.mask_truncated_completions}"),
        ("sampling", f"T {a.temperature}, top-p {a.top_p}, top-k {a.top_k}, max {a.max_completion_length} tokens"),
        ("reward", "correct answer = 1, cut off = 0" if args.reward == "correct"
                   else f"RANDOM: 1 with p = {args.random_p} whatever the answer, cut off = 0"),
        ("stop tokens", f"{[tok.convert_ids_to_tokens(i) for i in trainer.eos_token_ids]}"),
        ("checkpoints", f"every {a.save_steps} TRL steps = {args.save_every} rollout steps"),
        ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"),
    ]
    print("=" * 30 + " settings check " + "=" * 30)
    for k, v in rows:
        print(f"  {k:<26} {v}")
    print("=" * 76)

    problems = []
    if dtypes != {"torch.float32"}:
        problems.append(f"weights are {dtypes}, not float32")
    if overlap:
        problems.append(f"{overlap} problems in both train and validation")
    if a.lr_scheduler_type != "constant" and str(a.lr_scheduler_type) != "SchedulerType.CONSTANT":
        problems.append(f"lr schedule is {a.lr_scheduler_type}")
    if a.steps_per_generation != args.updates_per_step * a.gradient_accumulation_steps:
        problems.append("answers are not split into exactly --updates-per-step updates")
    if a.loss_type != "dr_grpo" or a.scale_rewards != "none" or a.beta != 0.0:
        problems.append("loss is not Dr. GRPO without KL")
    if problems:
        raise SystemExit("settings check FAILED:\n  " + "\n  ".join(problems))
    print("settings check OK")


def check_first_batch(trainer, inputs, out, n_show=2):
    """After the first generation: the prompt, the stop token in the loss, and the reward.

    a. The first prompt, decoded from the token ids vLLM saw, is exactly the dataset's build_prompt string.
    b. The batch holds whole groups: each problem's 8 answers are next to each other.
    c. Every answer that wasn't cut off ends with a stop token, and that token is inside the loss mask.
    d. The reward matches is_correct on the text (and 0 for cut-off answers).
    """
    from src.grading import is_correct

    tok = trainer.processing_class
    reward = trainer.reward_funcs[0]
    last = reward.last
    k = trainer.num_generations
    print("=" * 30 + " first-batch check " + "=" * 27)

    # a. prompt
    ids = out["prompt_ids"][0][out["prompt_mask"][0].bool()].tolist()
    decoded = tok.decode(ids)
    print("--- prompt 0 as the model saw it ---")
    print(decoded)
    assert decoded == inputs[0]["prompt"], "the tokenized prompt does not decode back to build_prompt"

    # b. groups
    pids = [x["id"] for x in inputs]
    assert all(len(set(pids[i:i + k])) == 1 for i in range(0, len(pids), k)), "answers of a problem are not grouped"
    print(f"--- {len(pids)} answers, {len(set(pids))} problems x {k} ---")

    # c. stop token inside the loss
    stops = set(trainer.eos_token_ids)
    lengths = out["completion_mask"].sum(1).tolist()
    ended_by = {"<|endoftext|>": 0, "<|im_end|>": 0, "cut off": 0}
    for row, n in enumerate(lengths):
        last_id = int(out["completion_ids"][row, n - 1]) if n else None
        if last_id in stops:
            ended_by[tok.convert_ids_to_tokens(last_id)] = ended_by.get(tok.convert_ids_to_tokens(last_id), 0) + 1
        else:
            ended_by["cut off"] += 1
            assert n >= trainer.max_completion_length, (
                f"answer {row} is {n} tokens, under the cap, but its last loss token ({last_id}) is not a stop "
                "token: the stop token is outside the loss mask")
    print(f"--- how answers ended: {ended_by} ---")

    # d. reward vs is_correct (random reward: 0 for cut-off answers, else 0 or 1)
    mismatches = 0
    for i in range(min(16, len(last["rewards"]))):
        if getattr(reward, "kind", "correct") == "random":
            ok = last["rewards"][i] == 0.0 if last["cut_off"][i] else last["rewards"][i] in (0.0, 1.0)
            mismatches += not ok
        else:
            expected = 0.0 if last["cut_off"][i] else float(is_correct(last["completions"][i], last["answer"][i]))
            mismatches += expected != last["rewards"][i]
    assert mismatches == 0, f"{mismatches} of 16 rewards break the reward rule ({getattr(reward, 'kind', 'correct')})"
    for i in range(n_show):
        print(f"--- answer {i}: reward {last['rewards'][i]}, {lengths[i]} tokens, reference {last['answer'][i]!r}; "
              "last 300 characters ---")
        print(last["completions"][i][-300:])
    rewards = pd.Series(last["rewards"])
    zero = (rewards.groupby(pd.Series(pids)).std() == 0).mean()
    print(f"--- batch: mean reward {rewards.mean():.3f}, cut off {ended_by['cut off'] / len(lengths):.2f}, "
          f"problems with all {k} answers scored the same {zero:.2f} ---")
    print("first-batch check OK")
    print("=" * 76)


# ---------------------------------------------------------------- main


def main():
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    if os.path.exists(os.path.join(args.run_dir, "DONE")):
        print(f"{args.run_dir} is finished (DONE exists); nothing to do")
        return
    check_settings(args.run_dir, args)

    from datasets import Dataset
    from transformers import AutoTokenizer

    train, val = load_data(args)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model, stop_ids = load_model(args, tok)
    config = build_config(args, im_end_id=stop_ids[1])
    reward = make_reward(os.path.join(args.run_dir, "rollouts"), args.max_tokens, stop_ids,
                         kind=args.reward, p=args.random_p, seed=args.seed)
    progress = os.path.join(args.run_dir, "progress.txt")
    trainer = make_trainer_class()(
        model=model,
        reward_funcs=reward,
        args=config,
        train_dataset=Dataset.from_pandas(to_grpo_rows(train), preserve_index=False),
        processing_class=tok,
        callbacks=make_callbacks(args.run_dir, config.save_steps,
                                 args.stop_after_hours, progress),
    )
    print_settings_check(trainer, args, train, val)

    resume = latest_resumable(args.run_dir)
    print(f"resuming from {resume}" if resume else "starting from the SFT checkpoint")
    trainer.train(resume_from_checkpoint=resume)

    with open(os.path.join(args.run_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    if trainer.state.global_step >= config.max_steps:
        open(os.path.join(args.run_dir, "DONE"), "w").close()
        print(f"finished: {args.steps} rollout steps")
    else:
        print(f"stopped at rollout step {trainer.state.global_step // args.updates_per_step}; resubmit to continue")


if __name__ == "__main__":
    main()
