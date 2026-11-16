"""Tests for build_trainer and check_masking in scripts/sft.py, with a fake trl (no GPU,
torch or internet).

    python tests/test_sft_script.py

TODO means the function still raises NotImplementedError.
"""

import contextlib
import importlib.util
import io
import os
import sys
import traceback
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def _load_script():
    path = os.path.join(ROOT, "scripts", "sft.py")
    spec = importlib.util.spec_from_file_location("sft_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


# --- a fake trl module: records what your code passed in ----------------------------

class FakeSFTConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)


class FakeSFTTrainer:
    def __init__(self, model=None, args=None, train_dataset=None, eval_dataset=None, **kwargs):
        self.model, self.args = model, args
        self.train_dataset, self.eval_dataset = train_dataset, eval_dataset
        self.other_kwargs = kwargs


sys.modules["trl"] = types.SimpleNamespace(SFTConfig=FakeSFTConfig, SFTTrainer=FakeSFTTrainer)


# --- a fake tokenizer and prepared examples, for check_masking ----------------------

TOKENS = ["<|im_start|>", "user\n", "What is 2+2?", "<|im_end|>", "\n", "assistant\n",
          "2+2=4, so ", "\\boxed{4}", "<|endoftext|>"]
VOCAB = {t: i for i, t in enumerate(dict.fromkeys(TOKENS))}
IDS = [VOCAB[t] for t in TOKENS]
N_PROMPT = 6  # the first 6 tokens are the prompt; the last 3 the teacher's answer
STOP = VOCAB["<|endoftext|>"]


class FakeTokenizer:
    eos_token = "<|endoftext|>"
    eos_token_id = STOP
    pad_token_id = STOP  # as in Qwen: padding and stop share an id

    def decode(self, ids, **kwargs):
        id_to_token = {i: t for t, i in VOCAB.items()}
        return "".join(id_to_token[i] for i in ids)

    def convert_tokens_to_ids(self, token):
        return VOCAB[token]


def _collate(examples, mask_pad_ids=False):
    """Pad to the longest example, as a data collator does; labels -100 on padding.

    mask_pad_ids=True mimics the bug check_masking must catch: a collator that also
    masks every token equal to the padding id, which here is the stop token.
    """
    width = max(len(e["input_ids"]) for e in examples)
    labels = []
    for e in examples:
        ids = list(e["input_ids"])
        if "labels" in e:
            lab = list(e["labels"])
        else:
            lab = [t if m else -100 for t, m in zip(ids, e["completion_mask"])]
        if mask_pad_ids:
            lab = [-100 if t == STOP else x for t, x in zip(ids, lab)]
        labels.append(lab + [-100] * (width - len(lab)))
    return {"input_ids": [list(e["input_ids"]) + [STOP] * (width - len(e["input_ids"])) for e in examples],
            "labels": labels}


def _fake_trainer(example, max_length=5120, mask_pad_ids=False):
    shorter = {k: (v[:3] + v[-3:]) for k, v in example.items()}  # a second, shorter example
    return types.SimpleNamespace(
        train_dataset=[example, shorter],
        processing_class=FakeTokenizer(),
        args=types.SimpleNamespace(max_length=max_length),
        data_collator=lambda batch: _collate(batch, mask_pad_ids),
    )


def _with_labels(in_loss, ids=IDS):
    return {"input_ids": ids, "labels": [t if keep else -100 for t, keep in zip(ids, in_loss)]}


def _with_completion_mask(in_loss, ids=IDS):
    return {"input_ids": ids, "completion_mask": [1 if keep else 0 for keep in in_loss]}


GOOD = [False] * N_PROMPT + [True] * (len(IDS) - N_PROMPT)


def _run_quietly(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue()


def _expect_assertion(trainer, what):
    try:
        _run_quietly(script.check_masking, trainer)
    except AssertionError:
        return
    except NotImplementedError:
        raise
    except Exception as e:
        raise AssertionError(f"{what}: should fail with an assert, but crashed with {type(e).__name__}: {e}")
    raise AssertionError(f"{what}: check_masking should catch this with an assert, but passed")


# --- checks ---------------------------------------------------------------------

def check_build_trainer():
    sys.argv = ["sft.py", "--bin", "medium"]
    args = script.parse_args()
    train, evals = ["train data"], {"easy": ["e"], "medium": ["m"], "hard": ["h"]}
    trainer = script.build_trainer(args, train, evals, "output/sft/medium")
    assert isinstance(trainer, FakeSFTTrainer), "build_trainer should return the SFTTrainer"
    cfg = trainer.args
    assert isinstance(cfg, FakeSFTConfig), "pass the SFTConfig to SFTTrainer as args"
    k = cfg.kwargs

    def want(field, value, why):
        assert k.get(field) == value, f"SFTConfig {field} is {k.get(field)!r}, expected {value!r}: {why}"

    want("output_dir", "output/sft/medium", "save into run_dir")
    assert args.out_dir == "output/sft_v2", f"default --out-dir is {args.out_dir!r}, expected output/sft_v2 (output/sft held the first runs)"
    want("max_length", 5120, "the default 1,024 cuts answers")
    want("eos_token", "<|endoftext|>", "the model must learn to stop, with a token the base model knows")
    want("completion_only_loss", True, "loss on the teacher's answer only, set explicitly")
    dtype = (k.get("model_init_kwargs") or {}).get("dtype")
    assert dtype is None or "float32" in str(dtype), \
        f"model_init_kwargs dtype is {dtype!r}: weights must stay float32 (bf16 weights round small updates away)"
    want("bf16", True, "bf16 compute on float32 weights")
    want("learning_rate", args.lr, "from args")
    want("lr_scheduler_type", "cosine", "cosine schedule")
    warmup = k.get("warmup_steps", k.get("warmup_ratio"))
    assert warmup == args.warmup, f"warmup is {warmup!r}, expected args.warmup ({args.warmup}) in warmup_steps (or warmup_ratio on old Transformers)"
    want("weight_decay", args.weight_decay, "from args")
    want("num_train_epochs", args.epochs, "from args")
    want("per_device_train_batch_size", args.batch_size, "from args")
    want("per_device_eval_batch_size", args.batch_size, "from args")
    want("gradient_accumulation_steps", args.grad_accum, "from args")
    want("eval_strategy", "steps", "validation loss every eval_steps")
    want("eval_steps", 30, "validation every 30 steps")
    want("save_strategy", "steps", "a checkpoint every save_steps")
    want("save_steps", 30, "a checkpoint every 30 steps")
    want("save_only_model", True, "no optimizer state in checkpoints")
    want("report_to", args.report_to, "from args")
    want("seed", args.seed, "from args")
    assert trainer.model == args.model, f"model is {trainer.model!r}, expected the name {args.model!r} so TRL loads it in float32"
    assert trainer.train_dataset is train, "train_dataset should be train"
    assert trainer.eval_dataset is evals, "eval_dataset should be the evals dict (per-bin validation loss)"


def check_masking_accepts_good():
    for form, make in [("labels", _with_labels), ("completion_mask", _with_completion_mask)]:
        try:
            _, printed = _run_quietly(script.check_masking, _fake_trainer(make(GOOD)))
        except AssertionError as e:
            raise AssertionError(f"a correct example in the {form} form failed: {e}")
        assert "What is 2+2?" in printed, f"{form} form: print the decoded prompt"
        assert "\\boxed{4}" in printed, f"{form} form: print the decoded answer"


def check_masking_catches_bad():
    loss_on_prompt = [False, False, True, False, False, False, True, True, True]
    _expect_assertion(_fake_trainer(_with_labels(loss_on_prompt)), "loss on part of the prompt")
    no_end = IDS[:-1] + [VOCAB["\\boxed{4}"]]
    _expect_assertion(_fake_trainer(_with_labels(GOOD, ids=no_end)), "answer not ending with the stop token")
    _expect_assertion(_fake_trainer(_with_labels(GOOD), mask_pad_ids=True),
                      "collator that masks the stop token because it equals the padding id")
    _expect_assertion(_fake_trainer(_with_completion_mask(GOOD), mask_pad_ids=True),
                      "collator masking the stop token (completion_mask form)")
    _expect_assertion(_fake_trainer(_with_labels(GOOD), max_length=len(IDS)), "example as long as max_length (cut off)")
    _expect_assertion(_fake_trainer(_with_completion_mask(loss_on_prompt)), "loss on part of the prompt (completion_mask form)")


def check_mean_val_loss():
    # What Trainer logs with a dict of eval sets: one entry per level per evaluation,
    # mixed with training-loss entries.
    log = [
        {"loss": 0.9, "step": 5, "epoch": 0.5},
        {"eval_easy_loss": 0.30, "step": 10, "epoch": 1.0},
        {"eval_medium_loss": 0.60, "step": 10, "epoch": 1.0},
        {"eval_hard_loss": 0.90, "step": 10, "epoch": 1.0},
        {"loss": 0.5, "step": 15, "epoch": 1.5},
        {"eval_easy_loss": 0.20, "step": 20, "epoch": 2.0},
        {"eval_medium_loss": 0.50, "step": 20, "epoch": 2.0},
        {"eval_hard_loss": 0.80, "step": 20, "epoch": 2.0},
        {"eval_easy_loss": 0.10, "step": 30, "epoch": 3.0},
        {"eval_medium_loss": 0.70, "step": 30, "epoch": 3.0},
        {"eval_hard_loss": 1.30, "step": 30, "epoch": 3.0},
        {"eval_easy_loss": 0.01, "step": 40, "epoch": 4.0},  # incomplete: skipped
    ]
    rows = script.mean_val_loss(log)
    assert [r["step"] for r in rows] == [10, 20, 30], f"expected one row per complete evaluation, got steps {[r['step'] for r in rows]}"
    means = [round(r["eval_mean_loss"], 6) for r in rows]
    assert means == [0.6, 0.5, round(2.1 / 3, 6)], f"means are {means}, expected a plain average of the three levels"
    assert [r["epoch"] for r in rows] == [1.0, 2.0, 3.0], "each row should keep its epoch"


if __name__ == "__main__":
    n_pass = 0
    checks = [("build_trainer", check_build_trainer),
              ("check_masking: correct examples pass", check_masking_accepts_good),
              ("check_masking: broken examples are caught", check_masking_catches_bad),
              ("mean validation loss per epoch", check_mean_val_loss)]
    for name, fn in checks:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except NotImplementedError:
            print(f"TODO  {name}")
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name} crashed:")
            traceback.print_exc()
    print(f"\n{n_pass}/{len(checks)} passing")
