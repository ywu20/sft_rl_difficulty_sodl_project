"""Decide whether a model response gets the right final answer.

Uses HuggingFace's math-verify, which pulls the last \\boxed{...} answer out of
the response and checks it against the ground truth symbolically
(so 1/2, 0.5 and \\frac{1}{2} all count as equal). The same function is the
reward in GRPO later, so scoring and training agree on what "correct" means.
"""

from math_verify import parse, verify


def is_correct(response: str, ground_truth: str) -> bool:
    try:
        gold = parse(f"\\boxed{{{ground_truth}}}")
        pred = parse(response)
        if not gold or not pred:
            return False
        return bool(verify(gold, pred))
    except Exception:
        # math-verify can time out or choke on odd LaTeX; count as wrong.
        return False


def _check_pair(args):
    response, ground_truth = args
    return is_correct(response, ground_truth)


def grade_many(pairs, processes: int = 8):
    """Grade a list of (response, ground_truth) pairs in parallel."""
    from multiprocessing import get_context

    # Spawn, not fork: forked workers inherit the notebook's vLLM engine and
    # break it when they exit, so the next generate() fails with EngineDeadError.
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(_check_pair, pairs, chunksize=256)
