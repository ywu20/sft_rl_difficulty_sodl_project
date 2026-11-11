"""Batched sampling with vLLM."""

from dataclasses import dataclass


@dataclass
class Sample:
    text: str  # what the model wrote
    n_tokens: int  # how long it was
    truncated: bool  # True if it hit max_tokens before finishing


def load_model(model_name, max_tokens=4096, seed=0):
    """Load the model onto the GPU once; reuse it for every chunk."""
    import torch
    from vllm import LLM

    # bfloat16 needs an A100/H100/L4. Colab's T4 is older, so use float16 there.
    dtype = "auto" if torch.cuda.get_device_capability()[0] >= 8 else "half"
    return LLM(
        model=model_name,
        dtype=dtype,
        max_model_len=1024 + max_tokens,  # room for the prompt + the answer
        gpu_memory_utilization=0.9,
        seed=seed,
    )


def generate(
    llm, prompts, k=10, temperature=0.6, top_p=0.95, max_tokens=4096, stop=None, seed=0,
    top_k=None,
):
    """Return a list with one entry per prompt; each entry is a list of k Samples.

    top_p: base-model scoring and evaluation use 0.95 (Yue et al.); RL rollouts and
    RL re-scoring keep 1.0, since GRPO assumes samples from the full policy.
    top_k: None (off) everywhere except the Qwen3-8B teacher, which uses 20 (model card).
    Left out of SamplingParams when None, since vLLM versions differ on whether
    "off" is spelled -1 or 0.
    """
    from vllm import SamplingParams

    extra = {} if top_k is None else {"top_k": top_k}
    params = SamplingParams(
        n=k,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=stop,
        seed=seed,
        **extra,
    )
    outputs = llm.generate(prompts, params)
    return [
        [
            Sample(c.text, len(c.token_ids), c.finish_reason == "length")
            for c in out.outputs
        ]
        for out in outputs
    ]
