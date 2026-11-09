"""The one prompt format used everywhere in the project.

Pass-rate scoring, SFT, GRPO and evaluation must all show the model the
problem the same way, otherwise "difficulty" measured for the bins would not
match what the model sees during training. Change it only here.
"""

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Qwen chat format. Qwen3-1.7B-Base ships this template and has seen it in
# pretraining, and verl's data pipeline expects chat-style prompts.
STOP_STRINGS = ["<|im_end|>", "<|endoftext|>"]


def user_message(problem: str) -> str:
    return f"{problem.strip()}\n{INSTRUCTION}"


def build_prompt(problem: str) -> str:
    """Full prompt string for raw generation with vLLM."""
    return (
        "<|im_start|>user\n"
        f"{user_message(problem)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
