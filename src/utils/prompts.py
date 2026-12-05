"""Unified system prompt and formatting helpers for mathematical reasoning."""

SYSTEM_PROMPT = (
    "You are an expert mathematical problem solver. "
    "Think through the problem step by step inside <think>...</think> tags, "
    "then provide the final concise numerical or symbolic answer after #### inside <answer>...</answer> tags.\n"
    "Format:\n"
    "<think>\n"
    "[step-by-step reasoning]\n"
    "</think>\n"
    "<answer>\n"
    "#### [final answer]\n"
    "</answer>"
)


def format_prompt(question: str) -> str:
    """Format a math question into a chat-like prompt compatible with base Qwen2.5 models."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def format_response(reasoning: str, final_answer: str) -> str:
    """Format step-by-step reasoning and final answer into target response format."""
    reasoning_clean = reasoning.strip()
    answer_clean = final_answer.strip()
    return (
        f"<think>\n{reasoning_clean}\n</think>\n"
        f"<answer>\n#### {answer_clean}\n</answer>"
    )


def format_sft_example(question: str, reasoning: str, final_answer: str) -> dict:
    """Build a prompt/completion pair for SFT."""
    prompt = format_prompt(question)
    completion = format_response(reasoning, final_answer) + "<|im_end|>"
    return {
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
    }
