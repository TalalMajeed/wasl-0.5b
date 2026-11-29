"""The ChatML template Wasl is trained and served with."""
from __future__ import annotations

SYSTEM_PROMPT = "You are Wasl, a helpful assistant."

# Plain ChatML (the format Qwen2.5 uses), with Wasl's default system prompt.
CHATML_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' %}"
    "{{- '<|im_start|>system\\n" + SYSTEM_PROMPT + "<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def apply_wasl_template(tokenizer) -> None:
    tokenizer.chat_template = CHATML_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"


def stop_token_ids(tokenizer) -> list[int]:
    return [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
