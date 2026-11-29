"""Loading a model for inference on whatever device this machine has."""
from __future__ import annotations

import torch


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def inference_dtype(dev: torch.device) -> torch.dtype:
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if dev.type == "mps" else torch.float32


def load_for_inference(name_or_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device()
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=inference_dtype(dev),
                                                 attn_implementation="sdpa").to(dev).eval()
    return model, tok, dev
