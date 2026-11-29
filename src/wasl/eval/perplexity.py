"""Stage 4a: perplexity on the held-out Urdu and English test blocks.

Every model shares the Qwen2.5 tokenizer, so token-level perplexities are
directly comparable. PPL = exp(mean next-token NLL over every predicted token
of every block). Bits per byte of the decoded text is reported too, which
stays comparable even against a different tokenizer."""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig, resolve_model
from ..paths import ExperimentPaths
from .common import load_for_inference


@torch.no_grad()
def nll_over_blocks(model, blocks: np.ndarray, dev, batch_size: int = 4) -> tuple[float, int]:
    total, count = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        ids = torch.as_tensor(np.asarray(blocks[i:i + batch_size], dtype=np.int64), device=dev)
        logits = model(input_ids=ids).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
        total += loss.item()
        count += ids[:, 1:].numel()
    return total, count


def evaluate_perplexity(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str], split: str = "test") -> dict:
    out_dir = paths.outputs / "ppl"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for ref in models:
        model, tok, dev = load_for_inference(resolve_model(cfg, paths, ref))
        row = {"model": ref, "path": resolve_model(cfg, paths, ref), "split": split}
        for lang in ("urdu", "english"):
            blocks = np.load(paths.data / "heldout" / f"{lang}_{split}.npy")
            nll, n = nll_over_blocks(model, blocks, dev)
            n_bytes = sum(len(tok.decode(b[1:]).encode()) for b in blocks)
            row[lang] = {"ppl": round(math.exp(nll / n), 4), "nll": round(nll / n, 5), "tokens": n,
                         "bits_per_byte": round(nll / math.log(2) / n_bytes, 5)}
            print(f"{ref:>20s} {lang:8s} ppl {row[lang]['ppl']:.3f}")
        (out_dir / f"{ref}.json").write_text(json.dumps(row, indent=2))
        results[ref] = row
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
    return results
