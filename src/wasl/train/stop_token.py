"""Calibrate just the tied ChatML stop-token row after a completed SFT run."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..chat import apply_wasl_template
from ..eval.metrics import detected_lang

EXAMPLES_PER_LANGUAGE = 192
UPDATES = 144
LEARNING_RATE = 0.004
STOP_WEIGHT = 0.25


def _training_pairs(data: Path, tok, stop_id: int, rng: random.Random):
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    rng.shuffle(rows)
    groups = {"en": [], "ur": []}
    for row in rows:
        lang = detected_lang(row["completion"][0]["content"])
        if lang not in groups or len(groups[lang]) >= EXAMPLES_PER_LANGUAGE:
            continue
        prompt = tok.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
        full = tok.apply_chat_template(row["prompt"] + row["completion"], tokenize=True)
        if full[: len(prompt)] != prompt or stop_id not in full[len(prompt) :]:
            continue
        end = full.index(stop_id, len(prompt))
        if 3 <= end - len(prompt) <= 112 and end + 1 <= 192:
            groups[lang].append((full[: end + 1], len(prompt), end))
        if all(len(group) == EXAMPLES_PER_LANGUAGE for group in groups.values()):
            return zip(groups["ur"], groups["en"])
    raise ValueError("Insufficient bilingual training examples for stop-token calibration")


@torch.no_grad()
def _collect_features(model, pairs, stop_id: int, rng: random.Random):
    output = model.get_output_embeddings().weight
    device = output.device
    positive, negative = [], []
    for i, pair in enumerate(pairs, 1):
        for ids, start, end in pair:
            positions = list(range(start, end))
            if len(positions) > 32:
                positions = sorted(rng.sample(positions[:-4], 28)) + positions[-4:]
            predictors = torch.tensor([p - 1 for p in positions + [end]], device=device)
            hidden = model.model(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state
            hidden = hidden[0, predictors].float()
            competitors = F.linear(hidden, output)
            competitors[:, stop_id] = -torch.inf
            features = torch.cat((hidden, competitors.logsumexp(dim=-1, keepdim=True)), dim=-1)
            positive.append(features[-1:])
            negative.append(features[:-1])
        if i % 64 == 0:
            print(f"Collected features for {2 * i} bilingual training answers.", flush=True)
    return torch.cat(positive), torch.cat(negative)


def calibrate_stop_row(model_dir: Path, training_data: Path, destination: Path, seed: int) -> dict:
    """Fit a replacement row against both answer and end-of-turn positions.

    The base output logits for other tokens are fixed, so this is the exact
    trainable term of cross-entropy for the single row.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    apply_wasl_template(tok)
    stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    if stop_id == tok.pad_token_id or tok.convert_ids_to_tokens(stop_id) != "<|im_end|>":
        raise ValueError("Expected a dedicated ChatML end-of-turn token")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device).eval()
    embedding = model.get_input_embeddings().weight
    if model.get_output_embeddings().weight.data_ptr() != embedding.data_ptr():
        raise ValueError("Expected tied input and output embeddings")
    pairs = _training_pairs(training_data, tok, stop_id, rng)
    positive, negative = _collect_features(model, pairs, stop_id, rng)
    row = torch.nn.Parameter(embedding[stop_id].detach().clone())
    optimizer = torch.optim.AdamW([row], lr=LEARNING_RATE, weight_decay=0)
    for step in range(1, UPDATES + 1):
        pos = positive[rng.sample(range(len(positive)), 32)]
        neg = negative[rng.sample(range(len(negative)), 96)]
        stop_loss = F.softplus(pos[:, -1] - pos[:, :-1] @ row).mean()
        answer_loss = F.softplus(neg[:, :-1] @ row - neg[:, -1]).mean()
        loss = STOP_WEIGHT * stop_loss + (1 - STOP_WEIGHT) * answer_loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite stop-token calibration loss at update {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 24 == 0:
            print(f"Stop calibration {step}/{UPDATES}: stop loss {stop_loss.item():.3f}, "
                  f"false-stop loss {answer_loss.item():.3f}", flush=True)

    summary = {"token_id": stop_id, "examples_per_language": EXAMPLES_PER_LANGUAGE, "updates": UPDATES,
               "learning_rate": LEARNING_RATE, "stop_weight": STOP_WEIGHT}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pending")
    save_file({"embedding_row": row.detach().cpu()}, temporary,
              metadata={k: str(v) for k, v in summary.items()})
    temporary.replace(destination)
    return summary
