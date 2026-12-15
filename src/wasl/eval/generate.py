"""Stage 4b: answer the 60 bilingual evaluation prompts with every model.

Decoding is greedy (deterministic) with a mild repetition penalty. Each model
is prompted through its own chat template: Qwen's for base and instruct,
Wasl's ChatML for our runs. Outputs: outputs/generations/<model>.jsonl"""
from __future__ import annotations

import json

import torch

from ..chat import CHATML_TEMPLATE, STOP_TOKENS
from ..config import ExperimentConfig, resolve_model
from ..paths import PROMPTS_FILE, ExperimentPaths
from .common import load_for_inference


def load_prompts() -> list[dict]:
    return [json.loads(l) for l in PROMPTS_FILE.read_text().splitlines() if l.strip()]


@torch.no_grad()
def generate_batch(model, tok, dev, messages_list: list[list[dict]], max_new_tokens: int,
                   repetition_penalty: float) -> list[tuple[str, str, int]]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    stops = [tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         top_k=None, repetition_penalty=repetition_penalty, eos_token_id=stops,
                         pad_token_id=tok.pad_token_id)
    answers = []
    for sequence in out[:, enc["input_ids"].shape[1]:].tolist():
        stop = next((i for i, token in enumerate(sequence) if token in stops), None)
        answer_ids = sequence if stop is None else sequence[:stop]
        response = tok.decode(answer_ids, skip_special_tokens=True).strip()
        answers.append((response, "length" if stop is None else "stop", len(answer_ids)))
    return answers


def generate_all(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str]) -> dict:
    prompts = load_prompts()
    out_dir = paths.outputs / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    e = cfg.eval
    summary = {}
    for ref in models:
        model, tok, dev = load_for_inference(resolve_model(cfg, paths, ref))
        if ref not in ("base", "instruct"):
            tok.chat_template = CHATML_TEMPLATE
        rows = []
        for i in range(0, len(prompts), e.gen_batch_size):
            batch = prompts[i:i + e.gen_batch_size]
            answers = generate_batch(model, tok, dev, [[{"role": "user", "content": p["prompt"]}] for p in batch],
                                     e.max_new_tokens, e.repetition_penalty)
            for p, (answer, finish, tokens) in zip(batch, answers):
                rows.append({"id": p["id"], "model": ref, "response": answer,
                             "finish_reason": finish, "response_tokens": tokens})
            print(f"{ref}: {len(rows)}/{len(prompts)}")
        with (out_dir / f"{ref}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[ref] = len(rows)
        del model
    return summary
