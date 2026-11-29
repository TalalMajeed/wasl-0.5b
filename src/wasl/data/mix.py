"""Stage 1c: tokenise the clean corpus and build one packed CPT mix per run.

Every CPT run gets the same total token budget (`data.cpt_train_tokens`); only
the Urdu share changes. The Urdu blocks of a smaller share are a prefix of the
Urdu blocks of a larger one (and the same for English), so the runs differ in
the mix and nothing else. Documents are shuffled once with the experiment
seed, joined with the tokenizer's EOS and cut into `seq_len` blocks.

Outputs (experiments/<name>/data/):
  cpt/<run>.npy                 int32 [n_blocks, seq_len], shuffled
  heldout/{urdu,english}_{val,test}.npy
  mix_stats.json"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from ..config import ExperimentConfig
from ..paths import ExperimentPaths
from .clean import iter_jsonl


def _tokenizer(cfg: ExperimentConfig):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.base_model)


def pack(texts: list[str], tok, seq_len: int, max_tokens: int, batch: int = 256) -> tuple[np.ndarray, dict]:
    """Tokenise texts in order until max_tokens, return [n_blocks, seq_len] and counts."""
    eos = tok.eos_token_id
    need = (max_tokens // seq_len) * seq_len
    buf = np.empty(need + seq_len * 64, dtype=np.int32)
    filled, docs, words = 0, 0, 0
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        for t, ids in zip(chunk, tok(chunk, add_special_tokens=False)["input_ids"]):
            ids.append(eos)
            take = min(len(ids), need - filled)
            buf[filled:filled + take] = ids[:take]
            filled += take
            docs += 1
            words += len(t.split())
            if filled >= need:
                break
        if filled >= need:
            break
    n_blocks = filled // seq_len
    return buf[:n_blocks * seq_len].reshape(n_blocks, seq_len), {
        "documents_used": docs, "tokens": int(n_blocks * seq_len), "words": words,
        "tokens_per_word": round(filled / max(words, 1), 3), "exhausted": filled < need}


def build_cpt_mixes(cfg: ExperimentConfig, paths: ExperimentPaths) -> dict:
    d = cfg.data
    tok = _tokenizer(cfg)
    clean = paths.data / "clean"
    (paths.data / "cpt").mkdir(parents=True, exist_ok=True)
    (paths.data / "heldout").mkdir(parents=True, exist_ok=True)
    stats: dict = {"seq_len": d.seq_len, "tokenizer": cfg.base_model, "heldout": {}, "runs": {}}

    # held-out perplexity sets (one per language and split)
    for lang in ("urdu", "english"):
        for split in ("val", "test"):
            texts = [r["text"] for r in iter_jsonl(clean / f"{lang}_{split}.jsonl")]
            arr, s = pack(texts, tok, d.seq_len, d.heldout_tokens)
            np.save(paths.data / "heldout" / f"{lang}_{split}.npy", arr)
            stats["heldout"][f"{lang}_{split}"] = s

    if not cfg.cpt_runs:
        (paths.data / "mix_stats.json").write_text(json.dumps(stats, indent=2))
        return stats
    total_blocks = d.cpt_train_tokens // d.seq_len
    ur_need = max(round(r.urdu_share * total_blocks) for r in cfg.cpt_runs)
    en_need = max(total_blocks - round(r.urdu_share * total_blocks) for r in cfg.cpt_runs)
    streams = {}
    for lang, need in (("urdu", ur_need), ("english", en_need)):
        texts = [r["text"] for r in iter_jsonl(clean / f"{lang}_train.jsonl")]
        random.Random(cfg.seed).shuffle(texts)
        arr, s = pack(texts, tok, d.seq_len, need * d.seq_len)
        if len(arr) < need:
            raise SystemExit(f"not enough {lang} text: need {need} blocks, have {len(arr)}; "
                             f"raise the document limits or lower cpt_train_tokens")
        streams[lang] = arr
        stats[f"{lang}_train_stream"] = s

    rng = np.random.default_rng(cfg.seed)
    for run in cfg.cpt_runs:
        n_ur = round(run.urdu_share * total_blocks)
        n_en = total_blocks - n_ur
        mix = np.concatenate([streams["urdu"][:n_ur], streams["english"][:n_en]])
        lang = np.array([1] * n_ur + [0] * n_en, dtype=np.int8)
        order = rng.permutation(len(mix))
        np.save(paths.data / "cpt" / f"{run.name}.npy", mix[order])
        stats["runs"][run.name] = {"urdu_share": run.urdu_share, "blocks": int(len(mix)),
                                   "urdu_tokens": int(n_ur * d.seq_len), "english_tokens": int(n_en * d.seq_len),
                                   "urdu_blocks_in_first_10pct": int(lang[order][: len(mix) // 10].sum())}
    (paths.data / "mix_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_blocks(path: Path, limit: int | None = None) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    return np.asarray(arr[:limit] if limit else arr)
