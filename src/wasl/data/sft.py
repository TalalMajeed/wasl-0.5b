"""Stage 1d: the bilingual SFT set in ChatML prompt/completion form.

Sources: large-traversaal/urdu-instruct (Urdu: QA, translation, generation,
reasoning, ...), the Urdu and English parts of CohereLabs/aya_dataset (human
written), and yahma/alpaca-cleaned (English). Urdu text goes through the
Assignment 01 normaliser; empty and duplicate pairs are dropped, as is any
pair whose instruction matches an evaluation prompt; pairs longer than
`data.sft_max_tokens` after templating are dropped.

Outputs (experiments/<name>/data/sft/): train.jsonl, val.jsonl, sft_stats.json"""
from __future__ import annotations

import json
import random
from collections import Counter

from ..chat import SYSTEM_PROMPT, CHATML_TEMPLATE
from ..config import ExperimentConfig
from ..paths import PROMPTS_FILE, RAW_DIR, ExperimentPaths
from .clean import dedup_key, iter_jsonl
from .normalize import normalize


def _user_text(r: dict) -> str:
    return r["instruction"].strip() + (("\n\n" + r["input"].strip()) if r.get("input", "").strip() else "")


def build_sft_dataset(cfg: ExperimentConfig, paths: ExperimentPaths) -> dict:
    from transformers import AutoTokenizer

    s = cfg.data.sft
    rng = random.Random(cfg.seed)
    raw = RAW_DIR / "sft"
    stats: Counter = Counter()

    urdu_instruct = list(iter_jsonl(raw / "urdu_instruct_train.jsonl")) + list(iter_jsonl(raw / "urdu_instruct_test.jsonl"))
    rng.shuffle(urdu_instruct)
    if s.urdu_instruct_max:
        urdu_instruct = urdu_instruct[: s.urdu_instruct_max]
    aya = list(iter_jsonl(raw / "aya_ur_en.jsonl"))
    alpaca = list(iter_jsonl(raw / "alpaca_cleaned.jsonl"))
    rng.shuffle(alpaca)
    alpaca = alpaca[: s.english_max]

    eval_keys = {dedup_key(p["prompt"]) for p in iter_jsonl(PROMPTS_FILE)}
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    tok.chat_template = CHATML_TEMPLATE

    seen: set[str] = set()
    rows = []
    for r in urdu_instruct + aya + alpaca:
        stats[f"in_{r['source']}"] += 1
        user, answer = _user_text(r), r["output"].strip()
        if r["lang"] == "ur":
            user, answer = normalize(user), normalize(answer)
        if not user or not answer:
            stats["dropped_empty"] += 1
            continue
        if dedup_key(user) in eval_keys:
            stats["dropped_eval_overlap"] += 1
            continue
        k = dedup_key(user + "\x00" + answer)
        if k in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(k)
        prompt = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        completion = [{"role": "assistant", "content": answer}]
        n_tok = len(tok.apply_chat_template(prompt + completion, tokenize=True))
        if n_tok > cfg.data.sft_max_tokens:
            stats["dropped_too_long"] += 1
            continue
        stats[f"kept_{r['source']}"] += 1
        stats[f"kept_lang_{r['lang']}"] += 1
        stats[f"kept_category_{r['category']}"] += 1
        stats["kept_tokens"] += n_tok
        rows.append({"prompt": prompt, "completion": completion, "lang": r["lang"],
                     "source": r["source"], "category": r["category"]})

    rng.shuffle(rows)
    val, train = rows[: cfg.data.sft_val_size], rows[cfg.data.sft_val_size:]
    out = paths.data / "sft"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = {"train": len(train), "val": len(val), "steps": dict(sorted(stats.items()))}
    (out / "sft_stats.json").write_text(json.dumps(result, indent=2))
    return result
