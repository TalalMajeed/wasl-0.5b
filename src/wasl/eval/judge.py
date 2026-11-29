"""Stage 4c: LLM-as-a-judge with Pydantic AI.

The judge sees the prompt, the expected response language, a reference answer
when there is one, and one response. It never sees which model wrote it.
Scores come back as a validated `Verdict`. Verdicts are cached in
outputs/judge/verdicts.jsonl keyed by (prompt id, model, response hash), so a
re-run only judges new or changed responses and the report stays stable."""
from __future__ import annotations

import asyncio
import hashlib
import json

from pydantic import BaseModel, Field

from ..config import ExperimentConfig
from ..paths import ExperimentPaths
from .generate import load_prompts
from .metrics import auto_metrics

RUBRIC = """You are a strict, fair evaluator of a small bilingual Urdu-English assistant.
Score ONE response to ONE user prompt. Use the reference only as a guide: a different
but correct answer is fine. Judge Urdu responses on Urdu fluency (natural grammar,
correct script, no broken words) and English responses on English fluency.

Scores, each an integer:
- correctness (1-5): facts, meaning and (for translation) faithfulness to the source.
- fluency (1-5): grammatical, natural text in the response language.
- instruction_following (1-5): does what was asked (two-sentence summary, translation only, etc.).
- language_correct (true/false): written in the expected response language. Short names or
  technical terms in the other script are fine; a reply mostly in the wrong language is false.
- overall (1-10): your holistic score.
- hallucination (true/false): states facts that are false or not in the given text.
Give a one-sentence rationale in English."""


class Verdict(BaseModel):
    correctness: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)
    instruction_following: int = Field(ge=1, le=5)
    language_correct: bool
    hallucination: bool
    overall: int = Field(ge=1, le=10)
    rationale: str


def _key(pid: str, model: str, response: str) -> str:
    return f"{pid}|{model}|{hashlib.sha1(response.encode()).hexdigest()[:12]}"


def _judge_input(p: dict, response: str) -> str:
    lang = {"ur": "Urdu", "en": "English"}[p["expected_lang"]]
    ref = f"\n\nREFERENCE ANSWER:\n{p['reference']}" if p.get("reference") else ""
    return (f"TASK TYPE: {p['category']}\nEXPECTED RESPONSE LANGUAGE: {lang}\n\nUSER PROMPT:\n{p['prompt']}"
            f"{ref}\n\nRESPONSE TO SCORE:\n{response if response.strip() else '(empty response)'}")


def _load_generations(paths: ExperimentPaths, models: list[str]) -> list[dict]:
    rows = []
    for m in models:
        f = paths.outputs / "generations" / f"{m}.jsonl"
        if not f.exists():
            raise SystemExit(f"no generations for {m}; run 07_generate_responses.py first")
        rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return rows


def auto_score_all(paths: ExperimentPaths, models: list[str]) -> list[dict]:
    """Judge-free metrics for every generation (always run, needs no API key)."""
    prompts = {p["id"]: p for p in load_prompts()}
    rows = [{"id": g["id"], "model": g["model"], **auto_metrics(prompts[g["id"]], g["response"])}
            for g in _load_generations(paths, models)]
    out = paths.outputs / "judge" / "auto_metrics.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


async def _judge_all(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str]) -> dict:
    from pydantic_ai import Agent

    prompts = {p["id"]: p for p in load_prompts()}
    cache_file = paths.outputs / "judge" / "verdicts.jsonl"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_file.exists():
        for l in cache_file.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                cache[r["key"]] = r
    todo = [g for g in _load_generations(paths, models) if _key(g["id"], g["model"], g["response"]) not in cache]
    print(f"judging {len(todo)} responses with {cfg.eval.judge.model} ({len(cache)} cached)")

    agent = Agent(cfg.eval.judge.model, output_type=Verdict, system_prompt=RUBRIC,
                  model_settings={"temperature": 0.0})
    sem = asyncio.Semaphore(cfg.eval.judge.concurrency)
    lock = asyncio.Lock()

    async def one(g):
        async with sem:
            res = await agent.run(_judge_input(prompts[g["id"]], g["response"]))
        rec = {"key": _key(g["id"], g["model"], g["response"]), "id": g["id"], "model": g["model"],
               "judge": cfg.eval.judge.model, **res.output.model_dump()}
        async with lock:
            with cache_file.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cache[rec["key"]] = rec

    await asyncio.gather(*(one(g) for g in todo))
    return {"judged_now": len(todo), "total_cached": len(cache)}


def judge_all(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str]) -> dict:
    return asyncio.run(_judge_all(cfg, paths, models))
