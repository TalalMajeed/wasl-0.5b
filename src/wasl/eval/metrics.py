"""Automatic metrics that need no judge: response language and chrF.

Language is decided by script: the share of Arabic-script letters among all
letters. A response is Urdu at >= 0.5, English below it; responses with no
letters count as a mismatch. chrF (sacrebleu) is computed for translation
prompts against the reference."""
from __future__ import annotations

import re

ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
LETTER = re.compile(r"[^\W\d_]")


def urdu_share(text: str) -> float | None:
    letters = LETTER.findall(text)
    if not letters:
        return None
    return len(ARABIC.findall(text)) / len(letters)


def detected_lang(text: str) -> str | None:
    s = urdu_share(text)
    return None if s is None else ("ur" if s >= 0.5 else "en")


def code_switched(text: str) -> bool:
    """Both scripts in substantial amounts (between 15 % and 85 % Urdu letters)."""
    s = urdu_share(text)
    return s is not None and 0.15 < s < 0.85


def chrf(hypothesis: str, reference: str) -> float:
    from sacrebleu.metrics import CHRF

    return round(CHRF().sentence_score(hypothesis, [reference]).score, 2)


def auto_metrics(prompt: dict, response: str) -> dict:
    lang = detected_lang(response)
    row = {"detected_lang": lang, "language_match": lang == prompt["expected_lang"],
           "code_switched": code_switched(response), "empty": not response.strip(),
           "chars": len(response)}
    if prompt["category"] == "translation" and prompt.get("reference"):
        row["chrf"] = chrf(response, prompt["reference"])
    return row
