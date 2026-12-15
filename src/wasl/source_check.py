"""Conservative, offline source checks for short Urdu and English summaries.

Lexical and numeric checks can reject clear errors and flag uncertain claims.
They do not establish semantic entailment for arbitrary paraphrases.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

from .eval.metrics import detected_lang


SUMMARY_INSTRUCTIONS = {
    "en": "Summarize the following passage in exactly two sentences. Preserve the source facts.",
    "ur": "درج ذیل عبارت کا خلاصہ ٹھیک دو جملوں میں لکھیں۔ خلاصے میں اصل حقائق برقرار رکھیں۔",
}
EXCERPT_LABEL = {"en": "Source excerpt", "ur": "اصل متن سے اقتباس"}
ABSTENTION = {"en": "I couldn’t verify a summary against the source.",
              "ur": "میں اصل متن کی مدد سے خلاصے کی تصدیق نہیں کر سکا۔"}

_WORD = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?۔؟][\"'”’»)]*$")
_EN_UNITS, _UR_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen",
    "صفر ایک دو تین چار پانچ چھ سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس",
)
_NUMBERS = dict(zip(_EN_UNITS.split(), range(20))) | dict(zip(_UR_UNITS.split(), range(20))) | {
    **dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))),
    **dict(zip("بیس تیس چالیس پچاس ساٹھ ستر اسی نوے".split(), range(20, 100, 10))),
    "سو": 100, "ہزار": 1_000, "لاکھ": 100_000,
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
}
_MULTIPLIERS = frozenset("hundred thousand million سو ہزار لاکھ".split())
_ALIASES = {
    "litres": "liter", "litre": "liter", "liters": "liter", "لیٹر": "liter",
    "kilograms": "kg", "kilogram": "kg", "کلوگرام": "kg", "کلو": "kg",
    "minutes": "minute", "منٹ": "minute", "hours": "hour", "گھنٹے": "hour", "گھنٹہ": "hour",
    "weeks": "week", "ہفتے": "week", "months": "month", "مہینے": "month",
    "rupees": "rupee", "روپے": "rupee", "percent": "percent", "فیصد": "percent",
    "تھیلا": "تھیلے", "میزوں": "میز", "گلیوں": "گلی", "لوگوں": "لوگ", "کتابوں": "کتاب",
}
_UNITS = frozenset("liter kg minute hour week month rupee percent".split())
_EACH = frozenset("per each apiece every ہر فی".split())
_TOTAL = frozenset("total altogether مجموعی کل".split())
_NEGATION = frozenset("not never no without cannot نہیں نہ بغیر".split())
_UNCERTAINTY = frozenset("if may might could expected proposed بشرطیکہ اگر توقع تجویز ممکن".split())
_RESTRICTION = frozenset("only until unless except maximum minimum صرف تک مشروط علاوہ".split())
_ROLE_VERBS = frozenset("gave gives sent sends lent lends paid pays trained trains thanked thanks hired hires".split())
_STOP_WORDS = frozenset(
    "a an the of to for from on at in by is are was were been be will has have had it its that this as and "
    "کے کی کا کو سے میں نے ہے ہیں تھا تھی تھے پر کہ لئے لیے گے گی گا اور یہ وہ اس ان ایک بھی".split()
)
_UR_DAYS = frozenset("پیر منگل بدھ جمعرات جمعہ ہفتہ اتوار".split())
_DAYS = frozenset("monday tuesday wednesday thursday friday saturday sunday".split()) | _UR_DAYS
_MONTHS = frozenset(
    "january february march april may june july august september october november december "
    "جنوری فروری مارچ اپریل مئی جون جولائی اگست ستمبر اکتوبر نومبر دسمبر".split()
)
_QUALIFIER_START = re.compile(
    r"^(?:but\b|however\b|although\b|only\b|except\b|this applies\b|this (?:rule|water|offer)\b|"
    r"تاہم(?:\s|$)|مگر(?:\s|$)|لیکن(?:\s|$)|یہ (?:پانی|اجازت|چھوٹ|تبدیلی))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Analysis:
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.reasons


@dataclass(frozen=True)
class Attempt:
    text: str
    finish: str
    tokens: int
    seconds: float = 0.0


@dataclass(frozen=True)
class Result:
    text: str
    kind: str
    draft: Attempt
    draft_check: Analysis
    retry: Attempt | None = None
    retry_check: Analysis | None = None


def _unicode(text: str) -> str:
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch
                   for ch in unicodedata.normalize("NFKC", text))


def _raw_words(text: str) -> list[str]:
    text = _unicode(text).casefold()
    text = re.sub(r"(?<=\d)[,٬](?=\d{3}(?:\D|$))", "", text).replace("٫", ".")
    return _WORD.findall(text)


def _number(words: list[str], start: int) -> tuple[str, int]:
    first = words[start]
    if first not in _NUMBERS and not first.isdigit():
        return first, start + 1
    value = _NUMBERS[first] if first in _NUMBERS else int(first)
    thousands = 0
    index = start + 1
    previous = first
    while index < len(words):
        word = words[index]
        if word in _MULTIPLIERS:
            scale = _NUMBERS[word]
            if scale >= 1000:
                thousands += value * scale
                value = 0
            else:
                value *= scale
        elif previous in _MULTIPLIERS and word in _NUMBERS:
            value += _NUMBERS[word]
        elif previous in _NUMBERS and 20 <= _NUMBERS[previous] < 100 and word in _NUMBERS and _NUMBERS[word] < 10:
            value += _NUMBERS[word]
        else:
            break
        index += 1
        previous = word
    return str(thousands + value), index


def words(text: str) -> list[str]:
    raw = _raw_words(text)
    result = []
    index = 0
    while index < len(raw):
        token, index = _number(raw, index)
        result.append(_ALIASES.get(token, token))
    return result


def sentences(text: str) -> list[str]:
    """Return original wording and retain sentence punctuation."""
    normalized = text.strip()
    # Periods in decimal numbers and abbreviations such as p.m. stay inside a sentence.
    pattern = re.compile(r"(?<=[۔؟!?])\s*|(?<!\b[aApP]\.m\.)(?<!\b[A-Z]\.)(?<=\.)\s+(?=\S)")
    return [piece.strip() for piece in pattern.split(normalized) if _WORD.search(piece)]


def complete_pair(clauses: list[str]) -> bool:
    return len(clauses) == 2 and all(_SENTENCE_END.search(c) is not None for c in clauses)


def _content(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in _STOP_WORDS]


def _alignment(claim: list[str], evidence: list[str]) -> float:
    claim = _content(claim)
    evidence = _content(evidence)
    if not claim:
        return 0.0
    order = SequenceMatcher(None, claim, evidence, autojunk=False)
    ordered = sum(block.size for block in order.get_matching_blocks()) / len(claim)
    coverage = sum(word in evidence for word in claim) / len(claim)
    return 0.55 * ordered + 0.45 * coverage


def _anchors(claim: list[str], evidence: list[str]) -> list[str]:
    reasons = []
    for i, token in enumerate(claim):
        if not re.fullmatch(r"\d+(?:\.\d+)?", token):
            continue
        candidates = [j for j, other in enumerate(evidence) if other == token]
        if not candidates:
            reasons.append(f"number {token} is missing from the relevant source")
            continue
        local = set(claim[max(0, i - 3):i + 3])
        units = local & _UNITS
        scope = local & (_EACH | _TOTAL)
        if units and not any(units <= set(evidence[max(0, j - 3):j + 3]) for j in candidates):
            reasons.append(f"unit near {token} does not match the relevant source")
        if scope:
            kind = _EACH if scope & _EACH else _TOTAL
            opposing = _TOTAL if kind == _EACH else _EACH
            if all((set(evidence[max(0, j - 4):j + 4]) & opposing)
                   or not (set(evidence[max(0, j - 4):j + 4]) & kind)
                   for j in candidates):
                reasons.append(f"scope near {token} is unsupported, such as per item versus total")
        date = set(claim[max(0, i - 1):i + 2]) & _MONTHS
        if date and not any(date <= set(evidence[max(0, j - 1):j + 2]) for j in candidates):
            reasons.append(f"date near {token} does not match the relevant source")
    for day in set(claim) & _DAYS:
        if day not in evidence:
            reasons.append(f"day {day} is missing from the relevant source")
    return reasons


def _roles(tokens: list[str]) -> dict[str, tuple[str, str]]:
    roles = {}
    for index, word in enumerate(tokens):
        if word in _ROLE_VERBS:
            before, after = _content(tokens[:index]), _content(tokens[index + 1:])
            if before and after:
                roles[word] = (before[-1], after[0])
    if "نے" in tokens and "کو" in tokens:
        actor, recipient = tokens.index("نے"), tokens.index("کو")
        if actor > 0 and recipient > actor + 1:
            roles["نے…کو"] = (tokens[actor - 1], tokens[recipient - 1])
    return roles


def check_summary(source: str, candidate: Attempt, language: str) -> Analysis:
    if language not in SUMMARY_INSTRUCTIONS:
        raise ValueError("Expected 'ur' or 'en'")
    reasons = []
    if candidate.finish != "stop":
        reasons.append("the draft reached its generation limit")
    if detected_lang(candidate.text) != language:
        reasons.append("the draft is empty or in the wrong language")
    clauses = sentences(candidate.text)
    if not complete_pair(clauses):
        reasons.append("write exactly two complete sentences")
    sources = [words(s) for s in sentences(source)]
    if not sources:
        return Analysis(tuple(reasons + ["there is no source passage to check"]))
    for index, sentence in enumerate(clauses[:2], 1):
        claim = words(sentence)
        scores = [_alignment(claim, span) for span in sources]
        strongest = max(range(len(sources)), key=scores.__getitem__)
        support = sources[strongest]
        score = scores[strongest]
        # A sentence may combine two adjacent facts. The best single span still
        # controls its quantities and qualifiers when it already supports the claim.
        if score < 0.78:
            for start in (strongest - 1, strongest):
                if 0 <= start < len(sources) - 1:
                    combined = sources[start] + sources[start + 1]
                    combined_score = _alignment(claim, combined) - 0.05
                    if combined_score > score:
                        support, score = combined, combined_score
        prefix = f"sentence {index}"
        reasons.extend(f"{prefix}: {message}" for message in _anchors(claim, support))
        if score < 0.69 or len(_content(claim)) < 3:
            reasons.append(f"{prefix}: wording could not be linked confidently to source evidence")
        single = sources[strongest]
        source_roles = _roles(single)
        for verb, (actor, recipient) in _roles(claim).items():
            if actor != recipient and source_roles.get(verb) == (recipient, actor):
                reasons.append(f"{prefix}: who did what appears reversed")
        for markers, label in ((_NEGATION, "negation"), (_UNCERTAINTY, "uncertainty or proposal"),
                               (_RESTRICTION, "restriction")):
            if bool(set(claim) & markers) != bool(set(single) & markers):
                reasons.append(f"{prefix}: check the original {label}")
    if len(clauses) == 2 and words(clauses[0]) == words(clauses[1]):
        reasons.append("the two sentences repeat the same text")
    return Analysis(tuple(dict.fromkeys(reasons)))


def rewrite_prompt(original: str, draft: str, language: str, reasons: tuple[str, ...] = ()) -> str:
    """Share the same rewrite instructions between the two second-pass arms."""
    if language == "ur":
        task = ("اصل عبارت سے دوبارہ رجوع کریں اور مسودے کو ٹھیک دو جملوں میں درست کریں۔ "
                "نام، مقدار، وقت اور اہم شرطیں اصل عبارت کے مطابق رکھیں۔ صرف خلاصہ لکھیں۔")
        draft_label, checks_label = "مسودہ", "دوبارہ جانچنے والے نکات"
        reasons = tuple(_urdu_feedback(r) for r in reasons)
    else:
        task = ("Re-read the source and revise the draft into exactly two sentences. "
                "Preserve the names, quantities, dates, and qualifications. Return only the summary.")
        draft_label, checks_label = "Draft", "Items to recheck"
    feedback = "\n\n" + checks_label + "\n" + "\n".join(f"- {r}" for r in reasons[:6]) if reasons else ""
    return f"{original}\n\n{draft_label}\n{draft}{feedback}\n\n{task}"


def _urdu_feedback(reason: str) -> str:
    match = re.match(r"sentence (\d+): (.*)", reason)
    sentence, detail = (match[1], match[2]) if match else (None, reason)
    quantity = re.search(r"\b\d+(?:\.\d+)?\b", detail)
    if quantity:
        message = f"عدد {quantity[0]}، اس کی اکائی اور یہ کس چیز کی مقدار ہے، اصل عبارت میں دیکھیں۔"
    elif detail == "write exactly two complete sentences":
        message = "خلاصہ ٹھیک دو مکمل جملوں میں لکھیں۔"
    elif "wrong language" in detail:
        message = "جواب واضح اردو میں لکھیں۔"
    elif "repeat" in detail:
        message = "دونوں جملوں میں ایک ہی بات نہ دہرائیں۔"
    else:
        message = "اصل عبارت سے دعوے کی تصدیق کریں، خاص طور پر تاریخ، نفی اور شرطوں پر دھیان دیں۔"
    return f"جملہ {sentence}۔ {message}" if sentence else message


def source_excerpt(source: str, language: str) -> str | None:
    spans = sentences(source)
    if not spans or detected_lang(source) != language:
        return None
    if len(_content(words(spans[0]))) < 3:
        return None
    count = min(2, len(spans))
    while count < len(spans) and _QUALIFIER_START.match(spans[count]):
        count += 1
    # Return a literal contiguous substring, including original punctuation and spacing.
    start = source.index(spans[0])
    end = start
    for span in spans[:count]:
        end = source.index(span, end) + len(span)
    return source[start:end]


def verified_response(source: str, original: str, language: str, draft: Attempt,
                      generate: Callable[[str], Attempt]) -> Result:
    initial = check_summary(source, draft, language)
    if initial.passed:
        return Result(draft.text, "draft", draft, initial)
    retry = generate(rewrite_prompt(original, draft.text, language, initial.reasons))
    retry_check = check_summary(source, retry, language)
    if retry_check.passed:
        return Result(retry.text, "retry", draft, initial, retry, retry_check)
    excerpt = source_excerpt(source, language)
    if excerpt:
        text = f"{EXCERPT_LABEL[language]}\n\n{excerpt}"
        return Result(text, "excerpt", draft, initial, retry, retry_check)
    return Result(ABSTENTION[language], "abstention", draft, initial, retry, retry_check)
