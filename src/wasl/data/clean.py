"""Stage 1b: clean, normalise and deduplicate the CPT corpus.

Urdu: HTML tags and entities removed, mojibake repaired, malformed and
invisible code points removed, Assignment 01 `normalize()` applied, lines with
under 50 % Arabic-script letters dropped, short documents dropped, exact and
near-exact duplicates removed (hash of the text with case, punctuation and
spacing ignored). English (FineWeb) gets the same treatment minus the Urdu
steps. Held-out documents win over training documents in deduplication, so no
evaluation text is ever trained on.

Outputs (experiments/<name>/data/clean/): {urdu,english}_{train,val,test}.jsonl
and clean_stats.json with what every step removed."""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from ..config import ExperimentConfig
from ..paths import RAW_DIR, ExperimentPaths
from .normalize import normalize

ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
LETTER = re.compile(r"[^\W\d_]")
TAG = re.compile(r"<\s*/?\s*[a-zA-Z][^<>]{0,300}>")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
BAD_CODEPOINTS = re.compile("[�-\U000f0000-\U0010ffff￰-￼]")
MOJIBAKE = re.compile("[ØÙÚÛ][\u0080-¿]")  # UTF-8 Arabic read as Latin-1
CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
SPACES = re.compile(r"[ \t  - 　]+")
BLANKS = re.compile(r"\n\s*\n+")
DEDUP_STRIP = re.compile(r"[\W_]+")

EOT = "<|endoftext|>"


def iter_a1_docs(path: Path) -> Iterator[str]:
    """Assignment 01 files: each document followed by <|endoftext|>."""
    buf: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if EOT in line:
                head, _, _ = line.partition(EOT)
                buf.append(head)
                doc = "".join(buf).strip()
                if doc:
                    yield doc
                buf = []
            else:
                buf.append(line)
    tail = "".join(buf).strip()
    if tail:
        yield tail


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def fix_mojibake(text: str) -> tuple[str, bool]:
    if len(MOJIBAKE.findall(text)) < 3:
        return text, False
    try:
        return text.encode("latin-1").decode("utf-8"), True
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text, False


def strip_markup(text: str) -> str:
    text = HTML_COMMENT.sub(" ", text)
    text = TAG.sub(" ", text)
    return html.unescape(text)


def clean_urdu(text: str, stats: Counter) -> str:
    text, fixed = fix_mojibake(text)
    stats["urdu_mojibake_fixed"] += fixed
    before = len(text)
    text = strip_markup(text)
    text = BAD_CODEPOINTS.sub("", text)
    text = text.encode("utf-8", "ignore").decode("utf-8")  # drops lone surrogates
    stats["urdu_markup_chars_removed"] += before - len(text)
    text = normalize(text)
    kept = []
    for line in text.split("\n"):
        letters = LETTER.findall(line)
        if letters and len(ARABIC.findall(line)) / len(letters) >= 0.5:
            kept.append(line)
        elif line.strip():
            stats["urdu_lines_dropped_non_urdu"] += 1
    return "\n".join(kept).strip()


def clean_english(text: str, stats: Counter) -> str:
    before = len(text)
    text = unicodedata.normalize("NFC", strip_markup(text))
    text = BAD_CODEPOINTS.sub("", text)
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = CONTROL.sub("", text.replace("\r", ""))
    text = SPACES.sub(" ", text)
    text = BLANKS.sub("\n\n", text)
    stats["english_markup_chars_removed"] += before - len(text)
    return text.strip()


def dedup_key(text: str) -> str:
    return hashlib.md5(DEDUP_STRIP.sub("", text.lower()).encode()).hexdigest()


class Deduper:
    def __init__(self):
        self.seen: set[str] = set()

    def first(self, text: str) -> bool:
        k = dedup_key(text)
        if k in self.seen:
            return False
        self.seen.add(k)
        return True


def _process(docs: Iterable[str], lang: str, min_words: int, dedup: Deduper, stats: Counter,
             split: str, limit: int | None) -> Iterator[str]:
    cleaner = clean_urdu if lang == "urdu" else clean_english
    n = 0
    for raw in docs:
        if limit is not None and n >= limit:
            break
        stats[f"{lang}_{split}_docs_in"] += 1
        stats[f"{lang}_{split}_bytes_in"] += len(raw.encode())
        text = cleaner(raw, stats)
        if len(text.split()) < min_words:
            stats[f"{lang}_{split}_dropped_short"] += 1
            continue
        if not dedup.first(text):
            stats[f"{lang}_{split}_dropped_duplicate"] += 1
            continue
        stats[f"{lang}_{split}_docs_out"] += 1
        stats[f"{lang}_{split}_bytes_out"] += len(text.encode())
        stats[f"{lang}_{split}_words_out"] += len(text.split())
        n += 1
        yield text


def _write(path: Path, texts: Iterable[str], source: str) -> int:
    n = 0
    with path.open("w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"{source}-{i}", "text": t}, ensure_ascii=False) + "\n")
            n += 1
    return n


def _urdu_streams(cfg: ExperimentConfig):
    u = cfg.data.urdu
    if u.kind == "a1_drive":
        d = RAW_DIR / "a1_urdu"
        keep = int(u.train_keep_percent * 100)  # out of 10,000 md5 buckets
        train = (t for t in iter_a1_docs(d / "train.txt")
                 if int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % 10_000 < keep)
        return iter_a1_docs(d / "val.txt"), iter_a1_docs(d / "test.txt"), train
    # Wikipedia fallback: a fixed hash split by article id
    rows = list(iter_jsonl(RAW_DIR / "hf_wikipedia_ur.jsonl"))
    bucket = lambda r: int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 100
    return ((r["text"] for r in rows if bucket(r) == 0), (r["text"] for r in rows if bucket(r) == 1),
            (r["text"] for r in rows if bucket(r) >= 2))


def build_clean_corpus(cfg: ExperimentConfig, paths: ExperimentPaths) -> dict:
    out = paths.data / "clean"
    out.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    d = cfg.data

    # Urdu: held-out first so that it wins deduplication
    dedup = Deduper()
    val_docs, test_docs, train_docs = _urdu_streams(cfg)
    counts = {}
    for split, docs, limit in (("val", val_docs, d.urdu.max_heldout_docs),
                               ("test", test_docs, d.urdu.max_heldout_docs),
                               ("train", train_docs, d.urdu.max_train_docs)):
        counts[f"urdu_{split}"] = _write(out / f"urdu_{split}.jsonl",
                                         _process(docs, "urdu", d.min_words, dedup, stats, split, limit), f"ur-{split}")

    # English: FineWeb documents in stream order; the last heldout_docs are held out
    e = d.english
    rows = [r["text"] for r in iter_jsonl(RAW_DIR / f"fineweb_en_{e.train_docs + e.heldout_docs}.jsonl")]
    held, train = rows[e.train_docs:], rows[:e.train_docs]
    random.Random(cfg.seed).shuffle(held)
    half = len(held) // 2
    dedup = Deduper()
    for split, docs in (("val", held[:half]), ("test", held[half:]), ("train", train)):
        counts[f"english_{split}"] = _write(out / f"english_{split}.jsonl",
                                            _process(docs, "english", d.min_words, dedup, stats, split, None), f"en-{split}")

    result = {"documents": counts, "steps": dict(sorted(stats.items()))}
    (out / "clean_stats.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
