#!/usr/bin/env python3
"""
clean_corpus.py - cleaning pipeline: normalise, language-filter, de-duplicate,
split by document (98/1/1, seed 42) and write train/val/test with <|endoftext|>.

    python scripts/clean_corpus.py --out data/clean --stats evidence/clean_stats.json

Steps (counted separately so the data card can report how much each removed):
  1. extract plain text   - done by the collection scripts (JSONL input here)
  2. normalize(text)      - normalize.py
  3. language filter      - drop a line if fewer than 50 % of its letters are in
                            the Arabic script blocks (keeps natural code-mixing)
  4. de-duplication       - (a) boilerplate: a line (<= 300 chars) that occurs in
                            >= 5 different documents is removed everywhere;
                            (b) exact duplicate documents removed (md5 of text)
  5. short documents      - drop documents with < 25 words after cleaning
  6. split by document    - random.Random(42): 98 % train, 1 % val, 1 % test
"""
import argparse, hashlib, json, os, random, re, sys, unicodedata
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from normalize import normalize  # noqa: E402

SOURCES = [  # name, file, keep_fraction (deterministic hash sub-sampling), genre
    ("urwiki", "wiki_ur.jsonl", 1.0, "encyclopedia"),
    ("cc100", "cc100_ur.jsonl", 0.75, "web"),
    ("voa", "scraped_voa.jsonl", 1.0, "news"),
    ("ary", "scraped_ary.jsonl", 1.0, "news"),
    ("wikisource", "wikisource_ur.jsonl", 1.0, "literature"),
]
ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
import regex  # noqa: E402
LETTERS = regex.compile(r"\p{L}")


def urdu_line(line):
    letters = len(LETTERS.findall(line))
    if letters == 0:
        return False
    return len(ARABIC.findall(line)) / letters >= 0.5


def h64(s):
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:16], 16)


def iter_docs(name, path, keep):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            if keep < 1.0 and (h64(d["url"]) % 10000) >= keep * 10000:
                continue
            yield d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "clean"))
    ap.add_argument("--stats", default=os.path.join(ROOT, "evidence", "clean_stats.json"))
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--boilerplate-docs", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    stats = {s[0]: defaultdict(int) for s in SOURCES}
    # ---- pass 1: normalise + language filter, count line document-frequency ----
    print("pass 1: normalise, language filter, line document frequency", flush=True)
    line_df = defaultdict(int)
    docs = []  # (source, text)
    for name, fname, keep, genre in SOURCES:
        st = stats[name]
        path = os.path.join(args.raw, fname)
        for d in iter_docs(name, path, keep):
            raw = d["text"]
            st["docs_raw"] += 1; st["bytes_raw"] += len(raw.encode("utf-8"))
            text = normalize(raw)
            st["bytes_after_normalize"] += len(text.encode("utf-8"))
            kept_lines = []
            for ln in text.split("\n"):
                if urdu_line(ln):
                    kept_lines.append(ln)
                else:
                    st["bytes_removed_langfilter"] += len(ln.encode("utf-8")) + 1
            if not kept_lines:
                st["docs_removed_langfilter"] += 1
                continue
            for ln in set(kept_lines):
                if len(ln) <= 300:
                    line_df[h64(ln)] += 1
            docs.append((name, "\n".join(kept_lines)))
            if st["docs_raw"] % 100000 == 0:
                print(f"  {name}: {st['docs_raw']} docs", flush=True)
        print(f"  {name}: {st['docs_raw']} raw docs, {st['bytes_raw']/1e6:.1f} MB raw", flush=True)

    # ---- pass 2: boilerplate lines, short docs, exact duplicate docs ----
    print("pass 2: boilerplate, short docs, exact duplicates", flush=True)
    seen = set()
    clean = []
    for name, text in docs:
        st = stats[name]
        lines = []
        for ln in text.split("\n"):
            if len(ln) <= 300 and line_df[h64(ln)] >= args.boilerplate_docs:
                st["bytes_removed_boilerplate"] += len(ln.encode("utf-8")) + 1
            else:
                lines.append(ln)
        text = "\n".join(lines)
        nwords = len(text.split())
        if nwords < args.min_words:
            st["docs_removed_short"] += 1; st["bytes_removed_short"] += len(text.encode("utf-8"))
            continue
        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        if h in seen:
            st["docs_removed_duplicate"] += 1; st["bytes_removed_duplicate"] += len(text.encode("utf-8"))
            continue
        seen.add(h)
        st["docs_clean"] += 1; st["bytes_clean"] += len(text.encode("utf-8")); st["words_clean"] += nwords
        clean.append((name, text))
    del docs, line_df, seen

    # ---- split by document ----
    print("split 98/1/1 by document (seed 42)", flush=True)
    rng = random.Random(42)
    rng.shuffle(clean)
    n = len(clean)
    n_val = n_test = max(1, round(n * 0.01))
    splits = {"test": clean[:n_test], "val": clean[n_test:n_test + n_val], "train": clean[n_test + n_val:]}
    totals = {"documents": 0, "bytes": 0, "words": 0}
    unique = set()
    split_stats = {}
    for split, items in splits.items():
        path = os.path.join(args.out, f"{split}.txt")
        b = w = 0
        with open(path, "w", encoding="utf-8") as f:
            for name, text in items:
                f.write(text); f.write("<|endoftext|>\n")
                b += len(text.encode("utf-8")); ws = text.split(); w += len(ws)
                unique.update(ws)
        split_stats[split] = {"documents": len(items), "bytes": b, "words": w}
        totals["documents"] += len(items); totals["bytes"] += b; totals["words"] += w
        print(f"  {split}: {len(items)} docs, {b/1e6:.1f} MB, {w/1e6:.2f} M words", flush=True)
    totals["unique_words"] = len(unique)
    genre_bytes = defaultdict(int)
    for name, fname, keep, genre in SOURCES:
        genre_bytes[genre] += stats[name]["bytes_clean"]
    out = {"sources": {k: dict(v) for k, v in stats.items()}, "keep_fraction": {s[0]: s[2] for s in SOURCES},
           "genre": {s[0]: s[3] for s in SOURCES}, "genre_bytes_clean": dict(genre_bytes),
           "splits": split_stats, "totals": totals,
           "params": {"min_words": args.min_words, "boilerplate_docs": args.boilerplate_docs, "seed": 42}}
    with open(args.stats, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
