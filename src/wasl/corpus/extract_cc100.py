#!/usr/bin/env python3
"""
extract_cc100.py - stream the CC-100 Urdu file (ur.txt.xz) and keep a
deterministic hash-based sample of documents.

    python -m wasl.corpus.extract_cc100 data/raw/cc100_ur.txt.xz data/raw/cc100_ur.jsonl --keep-percent 12

CC-100 format: one paragraph per line, documents separated by blank lines.
A document is kept when  md5(doc) % 100 < keep_percent, so the sample covers
the whole file and is reproducible.  The totals of the full file are printed
for the data card.
"""
import argparse, hashlib, json, lzma, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--keep-percent", type=int, default=12)
    args = ap.parse_args()
    n_docs = n_kept = 0
    bytes_total = bytes_kept = 0
    buf = []
    with lzma.open(args.src, "rt", encoding="utf-8", errors="replace") as f, open(args.dst, "w", encoding="utf-8") as out:
        def flush():
            nonlocal n_docs, n_kept, bytes_total, bytes_kept
            if not buf:
                return
            doc = "\n".join(buf); buf.clear()
            n_docs += 1; b = len(doc.encode("utf-8")); bytes_total += b
            h = int(hashlib.md5(doc.encode("utf-8")).hexdigest()[:8], 16)
            if h % 100 < args.keep_percent:
                n_kept += 1; bytes_kept += b
                out.write(json.dumps({"url": f"cc100:doc{n_docs}", "title": "", "text": doc}, ensure_ascii=False) + "\n")
            if n_docs % 200000 == 0:
                print(f"docs={n_docs} kept={n_kept} seen={bytes_total/1e9:.2f} GB kept={bytes_kept/1e6:.0f} MB", flush=True)
        for line in f:
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line)
            else:
                flush()
        flush()
    print(f"DONE docs={n_docs} kept={n_kept} seen_bytes={bytes_total} kept_bytes={bytes_kept}")


if __name__ == "__main__":
    main()
