#!/usr/bin/env python3
"""
train_tokenizer.py - train the byte-level BPE tokenizer on train.txt.

    python -m wasl.tokenizer.train_tokenizer --input data/clean/train.txt --vocab-size 50000 \
        --out src/wasl/tokenizer/urdu_bpe_50k.json --workers 10

Pre-token counting is parallelised over documents (the <|endoftext|> boundary
is where the tokenizer itself splits, so this cannot change the result); the
merge loop is the single-process fast trainer in bpe.py.
The wall-clock time and machine description are written to
evidence/train_log.txt and printed.
"""
import argparse, json, os, platform, subprocess, sys, time
from collections import Counter
from multiprocessing import Pool

from wasl.tokenizer.bpe import BPETokenizer, SPECIAL  # noqa: E402

_tok = BPETokenizer()


def count_chunk(chunk: str) -> Counter:
    return _tok.word_counts(chunk)


def machine_info():
    info = {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        info["ram_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30)
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/clean/train.txt")
    ap.add_argument("--vocab-size", type=int, default=50000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdu_bpe_50k.json"))
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--log", default="evidence/train_log.txt")
    args = ap.parse_args()

    t_start = time.time()
    print("reading", args.input, flush=True)
    text = open(args.input, encoding="utf-8").read()
    n_bytes = len(text.encode("utf-8"))
    docs = text.split(SPECIAL)
    del text
    print(f"{n_bytes/1e6:.1f} MB, {len(docs)} documents; counting pre-tokens with {args.workers} workers", flush=True)
    step = max(1, len(docs) // (args.workers * 8))
    chunks = [SPECIAL.join(docs[i:i + step]) for i in range(0, len(docs), step)]
    del docs
    counts = Counter()
    with Pool(args.workers) as pool:
        for c in pool.imap_unordered(count_chunk, chunks):
            counts.update(c)
    del chunks
    t_count = time.time() - t_start
    total_pretokens = sum(counts.values())
    print(f"{len(counts)} distinct pre-tokens, {total_pretokens} total; counting took {t_count:.0f}s", flush=True)

    tok = BPETokenizer()
    t0 = time.time()
    tok.train_from_counts(counts, args.vocab_size, verbose=True)
    t_merge = time.time() - t0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok.save(args.out)
    total = time.time() - t_start
    log = {
        "input": args.input, "input_bytes": n_bytes, "vocab_size": tok.vocab_size, "num_merges": len(tok.merges),
        "distinct_pretokens": len(counts), "total_pretokens": total_pretokens,
        "seconds_counting": round(t_count, 1), "seconds_merging": round(t_merge, 1), "seconds_total": round(total, 1),
        "machine": machine_info(), "output": args.out,
    }
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    with open(args.log, "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    print(f"DONE: {len(tok.merges)} merges, vocab {tok.vocab_size}, {total/3600:.2f} h wall-clock", flush=True)


if __name__ == "__main__":
    main()
