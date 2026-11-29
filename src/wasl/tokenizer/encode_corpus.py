#!/usr/bin/env python3
"""
encode_corpus.py - encode train.txt / val.txt with the trained tokenizer and
save the ids as flat uint16 NumPy arrays (train.bin, val.bin).

    python -m wasl.tokenizer.encode_corpus --tokenizer src/wasl/tokenizer/urdu_bpe_50k.json \
        --inputs data/clean/train.txt data/clean/val.txt --out-dir data/clean --workers 10

The ids are exactly tokenizer.encode(file_text): every document is followed
by id 256 (<|endoftext|>).  Work is split over documents and each worker keeps
its own word -> ids cache (optimisation 3).
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

from wasl.tokenizer.bpe import BPETokenizer, SPECIAL, SPECIAL_ID  # noqa: E402

_tok = None


def _init(path):
    global _tok
    _tok = BPETokenizer.load(path)


def encode_chunk(chunk):
    ids = _tok.encode(chunk)
    return np.asarray(ids, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdu_bpe_50k.json"))
    ap.add_argument("--inputs", nargs="+", default=["data/clean/train.txt", "data/clean/val.txt"])
    ap.add_argument("--out-dir", default="data/clean")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--log", default="evidence/encode_log.json")
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 65536, "uint16 cannot hold this vocabulary"
    log = {"tokenizer": args.tokenizer, "workers": args.workers}
    for path in args.inputs:
        t0 = time.time()
        text = open(path, encoding="utf-8").read()
        n_bytes = len(text.encode("utf-8"))
        docs = text.split(SPECIAL)
        del text
        step = max(1, len(docs) // (args.workers * 16))
        # keep the special token inside the chunks so the joined result equals encode(text)
        chunks = [SPECIAL.join(docs[i:i + step]) for i in range(0, len(docs), step)]
        del docs
        parts = []
        with Pool(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool:
            for i, arr in enumerate(pool.imap(encode_chunk, chunks)):
                if i:
                    parts.append(np.asarray([SPECIAL_ID], dtype=np.uint16))
                parts.append(arr)
        ids = np.concatenate(parts)
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".bin")
        ids.tofile(out)
        dt = time.time() - t0
        print(f"{path}: {n_bytes/1e6:.1f} MB -> {len(ids)} tokens ({n_bytes/len(ids):.2f} bytes/token), "
              f"max id {int(ids.max())}, wrote {out} in {dt:.0f}s", flush=True)
        log[os.path.splitext(os.path.basename(path))[0]] = {"bytes": n_bytes, "tokens": int(len(ids)), "bytes_per_token": n_bytes / len(ids),
                                                            "max_id": int(ids.max()), "seconds": round(dt, 1), "output": out}
    if args.log:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        with open(args.log, "w") as f:
            json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
