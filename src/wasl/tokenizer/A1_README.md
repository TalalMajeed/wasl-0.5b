> **Where Assignment 01 lives now.** It was folded into this repository's `src/`:
> corpus collection and cleaning in `src/wasl/corpus/` (with `DATA_CARD.md` and the Drive link in
> `drive_link.txt`), the normaliser in `src/wasl/data/normalize.py`, the BPE tokenizer and its
> training, encoding and analysis code in `src/wasl/tokenizer/`, and the submitted report in
> `submission/assignment-01-report.pdf`. Commands below use those paths. `scripts/check_fast_vs_reference.py`
> was not part of the submitted archive. The table further down describes the archive as submitted.

# CS 417 (LLM) — Assignment 1: Urdu byte-level BPE tokenizer from scratch

**Muhammad Talal Majeed (CMS 481401) · Saad Khan (CMS 457796)** — NUST SEECS, Spring 2026

## Contents of this archive

| Path | What it is |
|---|---|
| `normalize.py` | Urdu Unicode normaliser, `normalize(text)` (own implementation; run the file for its self-test) |
| `bpe.py` | `BPETokenizer`: pre-tokeniser, reference trainer, fast trainer, `encode`/`decode`, `save`/`load` (run the file for sanity checks) |
| `train_tokenizer.py` | trains the tokenizer on `train.txt` to exactly 50,000 tokens |
| `encode_corpus.py` | encodes `train.txt`/`val.txt` to `train.bin`/`val.bin` (uint16) |
| `scripts/collect_news.py` | sitemap-driven news collector (VOA Urdu, ARY Urdu) — the self-collected ≥ 50 MB |
| `scripts/extract_wikipedia.py` | own wiki-markup stripper for the Wikipedia / Wikisource dumps |
| `scripts/extract_cc100.py` | deterministic md5 sample of CC-100 Urdu |
| `scripts/clean_corpus.py` | normalise → language filter → boilerplate/duplicate removal → 98/1/1 split by document |
| `scripts/check_fast_vs_reference.py` | proves the fast trainer learns the same merges as the reference trainer |
| `scripts/analyze.py` | Part C tokenizer analysis and comparison plots |
| `src/wasl/tokenizer/urdu_bpe_50k.json` | **the tokenizer**: 49,743 merges in order (`merges`, as id pairs; `merges_text` decoded), full vocab, pre-tokenisation pattern |
| `DATA_CARD.md` | data card |
| `report.pdf` | the final report |

**By shared-drive link (too large for the archive):** `data/clean/train.txt` (1,081 MB), `val.txt` (12 MB), `test.txt` (11 MB), `train.bin` (307 MB, 153.6 M uint16 ids), `val.bin` (3.3 MB). (Link to Google Drive in `link.txt`)

Key numbers: corpus 1,104 MB clean / 478,317 documents / 132.3 M words; tokenizer trained in 91.5 s wall-clock on an Apple M4 (10 cores, 16 GB); test.txt needs 1.19 tokens per word (GPT-2: 5.96, GPT-4o o200k_base: 1.64, XLM-R: 1.36).

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install regex numpy tqdm requests beautifulsoup4 lxml matplotlib pypdf   # implementation + collection
pip install tiktoken tokenizers                                             # Part C comparison only
mkdir -p data/external && curl -L -o data/external/xlm-roberta-base.tokenizer.json https://huggingface.co/FacebookAI/xlm-roberta-base/resolve/main/tokenizer.json   # comparison only
```

## Rebuild the tokenizer from train.txt (the exact commands used)

```bash
python -m wasl.tokenizer.train_tokenizer --input data/clean/train.txt --vocab-size 50000 --out src/wasl/tokenizer/urdu_bpe_50k.json --workers 10
python -m wasl.tokenizer.encode_corpus --tokenizer src/wasl/tokenizer/urdu_bpe_50k.json --inputs data/clean/train.txt data/clean/val.txt --out-dir data/clean --workers 10
```

Training is deterministic (ties broken by the greater pair as a tuple of bytes), so re-running reproduces `src/wasl/tokenizer/urdu_bpe_50k.json` byte for byte.

## Rebuild the corpus from scratch (Part A)

```bash
# 1. collect (raw files go to data/raw/, request logs to evidence/)
curl -L -o data/raw/urwiki-latest-pages-articles.xml.bz2 https://dumps.wikimedia.org/urwiki/latest/urwiki-latest-pages-articles.xml.bz2
curl -L -o data/raw/urwikisource-latest-pages-articles.xml.bz2 https://dumps.wikimedia.org/urwikisource/latest/urwikisource-latest-pages-articles.xml.bz2
curl -L -o data/raw/cc100_ur.txt.xz https://data.statmt.org/cc-100/ur.txt.xz
python -m wasl.corpus.extract_wikipedia data/raw/urwiki-latest-pages-articles.xml.bz2 data/raw/wiki_ur.jsonl
python -m wasl.corpus.extract_wikipedia data/raw/urwikisource-latest-pages-articles.xml.bz2 data/raw/wikisource_ur.jsonl
python -m wasl.corpus.extract_cc100 data/raw/cc100_ur.txt.xz data/raw/cc100_ur.jsonl --keep-percent 12
python -m wasl.corpus.collect_news --site voa --target-mb 45 --workers 8
python -m wasl.corpus.collect_news --site ary --target-mb 25 --workers 8
# 2. clean + split  (writes data/clean/{train,val,test}.txt and evidence/clean_stats.json)
python -m wasl.corpus.clean_corpus
```

## Checks and analysis (Parts B and C)

```bash
python -m wasl.data.normalize                       # normaliser self-test
python -m wasl.tokenizer.bpe                             # lossless + toy-corpus sanity checks
python scripts/check_fast_vs_reference.py data/clean/sample_1mb.txt 2000   # identical merges, 1 MB sample
python -m wasl.tokenizer.analyze --tokenizer src/wasl/tokenizer/urdu_bpe_50k.json --train data/clean/train.txt --test data/clean/test.txt --out analysis
```

## Using the tokenizer

```python
from wasl.tokenizer.bpe import BPETokenizer
tok = BPETokenizer.load("src/wasl/tokenizer/urdu_bpe_50k.json")
ids = tok.encode("پاکستان کی قومی زبان اردو ہے۔")      # -> 7 ids
assert tok.decode(ids) == "پاکستان کی قومی زبان اردو ہے۔"
```

`train.bin` / `val.bin` are flat `numpy.uint16` arrays: `np.fromfile("data/clean/train.bin", dtype=np.uint16)`.
