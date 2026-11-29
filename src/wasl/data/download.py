"""Stage 1a: fetch every raw source into data/raw/ (shared by all experiments).

Each download is skipped when its file already exists, so the step is cheap to
re-run and every experiment reads exactly the same bytes."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import ExperimentConfig
from ..paths import RAW_DIR

A1_FILES = ("train.txt", "val.txt", "test.txt")


def _write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    n = 0
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.rename(path)
    return n


def download_a1_corpus(folder_url: str) -> dict:
    """The cleaned Assignment 01 corpus (train/val/test.txt) from its Drive folder."""
    import gdown

    out = RAW_DIR / "a1_urdu"
    out.mkdir(parents=True, exist_ok=True)
    listing = {Path(f.path).name: f.id for f in gdown.download_folder(folder_url, skip_download=True, quiet=True)}
    sizes = {}
    for name in A1_FILES:
        dest = out / name
        if not dest.exists():
            if name not in listing:
                raise SystemExit(f"{name} is not in the Drive folder {folder_url}")
            print(f"downloading {name} from Drive ...")
            gdown.download(id=listing[name], output=str(dest) + ".part", quiet=False)
            Path(str(dest) + ".part").rename(dest)
        sizes[name] = dest.stat().st_size
    return {"a1_urdu_bytes": sizes}


def download_wikipedia_ur(max_docs: int | None) -> dict:
    """Fallback Urdu source: the Hub's Urdu Wikipedia (20231101.ur)."""
    from datasets import load_dataset

    path = RAW_DIR / "hf_wikipedia_ur.jsonl"
    if not path.exists():
        ds = load_dataset("wikimedia/wikipedia", "20231101.ur", split="train")
        n = _write_jsonl(path, ({"id": f"wiki-{r['id']}", "text": r["text"], "source": "wikipedia_ur"} for r in ds))
        print(f"wrote {n} Urdu Wikipedia articles")
    return {"hf_wikipedia_ur": str(path)}


def download_fineweb(cfg: ExperimentConfig) -> dict:
    """English replay buffer: the first N documents of FineWeb sample-10BT (streamed)."""
    from datasets import load_dataset

    e = cfg.data.english
    n_total = e.train_docs + e.heldout_docs
    path = RAW_DIR / f"fineweb_en_{n_total}.jsonl"
    if not path.exists():
        ds = load_dataset(e.dataset, name=e.subset, split="train", streaming=True)

        def rows():
            for i, r in enumerate(ds):
                if i >= n_total:
                    break
                yield {"id": r["id"], "text": r["text"], "source": "fineweb", "url": r.get("url")}

        print(f"streaming {n_total} FineWeb documents ...")
        _write_jsonl(path, rows())
    return {"fineweb": str(path)}


def download_sft_sources(cfg: ExperimentConfig) -> dict:
    """Instruction data: urdu-instruct (Urdu), Aya (Urdu + English), alpaca-cleaned (English)."""
    from datasets import load_dataset

    s = cfg.data.sft
    sft = RAW_DIR / "sft"
    counts = {}
    for split in ("train", "test"):
        p = sft / f"urdu_instruct_{split}.jsonl"
        if not p.exists():
            ds = load_dataset(s.urdu_instruct, split=split)
            _write_jsonl(p, ({"instruction": r["instruction"], "input": "", "output": r["output"],
                              "category": r["category"], "lang": "ur", "source": "urdu-instruct"} for r in ds))
        counts[p.name] = sum(1 for _ in p.open())
    p = sft / "aya_ur_en.jsonl"
    if not p.exists():
        ds = load_dataset(s.aya, split="train")
        ds = ds.filter(lambda r: r["language"] in ("Urdu", "English"))
        _write_jsonl(p, ({"instruction": r["inputs"], "input": "", "output": r["targets"], "category": "aya",
                          "lang": "ur" if r["language"] == "Urdu" else "en", "source": "aya"} for r in ds))
    counts[p.name] = sum(1 for _ in p.open())
    p = sft / "alpaca_cleaned.jsonl"
    if not p.exists():
        ds = load_dataset(s.english, split="train")
        _write_jsonl(p, ({"instruction": r["instruction"], "input": r["input"], "output": r["output"],
                          "category": "alpaca", "lang": "en", "source": "alpaca-cleaned"} for r in ds))
    counts[p.name] = sum(1 for _ in p.open())
    return {"sft_rows": counts}


def download_all(cfg: ExperimentConfig, only: set[str] | None = None) -> dict:
    """only: subset of {"urdu", "english", "sft"}."""
    want = only or {"urdu", "english", "sft"}
    summary = {}
    if "urdu" in want:
        if cfg.data.urdu.kind == "a1_drive":
            summary |= download_a1_corpus(cfg.data.urdu.drive_folder)
        else:
            summary |= download_wikipedia_ur(cfg.data.urdu.max_train_docs)
    if "english" in want:
        summary |= download_fineweb(cfg)
    if "sft" in want:
        summary |= download_sft_sources(cfg)
    return summary
