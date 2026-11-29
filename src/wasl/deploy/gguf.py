"""Stage 5: GGUF builds for on-device use (llama.cpp), with the cost of each
quantisation level measured as perplexity on the same held-out test text and
generation speed on this machine.

Needs llama.cpp: the `llama-quantize`, `llama-perplexity` and `llama-bench`
binaries on PATH (`brew install llama.cpp` on macOS) and its
convert_hf_to_gguf.py script from a llama.cpp clone (LLAMA_CPP_DIR, default
~/llama.cpp)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..config import ExperimentConfig, resolve_model
from ..paths import ExperimentPaths
from ..runlog import _device


def _llama_cpp_dir() -> Path:
    d = Path(os.environ.get("LLAMA_CPP_DIR", Path.home() / "llama.cpp"))
    if not (d / "convert_hf_to_gguf.py").exists():
        raise SystemExit(f"convert_hf_to_gguf.py not found in {d}. Clone llama.cpp first:\n"
                         f"  git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp\n"
                         f"  pip install -r ~/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt\n"
                         f"or set LLAMA_CPP_DIR to an existing clone.")
    return d


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"{name} not found on PATH; install llama.cpp (macOS: brew install llama.cpp)")
    return path


def _heldout_text(paths: ExperimentPaths, tok, lang: str, out: Path) -> Path:
    blocks = np.load(paths.data / "heldout" / f"{lang}_test.npy")
    out.write_text("\n".join(tok.decode(b) for b in blocks))
    return out


def _ppl(gguf: Path, text: Path, ctx: int) -> float | None:
    r = subprocess.run([_bin("llama-perplexity"), "-m", str(gguf), "-f", str(text), "-c", str(ctx), "--no-warmup"],
                       capture_output=True, text=True)
    m = re.findall(r"Final estimate: PPL = ([\d.]+)", r.stdout + r.stderr)
    return float(m[-1]) if m else None


def _speed(gguf: Path) -> float | None:
    r = subprocess.run([_bin("llama-bench"), "-m", str(gguf), "-p", "0", "-n", "128", "-o", "json"],
                       capture_output=True, text=True)
    try:
        return round(json.loads(r.stdout)[0]["avg_ts"], 1)
    except Exception:
        return None


def build_gguf(cfg: ExperimentConfig, paths: ExperimentPaths, run: str | None = None) -> dict:
    from transformers import AutoTokenizer

    run = run or cfg.quant.model or cfg.report.final_model
    if not run:
        raise SystemExit("say which model to quantise: --run or quant.model in the config")
    src = resolve_model(cfg, paths, run)
    out = paths.models / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    qdir = paths.outputs / "quant"
    qdir.mkdir(parents=True, exist_ok=True)
    f16 = out / f"{run}-f16.gguf"
    if not f16.exists():
        subprocess.run([sys.executable, str(_llama_cpp_dir() / "convert_hf_to_gguf.py"), src,
                        "--outfile", str(f16), "--outtype", "f16"], check=True)
    tok = AutoTokenizer.from_pretrained(src)
    texts = {lang: _heldout_text(paths, tok, lang, qdir / f"{lang}_test.txt") for lang in ("urdu", "english")}
    variants = []
    for qt in cfg.quant.gguf_types:
        path = f16 if qt == "f16" else out / f"{run}-{qt}.gguf"
        if not path.exists():
            subprocess.run([_bin("llama-quantize"), str(f16), str(path), qt.upper()], check=True)
        variants.append({"type": qt, "file": path.name, "size_mb": round(path.stat().st_size / 1e6, 1),
                         "urdu_ppl": _ppl(path, texts["urdu"], cfg.data.seq_len),
                         "english_ppl": _ppl(path, texts["english"], cfg.data.seq_len),
                         "tokens_per_s": _speed(path)})
        print(variants[-1])
    result = {"model": run, "device": _device(), "variants": variants}
    (qdir / "results.json").write_text(json.dumps(result, indent=2))
    return result
