"""Upload merged models to the Hugging Face Hub with a model card built from the
experiment's own numbers. Needs HF_TOKEN (or `hf auth login`)."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import ExperimentConfig
from ..paths import ExperimentPaths


def _card(cfg: ExperimentConfig, paths: ExperimentPaths, run: str, repo: str) -> str:
    ppl = {}
    for m in ("base", "instruct", run):
        f = paths.outputs / "ppl" / f"{m}.json"
        if f.exists():
            ppl[m] = json.loads(f.read_text())
    rows = "\n".join(f"| {m} | {r['urdu']['ppl']:.2f} | {r['english']['ppl']:.2f} |" for m, r in ppl.items())
    table = f"| Model | Urdu PPL (test) | English PPL (test) |\n|---|---:|---:|\n{rows}" if rows else ""
    kind = "SFT" if any(r.name == run for r in cfg.sft_runs) else "CPT"
    return f"""---
language: [ur, en]
license: apache-2.0
base_model: {cfg.base_model}
tags: [urdu, bilingual, qwen2, continual-pretraining, sft]
---

# {repo.split('/')[-1]}

Bilingual Urdu-English assistant adapted from [{cfg.base_model}](https://huggingface.co/{cfg.base_model})
by continual pre-training on Urdu text with an English replay buffer, then supervised fine-tuning in
ChatML. This checkpoint is the `{run}` run ({kind}) of experiment `{cfg.name}`.
CS-417 (Large Language Models) semester project, NUST SEECS.

{table}

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
msgs = [{{"role": "user", "content": "پاکستان کا قومی شاعر کون ہے؟"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=128)[0][ids.shape[1]:], skip_special_tokens=True))
```

Limitations: a 0.5B model hallucinates facts, especially on Urdu topics that are rare on the web,
and can drift between Urdu and English. Do not use it for medical, legal or financial advice.
"""


def publish(cfg: ExperimentConfig, paths: ExperimentPaths, run: str, repo: str, private: bool = True) -> dict:
    from huggingface_hub import HfApi

    folder = paths.model_dir(run)
    if not (folder / "config.json").exists():
        raise SystemExit(f"{run} has no merged model at {folder}")
    (folder / "README.md").write_text(_card(cfg, paths, run, repo))
    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True)
    info = api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"{cfg.name}/{run}")
    return {"repo": repo, "run": run, "private": private, "commit": getattr(info, "oid", None)}
