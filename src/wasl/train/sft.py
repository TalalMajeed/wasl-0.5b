"""Stage 3: supervised fine-tuning in ChatML, loss on the assistant turn only.

`init` is "base" (direct SFT of Qwen2.5-0.5B, the control for question 2) or
the name of a CPT run (CPT followed by SFT)."""
from __future__ import annotations

import json

from ..chat import apply_wasl_template, stop_token_ids
from ..config import ExperimentConfig, resolve_model
from ..paths import ExperimentPaths
from .common import (last_checkpoint, load_model, merge_and_save, save_log_history, trainable_parameters,
                     training_arguments)


def train_sft(cfg: ExperimentConfig, paths: ExperimentPaths, run_name: str) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    run = cfg.sft_run(run_name)
    t = cfg.sft
    init = resolve_model(cfg, paths, run.init)
    tok = AutoTokenizer.from_pretrained(init)
    apply_wasl_template(tok)

    sft_dir = paths.data / "sft"
    ds = load_dataset("json", data_files={"train": str(sft_dir / "train.jsonl"), "val": str(sft_dir / "val.jsonl")})
    ds = ds.select_columns(["prompt", "completion"])

    model = load_model(init, t)
    params = trainable_parameters(model)
    ckpt_dir = paths.checkpoints / run.name
    args = SFTConfig(**training_arguments(t, ckpt_dir, cfg.seed, n_eval=True),
                     max_length=cfg.data.sft_max_tokens, packing=False, completion_only_loss=True,
                     eos_token="<|im_end|>", pad_token=tok.pad_token)
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok)
    resume = last_checkpoint(ckpt_dir)
    step0 = ckpt_dir / "step0_eval.json"
    if resume is None or not step0.exists():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        step0.write_text(json.dumps({**trainer.evaluate(), "step": 0}))
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.state.log_history.insert(0, json.loads(step0.read_text()))
    final = trainer.evaluate()

    out = paths.outputs / "train" / run.name
    summary = {"run": run.name, "kind": "sft", "init": run.init, "train_examples": len(ds["train"]),
               "parameters": params, "train_runtime_s": round(result.metrics.get("train_runtime", 0), 1),
               "final_eval": {k: round(v, 4) for k, v in final.items() if k.endswith("_loss")},
               "hyperparameters": json.loads(t.model_dump_json())}
    save_log_history(trainer, out / "log_history.json", {"summary": summary})
    model_dir = paths.model_dir(run.name)
    merge_and_save(trainer.model, tok, model_dir)
    _write_generation_config(model_dir, tok)
    return summary


def _write_generation_config(model_dir, tok) -> None:
    from transformers import GenerationConfig

    GenerationConfig(eos_token_id=stop_token_ids(tok), pad_token_id=tok.pad_token_id, do_sample=False,
                     repetition_penalty=1.1, max_new_tokens=512).save_pretrained(model_dir)
