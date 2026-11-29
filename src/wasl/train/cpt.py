"""Stage 2: continual pre-training (next-token prediction on a packed Urdu-English mix).

Validation loss is logged separately on held-out Urdu and English blocks, so
the curves show Urdu gain and English forgetting while training runs."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import ExperimentConfig
from ..paths import ExperimentPaths
from .common import (last_checkpoint, load_model, merge_and_save, save_log_history, trainable_parameters,
                     training_arguments)


class BlockDataset(Dataset):
    def __init__(self, blocks: np.ndarray):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        ids = torch.from_numpy(np.asarray(self.blocks[i], dtype=np.int64))
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}


def train_cpt(cfg: ExperimentConfig, paths: ExperimentPaths, run_name: str) -> dict:
    from transformers import AutoTokenizer, Trainer, TrainingArguments, default_data_collator

    run = cfg.cpt_run(run_name)
    t = cfg.cpt
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    train_ds = BlockDataset(np.load(paths.data / "cpt" / f"{run.name}.npy", mmap_mode="r"))
    eval_ds = {lang: BlockDataset(np.load(paths.data / "heldout" / f"{lang}_val.npy")[: t.eval_blocks])
               for lang in ("urdu", "english")}

    model = load_model(cfg.base_model, t)
    params = trainable_parameters(model)
    ckpt_dir = paths.checkpoints / run.name
    args = TrainingArguments(**training_arguments(t, ckpt_dir, cfg.seed, n_eval=True))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=default_data_collator)
    resume = last_checkpoint(ckpt_dir)
    step0 = ckpt_dir / "step0_eval.json"  # validation loss before CPT, the first point of the curves
    if resume is None or not step0.exists():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        step0.write_text(json.dumps({**trainer.evaluate(), "step": 0}))
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.state.log_history.insert(0, json.loads(step0.read_text()))
    final = trainer.evaluate()

    out = paths.outputs / "train" / run.name
    summary = {"run": run.name, "kind": "cpt", "urdu_share": run.urdu_share, "init": cfg.base_model,
               "train_blocks": len(train_ds), "train_tokens": len(train_ds) * cfg.data.seq_len,
               "parameters": params, "train_runtime_s": round(result.metrics.get("train_runtime", 0), 1),
               "final_eval": {k: round(v, 4) for k, v in final.items() if k.endswith("_loss")},
               "hyperparameters": json.loads(t.model_dump_json())}
    save_log_history(trainer, out / "log_history.json", {"summary": summary})
    merge_and_save(trainer.model, tok, paths.model_dir(run.name))
    return summary
