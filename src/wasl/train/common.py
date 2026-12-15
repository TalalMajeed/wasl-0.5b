"""What CPT and SFT share: device and precision choice, LoRA, saving, loss logs."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ..config import TrainConfig


def precision() -> dict:
    """bf16 on Ampere+ GPUs, fp16 autocast on older GPUs (T4), fp32 on MPS and CPU."""
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return {"bf16": True, "fp16": False, "load_dtype": torch.bfloat16}
        return {"bf16": False, "fp16": True, "load_dtype": torch.float32}
    return {"bf16": False, "fp16": False, "load_dtype": torch.float32}


def load_model(name_or_path: str, train: TrainConfig):
    from transformers import AutoModelForCausalLM

    prec = precision()
    dtype = prec["load_dtype"] if train.method == "lora" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype, attn_implementation="sdpa")
    if train.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    if train.method == "lora":
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=train.lora.r, lora_alpha=train.lora.alpha, lora_dropout=train.lora.dropout,
            target_modules=train.lora.target_modules, task_type="CAUSAL_LM"))
    return model


def trainable_parameters(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "percent": round(100 * trainable / total, 3)}


def training_arguments(train: TrainConfig, output_dir: Path, seed: int, n_eval: bool, **extra) -> dict:
    prec = precision()
    return dict(
        output_dir=str(output_dir),
        learning_rate=train.learning_rate,
        lr_scheduler_type=train.lr_scheduler,
        warmup_ratio=train.warmup_ratio,
        weight_decay=train.weight_decay,
        num_train_epochs=train.epochs,
        max_steps=train.max_steps,
        per_device_train_batch_size=train.per_device_batch_size,
        per_device_eval_batch_size=train.per_device_batch_size,
        gradient_accumulation_steps=train.grad_accum,
        logging_steps=train.logging_steps,
        eval_strategy="steps" if n_eval else "no",
        eval_steps=train.eval_steps,
        save_strategy="steps",
        save_steps=train.save_steps,
        save_total_limit=train.save_total_limit,
        bf16=prec["bf16"],
        fp16=prec["fp16"],
        seed=seed,
        data_seed=seed,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        **extra,
    )


def last_checkpoint(output_dir: Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    return get_last_checkpoint(str(output_dir)) if output_dir.exists() else None


def merge_and_save(model, tokenizer, out_dir: Path) -> None:
    """Merge LoRA into the weights and save a plain bf16 model (what every later step loads)."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.config.use_cache = True
    model = model.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)


def save_log_history(trainer, path: Path, extra: dict | None = None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"log_history": trainer.state.log_history, **(extra or {})}
    path.write_text(json.dumps(data, indent=2))
    return data
