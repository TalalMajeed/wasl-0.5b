"""Train a short, offline, completion-only LoRA pilot with four looped Qwen2 layers."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import re
import time
import unicodedata

from peft import LoraConfig, get_peft_model
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from wasl.paths import ROOT
from wasl.prefill_loop import loop_qwen2_layers

BENCHMARK = ROOT / "experiments/wasl-source-check"
CHECKPOINT = ROOT / "experiments/wasl-v1-stop/models/sft_cpt_u75"
LAYERS = (10, 11, 12, 13)
DAMPING = 0.5
SEED = 42
BATCH = 16
MICROBATCH = 4
RANK = 16
LEARNING_RATE = 5e-5
STOP_WEIGHT = 3.0


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalized(text):
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def validate_training_rows(rows, stop_id):
    labels = read_rows(BENCHMARK / "key_facts_v1.jsonl")
    passages = [normalized(" ".join(row["source_sentences"])) for row in labels]
    assert len(labels) == len(set(passages)) == 60
    for row in rows:
        assert row["ids"][-1] == stop_id and 0 < row["start"] < len(row["ids"])
        prompt = normalized(row["prompt"])
        if any(passage in prompt for passage in passages):
            raise ValueError(f"Held-out passage found in training row {row['source_id']}")


def microbatch_loss(model, batch, tokenizer, stop_id, device):
    max_len = max(len(row["ids"]) for row in batch)
    inputs, masks, positions, targets = [], [], [], []
    for i, row in enumerate(batch):
        ids = row["ids"]
        pad = max_len - len(ids)
        inputs.append(ids + [tokenizer.pad_token_id] * pad)
        masks.append([1] * len(ids) + [0] * pad)
        positions.extend(i * max_len + j - 1 for j in range(row["start"], len(ids)))
        targets.extend(ids[row["start"]:])
    kwargs = {"device": device, "dtype": torch.long}
    hidden = model.model(input_ids=torch.tensor(inputs, **kwargs),
                         attention_mask=torch.tensor(masks, **kwargs), use_cache=False).last_hidden_state
    chosen = hidden.reshape(-1, hidden.size(-1))[torch.tensor(positions, **kwargs)]
    labels = torch.tensor(targets, **kwargs)
    logits = model.get_output_embeddings()(chosen).float()
    losses = F.cross_entropy(logits, labels, reduction="none")
    weights = torch.where(labels == stop_id, STOP_WEIGHT, 1.0)
    return (losses * weights).sum() / weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    adapter = output / "adapter"
    if adapter.exists():
        raise SystemExit(f"An adapter already exists at {adapter}")
    if not torch.backends.mps.is_available():
        raise SystemExit("This pilot requires the laptop's MPS GPU")
    device = torch.device("mps")
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    stop_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = read_rows(args.train)
    if len(rows) != 1024:
        raise ValueError("Expected the frozen 1,024-example bilingual pilot mix")
    validate_training_rows(rows, stop_id)
    random.Random(SEED).shuffle(rows)
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    model.config.use_cache = False
    adapted = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(LAYERS), layers_pattern="layers", task_type="CAUSAL_LM",
    )).train()
    weights = [parameter for parameter in adapted.parameters() if parameter.requires_grad]
    assert weights and all("lora_" in name and any(f".layers.{i}." in name for i in LAYERS)
                           for name, parameter in adapted.named_parameters() if parameter.requires_grad)
    steps = len(rows) // BATCH
    optimizer = torch.optim.AdamW(weights, lr=LEARNING_RATE, weight_decay=0, foreach=False)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 4, steps)
    checkpoint_weights = CHECKPOINT / "model.safetensors"
    with checkpoint_weights.open("rb") as stream:
        checkpoint_hash = file_digest(stream, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": checkpoint_hash,
        "train_sha256": sha256(args.train.read_bytes()).hexdigest(),
        "examples": len(rows), "language_task_counts": dict(Counter(r["language"] + "/" + r["category"] for r in rows)),
        "trainable_parameters": sum(p.numel() for p in weights), "device": str(device), "seed": SEED,
        "layers": LAYERS, "passes": 2, "damping": DAMPING, "lora_rank": RANK, "lora_alpha": 2 * RANK,
        "lora_dropout": 0.05, "learning_rate": LEARNING_RATE, "steps": steps, "warmup_steps": 4,
        "batch_size": BATCH, "microbatch_size": MICROBATCH, "eos_loss_weight": STOP_WEIGHT,
        "forward": "cache-free causal teacher forcing with the loop active on every training example",
    }
    print(f"MPS training: {steps} updates, {len(rows)} examples, {metadata['trainable_parameters']:,} trainable parameters.",
          flush=True)
    started = time.monotonic()
    curve = output / "training-curve.jsonl"
    with curve.open("w", encoding="utf-8", buffering=1) as stream, loop_qwen2_layers(
        model, LAYERS, DAMPING, training=True
    ) as trace:
        for step in range(1, steps + 1):
            batch = sorted(rows[(step - 1) * BATCH:step * BATCH], key=lambda row: len(row["ids"]))
            optimizer.zero_grad(set_to_none=True)
            value = 0.0
            for offset in range(0, BATCH, MICROBATCH):
                trace.looped_layers.clear()
                loss = microbatch_loss(model, batch[offset:offset + MICROBATCH], tokenizer, stop_id, device)
                assert trace.looped_layers == list(LAYERS)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at step {step}")
                (loss / (BATCH // MICROBATCH)).backward()
                value += loss.detach().item() / (BATCH // MICROBATCH)
            grad = torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True).item()
            if step == 1 and grad <= 0:
                raise RuntimeError("The adapter received no gradient")
            optimizer.step()
            scheduler.step()
            elapsed = time.monotonic() - started
            stream.write(json.dumps({"step": step, "loss": value, "grad_norm": grad, "elapsed_seconds": elapsed}) + "\n")
            if step <= 2 or step % 8 == 0:
                print(f"{step}/{steps}  loss {value:.3f}  elapsed {elapsed:.0f}s", flush=True)
    with checkpoint_weights.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == checkpoint_hash
    adapted.save_pretrained(adapter, safe_serialization=True)
    metadata["training_seconds"] = round(time.monotonic() - started, 2)
    with (adapter / "adapter_model.safetensors").open("rb") as stream:
        metadata["adapter_sha256"] = file_digest(stream, "sha256").hexdigest()
    (output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved the loop-trained adapter at {adapter}.", flush=True)


if __name__ == "__main__":
    main()
