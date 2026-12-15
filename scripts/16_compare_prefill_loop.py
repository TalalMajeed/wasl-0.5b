"""Compare the original Qwen2 checkpoint with optional looped inference and LoRA."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from wasl.chat import apply_wasl_template
from wasl.eval.common import load_for_inference
from wasl.eval.generate import generate_batch
from wasl.paths import ROOT
from wasl.prefill_loop import loop_qwen2_layers

EXPERIMENT = ROOT / "experiments/wasl-source-check"
DEFAULT_MODEL = ROOT / "experiments/wasl-v1-stop/models/sft_cpt_u75"
LAYERS = (10, 11, 12, 13)
DAMPING = 0.5
LIMIT = 256
PENALTY = 1.1


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(model, tok, device, row, arm):
    initial_start = None
    initial_seconds = None

    def on_entry(*args):
        nonlocal initial_start
        if initial_start is None:
            sync(device)
            initial_start = time.perf_counter()

    def on_exit(*args):
        nonlocal initial_seconds
        if initial_seconds is None:
            sync(device)
            initial_seconds = time.perf_counter() - initial_start

    messages = [[{"role": "user", "content": row["prompt"]}]]
    include_decode = arm in ("decode_loop", "loop_lora")
    scope = (loop_qwen2_layers(model, LAYERS, DAMPING, include_decode=include_decode)
             if arm in ("prefill_loop", "decode_loop", "loop_lora") else nullcontext())
    with scope as trace:
        before = model.model.register_forward_pre_hook(on_entry)
        after = model.model.register_forward_hook(on_exit)
        try:
            sync(device)
            started = time.perf_counter()
            [(answer, finish, tokens)] = generate_batch(model,tok,device,messages,LIMIT,PENALTY)
            elapsed = time.perf_counter() - started
        finally:
            before.remove()
            after.remove()
    assert initial_seconds is not None
    if trace is not None:
        assert trace.looped_layers == list(LAYERS), trace
        expected_decode = 4 * max(0, tokens - (finish == "length"))
        assert trace.cached_decode_layers == (0 if include_decode else expected_decode), (trace, expected_decode)
        assert trace.looped_decode_layers == (expected_decode if include_decode else 0), (trace, expected_decode)
    attempt = {"text":answer,"finish":finish,"tokens":tokens,"seconds":elapsed}
    return {
        "id":row["id"],"language":row["expected_lang"],"arm":arm,
        "kind":"draft","response":answer,"seconds":elapsed,"prefill_backbone_seconds":initial_seconds,
        "calls":1,"generated_tokens":tokens,"all_calls_naturally_stopped":finish=="stop","attempts":[attempt],
        "prefill_layers_doubled":trace.looped_layers if trace else [],
        "ordinary_decode_layer_calls":trace.cached_decode_layers if trace else None,
        "doubled_decode_layer_calls":trace.looped_decode_layers if trace else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-decode", action="store_true", help="Add prefill plus decode looping as a third arm")
    parser.add_argument("--loop-adapter", type=Path, help="Compare an adapter trained by scripts/17_train_loop_lora.py")
    parser.add_argument("--native-adapter", type=Path, help="Evaluate the saved native-depth quality pilot adapter")
    parser.add_argument("--reuse-loop-answers", type=Path, help="Reuse the baseline and loop-trained rows from this run")
    args = parser.parse_args()
    if sum((args.include_decode, args.loop_adapter is not None, args.native_adapter is not None)) > 1:
        parser.error("Choose one of --include-decode, --loop-adapter, or --native-adapter")
    if bool(args.native_adapter) != bool(args.reuse_loop_answers):
        parser.error("--native-adapter and --reuse-loop-answers must be used together")
    checkpoint = args.model.resolve()
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"Local checkpoint weights are missing from {checkpoint}")
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file,"sha256").hexdigest()
    prompts = (EXPERIMENT/"prompts_v1.jsonl").read_bytes()
    rows = [json.loads(line) for line in prompts.splitlines() if line.strip()]
    assert Counter(r["expected_lang"] for r in rows) == {"ur":30, "en":30}
    assert len({r["id"] for r in rows})==60
    model,tok,device = load_for_inference(str(checkpoint))
    apply_wasl_template(tok)
    adapted = None
    training = None
    native_training = None
    reused_rows = {}
    measured_arms = None
    if args.loop_adapter is not None:
        from peft import PeftModel

        training = json.loads((args.loop_adapter.parent / "training.json").read_text())
        with (args.loop_adapter / "adapter_model.safetensors").open("rb") as file:
            adapter_digest = hashlib.file_digest(file, "sha256").hexdigest()
        if (training["checkpoint_sha256"] != digest or training["adapter_sha256"] != adapter_digest
                or tuple(training["layers"]) != LAYERS or training["damping"] != DAMPING or training["passes"] != 2):
            raise ValueError("The adapter does not match the checkpoint or loop settings")
        adapted = PeftModel.from_pretrained(model, args.loop_adapter).eval()
        model = adapted.get_base_model()
        arms = ("single", "decode_loop", "loop_lora")
    elif args.native_adapter is not None:
        from peft import PeftModel

        prior = json.loads(args.reuse_loop_answers.with_suffix(".metadata.json").read_text())
        if (prior["checkpoint_sha256"] != digest or prior["prompt_sha256"] != hashlib.sha256(prompts).hexdigest()
                or prior["new_token_limit"] != LIMIT or prior["repetition_penalty"] != PENALTY
                or prior["device"] != str(device) or tuple(prior["zero_based_layers"]) != LAYERS
                or prior["damping"] != DAMPING or prior["passes"] != 2):
            raise ValueError("Reused answers do not match the current benchmark settings")
        training = prior["adapter_training"]
        native_training = json.loads((args.native_adapter.parent / "run.json").read_text())
        if (Path(native_training["base"]).resolve() != checkpoint
                or native_training["train_sha256"] != training["train_sha256"]):
            raise ValueError("The saved adapter uses a different checkpoint or training set")
        adapter_weights = args.native_adapter / "adapter_model.safetensors"
        with adapter_weights.open("rb") as file:
            native_training["adapter_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        with args.reuse_loop_answers.open(encoding="utf-8") as file:
            reused = [record for line in file if (record := json.loads(line))["arm"] in ("single", "loop_lora")]
        reused_rows = {(record["id"], record["arm"]): record for record in reused}
        if len(reused) != 120 or set(reused_rows) != {
            (row["id"], arm) for row in rows for arm in ("single", "loop_lora")
        }:
            raise ValueError("The prior run must contain one unchanged and one loop-trained answer per prompt")
        adapted = PeftModel.from_pretrained(model, args.native_adapter).eval()
        model = adapted.get_base_model()
        arms = ("single", "native_lora", "loop_lora")
        measured_arms = ("native_lora",)
    else:
        arms = ("single", "prefill_loop", "decode_loop") if args.include_decode else ("single", "prefill_loop")

    def run_arm(row, arm):
        scope = adapted.disable_adapter() if adapted is not None and arm not in ("loop_lora", "native_lora") else nullcontext()
        with scope:
            return measure(model, tok, device, row, arm)

    measured_arms = measured_arms or arms
    print(f"Running {len(measured_arms)} modes on {device}.",flush=True)
    warmup = {"id": "warmup", "expected_lang": "en", "prompt": "Write one complete sentence about a garden."}
    for arm in measured_arms:
        run_arm(warmup, arm)
    output=args.output
    output.parent.mkdir(parents=True,exist_ok=True)
    pending=output.with_suffix(".pending")
    with pending.open("w",encoding="utf-8") as stream:
        for i,row in enumerate(rows,1):
            offset = (i - 1) % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                result = reused_rows.get((row["id"], arm)) or run_arm(row, arm)
                stream.write(json.dumps(result,ensure_ascii=False)+"\n")
            stream.flush()
            if i==1 or i%5==0:
                print(f"{i}/60 matched prompts",flush=True)
    pending.replace(output)
    with weights.open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest()==digest
    if native_training is not None:
        with adapter_weights.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == native_training["adapter_sha256"]
    output.with_suffix(".metadata.json").write_text(json.dumps({
        "device":str(device),"checkpoint":str(checkpoint),"checkpoint_sha256":digest,
        "prompt_sha256":hashlib.sha256(prompts).hexdigest(),"new_token_limit":LIMIT,
        "repetition_penalty":PENALTY,"arms":list(arms),"zero_based_layers":list(LAYERS),
        "passes":2,"damping":DAMPING,"cache_policy":"commit the first substep only",
        "decode_policy": {arm: ("two damped passes over the same history" if arm in ("decode_loop", "loop_lora")
                                else "single native pass") for arm in arms},
        "timing": ("warmed batch size 1, with unchanged and loop-trained timings from an earlier run"
                   if native_training is not None else "warmed batch size 1, rotated order"),
        **({"adapter_training": training} if training is not None else {}),
        **({"native_adapter_training": native_training,
            "reused_answers": str(args.reuse_loop_answers.resolve())} if native_training is not None else {}),
    },indent=2)+"\n")
    print(f"Verified {len(rows)*len(arms)} responses ({len(reused_rows)} reused) and unchanged weights.",flush=True)


if __name__ == "__main__":
    main()
