"""Run the two saved adapters on the original Wasl benchmark and rank all six models."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
from shutil import copyfile
from statistics import mean

from wasl.config import load_config
from wasl.eval.generate import generate_batch, load_prompts
from wasl.eval.judge import RUBRIC, _key, auto_score_all, judge_all
from wasl.paths import ExperimentPaths, PROMPTS_FILE, ROOT

MODELS = {
    "base": "Qwen2.5-0.5B Base",
    "instruct": "Qwen2.5-0.5B-Instruct",
    "sft_cpt_u75": "Wasl CPT → SFT",
    "sft_base": "Wasl direct SFT",
    "native_lora": "Original LoRA",
    "loop_lora": "Loop-trained LoRA",
}
JUDGE = "anthropic:claude-sonnet-5-5"
LAYERS = (10, 11, 12, 13)
DAMPING = 0.5


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write(path, rows):
    pending = path.with_suffix(".pending")
    pending.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    pending.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generation_index(directory, prompts, models):
    index = {}
    for name in models:
        rows = read(directory / f"{name}.jsonl")
        if (len(rows) != 60 or {r["id"] for r in rows} != set(prompts)
                or any(r["model"] != name or r["finish_reason"] not in ("stop", "length") for r in rows)):
            raise ValueError(f"Incomplete or invalid answers for {name}")
        index.update({_key(r["id"], name, r["response"]): r for r in rows})
    return index


def generate(cfg, original, output, prompts, native, loop):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from peft import PeftModel
    from wasl.chat import apply_wasl_template
    from wasl.eval.common import load_for_inference
    from wasl.prefill_loop import loop_qwen2_layers

    source = original.outputs / "generations"
    dest = output.outputs / "generations"
    dest.mkdir(parents=True, exist_ok=True)
    baseline = generation_index(source, prompts, cfg.eval.gen_models)
    prior = read(original.outputs / "judge/verdicts.jsonl")
    if len(prior) != 240 or {r["key"] for r in prior} != set(baseline) or {r["judge"] for r in prior} != {JUDGE}:
        raise ValueError("The four-model Sonnet results do not match the original answers")
    for model in cfg.eval.gen_models:
        copyfile(source / f"{model}.jsonl", dest / f"{model}.jsonl")
    cache = output.outputs / "judge/verdicts.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        copyfile(original.outputs / "judge/verdicts.jsonl", cache)

    weights = original.model_dir("sft_cpt_u75") / "model.safetensors"
    base_hash = sha(weights)
    native_run = json.loads((native.parent / "run.json").read_text())
    loop_run = json.loads((loop.parent / "training.json").read_text())
    if (Path(native_run["base"]).resolve() != weights.parent.resolve()
            or native_run["train_sha256"] != loop_run["train_sha256"]
            or loop_run["checkpoint_sha256"] != base_hash
            or loop_run["adapter_sha256"] != sha(loop / "adapter_model.safetensors")
            or tuple(loop_run["layers"]) != LAYERS or loop_run["damping"] != DAMPING or loop_run["passes"] != 2):
        raise ValueError("Saved adapter provenance does not match the repaired checkpoint and loop settings")
    adapter_hashes = {name: sha(path / "adapter_model.safetensors")
                      for name, path in (("native_lora", native), ("loop_lora", loop))}
    model, tokenizer, device = load_for_inference(str(weights.parent))
    if device.type != "mps":
        raise RuntimeError("Expected laptop MPS to match the original benchmark runtime")
    apply_wasl_template(tokenizer)
    adapted = PeftModel.from_pretrained(model, native, adapter_name="native_lora").eval()
    adapted.load_adapter(loop, adapter_name="loop_lora")
    adapted.eval()
    model = adapted.get_base_model()
    cfg_eval = cfg.eval
    ordered = list(prompts.values())
    for name, adapter_path in (("native_lora", native), ("loop_lora", loop)):
        adapted.set_adapter(name)
        rows = []
        scope = loop_qwen2_layers(model, LAYERS, DAMPING, include_decode=True) if name == "loop_lora" else nullcontext()
        with scope as trace:
            for start in range(0, len(ordered), cfg_eval.gen_batch_size):
                batch = ordered[start:start + cfg_eval.gen_batch_size]
                if trace is not None:
                    trace.looped_layers.clear()
                    trace.looped_decode_layers = 0
                answers = generate_batch(
                    model, tokenizer, device, [[{"role": "user", "content": p["prompt"]}] for p in batch],
                    cfg_eval.max_new_tokens, cfg_eval.repetition_penalty,
                )
                if trace is not None:
                    assert trace.looped_layers == list(LAYERS)
                    assert trace.looped_decode_layers > 0 and trace.cached_decode_layers == 0
                for prompt, (response, finish, tokens) in zip(batch, answers, strict=True):
                    rows.append({"id": prompt["id"], "model": name, "response": response,
                                 "finish_reason": finish, "response_tokens": tokens})
                print(f"{name}: {len(rows)}/60", flush=True)
        assert sha(adapter_path / "adapter_model.safetensors") == adapter_hashes[name]
        write(dest / f"{name}.jsonl", rows)
    assert sha(weights) == base_hash
    metadata = {
        "judge": JUDGE, "rubric_sha256": hashlib.sha256(RUBRIC.encode()).hexdigest(),
        "prompts_sha256": sha(PROMPTS_FILE), "models": list(MODELS), "baseline_experiment": original.name,
        "checkpoint_sha256": base_hash, "adapter_sha256": adapter_hashes, "generation": {
            "device": str(device), "batch_size": cfg_eval.gen_batch_size, "temperature": 0,
            "max_new_tokens": cfg_eval.max_new_tokens, "repetition_penalty": cfg_eval.repetition_penalty,
            "loop": {"layers": list(LAYERS), "passes": 2, "damping": DAMPING, "prefill_and_decode": True},
        },
    }
    (output.root / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_judge_key():
    file = ROOT / ".env"
    if file.is_file():
        for line in file.read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and name.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = value.split("#", 1)[0].strip().strip("\"'")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Anthropic API key is missing from the environment and local .env")


def report(output, prompts, generations):
    verdicts = read(output.outputs / "judge/verdicts.jsonl")
    if len(verdicts) != 360 or {r["key"] for r in verdicts} != set(generations) or {r["judge"] for r in verdicts} != {JUDGE}:
        raise ValueError("Expected one Sonnet verdict for each of the 360 saved responses")
    indexed = {(r["model"], r["id"]): r for r in verdicts}
    results = {}
    for name in MODELS:
        results[name] = {}
        for category in ("all", "qa", "summarization", "translation"):
            for lang in ("all", "ur", "en"):
                pids = [p["id"] for p in prompts.values() if (category == "all" or p["category"] == category)
                        and (lang == "all" or p["lang"] == lang)]
                group = [indexed[name, pid] for pid in pids]
                results[name][f"{category}/{lang}"] = {
                    "n": len(group), "overall": mean(r["overall"] for r in group),
                    **{k: mean(r[k] for r in group) for k in ("correctness", "fluency", "instruction_following")},
                    "language_correct": sum(r["language_correct"] for r in group),
                    "hallucination": sum(r["hallucination"] for r in group),
                    "natural_stops": sum(generations[r["key"]]["finish_reason"] == "stop" for r in group),
                }
    ranking = sorted(MODELS, key=lambda name: results[name]["all/all"]["overall"], reverse=True)
    paired = [indexed[ranking[0], pid]["overall"] - indexed[ranking[1], pid]["overall"] for pid in prompts]
    rng = random.Random(42)
    draws = sorted(mean(rng.choices(paired, k=len(paired))) for _ in range(10000))
    estimate = {"delta": mean(paired), "paired_bootstrap_95": [draws[249], draws[9749]]}
    (output.root / "ranking.json").write_text(json.dumps({"ranking": ranking, "leader_gap": estimate, "models": results}, indent=2) + "\n")
    lines = [
        "# Wasl six-model benchmark", "",
        "All six models answered the same 60 prompts, with 10 QA, 10 summarization, and 10 translation prompts "
        "in each prompt language. Sonnet 5.5 scored each response independently without the model name. "
        "The four previously scored models contributed 240 saved verdicts. Sonnet scored 120 new responses from the "
        "two saved adapters using the same rubric. Both adapters used the repaired CPT → SFT checkpoint. "
        "The loop-trained adapter used the loop at prefill and decode. Neither adapter was retrained.", "",
        "| Rank | Model | Overall /10 | Urdu prompts /10 | English prompts /10 | QA /10 | Summaries /10 | Translation /10 | Natural stops |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, name in enumerate(ranking, 1):
        scores = results[name]
        cells = [f"{scores[k]['overall']:.2f}" for k in ("all/all", "all/ur", "all/en", "qa/all", "summarization/all", "translation/all")]
        lines.append(f"| {rank} | {MODELS[name]} | " + " | ".join(cells) + f" | {scores['all/all']['natural_stops']}/60 |")
    low, high = estimate["paired_bootstrap_95"]
    lines.extend(["", f"The top two averaged a gap of {estimate['delta']:.2f} judge points. "
                  f"The 95% paired bootstrap interval across prompts was {low:+.2f} to {high:+.2f}.",
                  "", "See [full metrics](ranking.json), [generation settings](evaluation.json), and "
                  "[individual judge verdicts](outputs/judge/verdicts.jsonl).", ""])
    (output.root / "ranking.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "judge"))
    parser.add_argument("--output", default="wasl-v1-six-models")
    parser.add_argument("--native", type=Path, default=ROOT / "data/local-runtime/quality-lora/adapter")
    parser.add_argument("--loop", type=Path, default=ROOT / "experiments/wasl-source-check/loop-lora/adapter")
    args = parser.parse_args()
    cfg, original = load_config("wasl-v1-stop")
    output = ExperimentPaths(args.output)
    if output.root == original.root:
        parser.error("Choose a separate output experiment for the six-model comparison")
    prompts = {p["id"]: p for p in load_prompts()}
    assert len(prompts) == 60 and set(Counter((p["lang"], p["category"]) for p in prompts.values()).values()) == {10}
    assert cfg.eval.judge.model == JUDGE
    if args.phase == "generate":
        generate(cfg, original, output, prompts, args.native, args.loop)
        return
    metadata = json.loads((output.root / "evaluation.json").read_text())
    assert metadata["prompts_sha256"] == sha(PROMPTS_FILE)
    assert metadata["rubric_sha256"] == hashlib.sha256(RUBRIC.encode()).hexdigest()
    generations = generation_index(output.outputs / "generations", prompts, MODELS)
    cached = read(output.outputs / "judge/verdicts.jsonl")
    cached_keys = {r["key"] for r in cached}
    baseline_keys = {key for key, row in generations.items() if row["model"] in cfg.eval.gen_models}
    if (len(cached_keys) != len(cached) or (not baseline_keys <= cached_keys <= generations.keys())
            or any(r["judge"] != JUDGE for r in cached)):
        raise ValueError("Judge cache must include the 240 verified baseline verdicts and only matching responses")
    load_judge_key()
    auto_score_all(output, list(MODELS))
    judge_all(cfg, output, list(MODELS))
    report(output, prompts, generations)


if __name__ == "__main__":
    main()
