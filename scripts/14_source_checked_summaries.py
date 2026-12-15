"""Summarize a passage or run the frozen bilingual benchmark locally."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from wasl.chat import apply_wasl_template
from wasl.eval.common import load_for_inference
from wasl.eval.generate import generate_batch
from wasl.paths import ROOT
from wasl.source_check import Attempt, SUMMARY_INSTRUCTIONS, rewrite_prompt, verified_response

DEFAULT_MODEL = ROOT / "experiments/wasl-v1-stop/models/sft_cpt_u75"
DEFAULT_PROMPTS = ROOT / "experiments/wasl-source-check/prompts_v1.jsonl"
MAX_NEW_TOKENS = 256
REPETITION_PENALTY = 1.1
ARMS = ("single", "unchecked_rewrite", "checked_rewrite")


def load_generator(model_dir: Path):
    if not (model_dir / "model.safetensors").is_file():
        raise SystemExit(f"Local repaired checkpoint unavailable at {model_dir}")
    model, tokenizer, device = load_for_inference(str(model_dir.resolve()))
    apply_wasl_template(tokenizer)

    def generate(prompt: str) -> Attempt:
        start = time.perf_counter()
        [(text, finish, tokens)] = generate_batch(
            model, tokenizer, device, [[{"role": "user", "content": prompt}]],
            MAX_NEW_TOKENS, REPETITION_PENALTY,
        )
        return Attempt(text, finish, tokens, time.perf_counter() - start)

    return generate, str(device)


def record(prompt, name, kind, response, attempts, seconds, **details):
    return {
        "id": prompt["id"], "language": prompt["expected_lang"], "arm": name,
        "kind": kind, "response": response, "seconds": seconds,
        "calls": len(attempts), "generated_tokens": sum(a.tokens for a in attempts),
        "all_calls_naturally_stopped": all(a.finish == "stop" for a in attempts),
        "attempts": [asdict(a) for a in attempts], **details,
    }


def run_case(prompt, generate, check_first):
    original, language = prompt["prompt"], prompt["expected_lang"]
    _, source = original.split("\n\n", 1)
    draft = generate(original)
    single = record(prompt, "single", "draft", draft.text, [draft], draft.seconds)

    def unverified():
        start = time.perf_counter()
        revision = generate(rewrite_prompt(original, draft.text, language))
        return record(prompt, "unchecked_rewrite", "retry", revision.text, [draft, revision],
                      draft.seconds + time.perf_counter() - start)

    def verified():
        start = time.perf_counter()
        checked = verified_response(source, original, language, draft, generate)
        return record(prompt, "checked_rewrite", checked.kind, checked.text,
                      [draft, checked.retry] if checked.retry else [draft],
                      draft.seconds + time.perf_counter() - start,
                      draft_issues=checked.draft_check.reasons,
                      retry_issues=checked.retry_check.reasons if checked.retry_check else None)

    if check_first:
        check, other = verified(), unverified()
    else:
        other, check = unverified(), verified()
    return single, other, check


def run_benchmark(prompts_path: Path, output: Path, generate, device):
    raw = prompts_path.read_bytes()
    prompts = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(prompts) != 60 or len({row["id"] for row in prompts}) != len(prompts):
        raise ValueError("Expected 60 unique frozen benchmark prompts")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending")
    with pending.open("w") as stream:
        for index, prompt in enumerate(prompts, 1):
            for row in run_case(prompt, generate, check_first=index % 2 == 0):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if index == 1 or index % 5 == 0:
                print(f"{index}/{len(prompts)} prompts on {device}", flush=True)
    pending.replace(output)
    metadata = {"device": device, "prompt_sha256": hashlib.sha256(raw).hexdigest(),
                "max_generated_tokens_per_call": MAX_NEW_TOKENS,
                "repetition_penalty": REPETITION_PENALTY, "arms": list(ARMS),
                "latency": "single-request warm timings on this device with shared first draft"}
    output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("benchmark", help="Run all three setups")
    bench.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    bench.add_argument("--output", type=Path, required=True)
    one = commands.add_parser("summarize", help="Run the checked setup on a local text file")
    one.add_argument("--language", choices=SUMMARY_INSTRUCTIONS, required=True)
    one.add_argument("passage", type=Path)
    args = parser.parse_args()
    generate, device = load_generator(args.model)
    if args.command == "benchmark":
        # Warm up model kernels outside the measured requests.
        generate("Write the word ready.")
        run_benchmark(args.prompts, args.output, generate, device)
    else:
        source = args.passage.read_text().strip()
        if not source:
            raise SystemExit("The source passage is empty.")
        original = SUMMARY_INSTRUCTIONS[args.language] + "\n\n" + source
        draft = generate(original)
        print(verified_response(source, original, args.language, draft, generate).text)


if __name__ == "__main__":
    main()
