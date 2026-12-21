"""Run the Wasl translation baseline on local Gradio and Chrome."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from hashlib import file_digest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from gradio_client import Client

from wasl.eval.metrics import auto_metrics

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo/web"
PROMPTS = ROOT / "src/wasl/eval/prompts_v1.jsonl"
CHECKPOINT_SHA256 = "21ac220ef1406eb8edfd5e22a6ddcca14c2f829b3c9c2157b842634f9c7f0002"
GGUF_SHA256 = {
    "f16": "732252181ecefa6ac6706bcd1b72719ee7401f6498f791a3d241c23b88ef59f5",
    "q4_k_m": "2a1d0956249be2c91c153c0dc2b9e35d04edbb7dc6504b472ef2fcf0934aaa87",
}
GGUF_NAME = "wasl-scorecard.gguf"
MODES = {"en": "English → Urdu", "ur": "Urdu → English"}
SMOKE = (
    {"id": "smoke-en", "lang": "en", "expected_lang": "ur",
     "source": "The weather is very pleasant today.", "reference": "آج موسم بہت خوشگوار ہے۔"},
    {"id": "smoke-ur", "lang": "ur", "expected_lang": "en",
     "source": "لاہور اپنے کھانوں کے لیے مشہور ہے۔", "reference": "Lahore is famous for its food."},
)
TOKEN_LIMIT = 256


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_cases():
    cases = []
    for line in PROMPTS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["category"] == "translation":
            _, source = row["prompt"].split("\n\n", 1)
            cases.append({key: row[key] for key in ("id", "lang", "expected_lang", "reference")} |
                         {"source": source})
    return cases


class WebHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def log_message(self, *_):
        pass


@contextmanager
def web_server(directory, gguf):
    site = directory / "site"
    site.mkdir()
    for name in ("index.html", "wllama"):
        (site / name).symlink_to(WEB / name)
    (site / GGUF_NAME).symlink_to(gguf)
    handler = partial(WebHandler, directory=site)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/?scorecard=1"
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def gradio_server(directory, checkpoint):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = directory / "gradio.log"
    env = os.environ | {
        "WASL_MODEL_PATH": str(checkpoint), "WASL_SCORECARD": "1",
        "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "GRADIO_SERVER_NAME": "127.0.0.1", "GRADIO_SERVER_PORT": str(port),
        "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": str(directory / "gradio"),
    }
    with log_path.open("w") as log, subprocess.Popen(
        [sys.executable, "-u", str(ROOT / "demo/gradio-space/app.py")],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            deadline = monotonic() + 90
            while process.poll() is None and monotonic() < deadline:
                try:
                    with urlopen(f"{url}/config", timeout=1):
                        break
                except (URLError, TimeoutError):
                    sleep(0.25)
            else:
                raise RuntimeError(f"Gradio did not start.\n{log_path.read_text()}")
            yield Client(url, verbose=False)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()


@contextmanager
def chrome(cli, directory, url):
    command = [cli, f"-s=wasl-{uuid4().hex[:8]}"]

    def call(*args):
        result = subprocess.run([*command, *args], cwd=directory, capture_output=True,
                                text=True, timeout=120)
        if result.returncode or "### Error" in result.stdout:
            raise RuntimeError(f"Playwright {args[0]} failed.\n{result.stdout}{result.stderr}")

    try:
        call("open", url, "--browser=chrome")
        call("run-code", """async page => {
            const status = page.locator('#status');
            await page.locator('#status.ready, #status.failed').waitFor({timeout: 90000});
            if (!(await status.getAttribute('class'))?.includes('ready')) {
                throw new Error(await status.textContent());
            }
        }""")

        def evaluate(case, limit):
            args = json.dumps([case["source"], MODES[case["lang"]], limit])
            output = directory / "browser-answer.json"
            output.unlink(missing_ok=True)
            call("eval", f"() => window.waslScorecard(...{args})",
                 "--format=json", f"--filename={output}")
            return json.loads(output.read_text(encoding="utf-8"))

        def smoke_ui(case):
            label = json.dumps(MODES[case["lang"]])
            source = json.dumps(case["source"])
            reference = json.dumps(case["reference"])
            call("run-code", f"""async page => {{
                await page.getByRole('button', {{name: {label}, exact: true}}).click();
                await page.locator('#inp').fill({source});
                await page.getByRole('button', {{name: 'Send', exact: true}}).click();
                await page.waitForFunction(expected =>
                    !document.querySelector('#send').disabled &&
                    document.querySelector('.bot:last-child > div:first-child')?.textContent === expected,
                    {reference});
            }}""")

        yield evaluate, smoke_ui
    finally:
        subprocess.run([*command, "close"], cwd=directory, capture_output=True, timeout=20,
                       check=False)


def validate(result, limit):
    count = result.get("generated_tokens")
    reason = result.get("finish_reason")
    if (not isinstance(count, int) or not 1 <= count <= limit
            or reason not in ("stop", "length") or (reason == "length" and count != limit)
            or not result.get("rendered_prompt") or not result.get("prompt_tokens")):
        raise RuntimeError(f"Missing or inconsistent generation telemetry: {result}")
    return result


def score(evaluate, cases):
    cap = validate(evaluate(SMOKE[0], 1), 1)
    if cap["finish_reason"] != "length":
        raise RuntimeError(f"The one-token probe did not reach its cap: {cap}")

    smoke = []
    for case in SMOKE:
        result = validate(evaluate(case, TOKEN_LIMIT), TOKEN_LIMIT)
        if result["text"].strip() != case["reference"] or result["finish_reason"] != "stop":
            raise RuntimeError(f"Smoke check {case['id']} failed: {result}")
        smoke.append(case | result)
    rows = []
    for case in cases:
        result = validate(evaluate(case, TOKEN_LIMIT), TOKEN_LIMIT)
        rows.append(case | result | auto_metrics({"category": "translation", **case}, result["text"]))
    return {"one_token_probe": cap, "smoke": smoke, "translations": rows}


def summarize(rows):
    summary = {}
    for language, mode in MODES.items():
        group = [row for row in rows if row["lang"] == language]
        first = [row["first_text_ms"] for row in group if row["first_text_ms"] is not None]
        summary[mode] = {
            "cases": len(group),
            "mean_sentence_chrf": round(sum(row["chrf"] for row in group) / len(group), 2),
            "natural_stops": sum(row["finish_reason"] == "stop" for row in group),
            "target_language": sum(row["language_match"] for row in group),
            "median_first_text_ms": round(median(first), 1) if first else None,
            "median_elapsed_ms": round(median(row["elapsed_ms"] for row in group), 1),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-variant", choices=tuple(GGUF_SHA256), default="f16")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--playwright-cli", default="playwright-cli")
    args = parser.parse_args()
    checkpoint, gguf = args.checkpoint.resolve(), args.gguf.resolve()
    gguf_checksum = GGUF_SHA256[args.gguf_variant]
    if checksum(checkpoint / "model.safetensors") != CHECKPOINT_SHA256 or checksum(gguf) != gguf_checksum:
        parser.error("The supplied weights do not match the pinned Wasl baseline.")
    if not (WEB / "wllama/index.js").exists():
        parser.error("Run bash demo/web/fetch_wllama.sh to install the pinned browser runtime.")

    cases = load_cases()
    with TemporaryDirectory(prefix="wasl-translation-") as scratch:
        directory = Path(scratch)
        print("Running Gradio smoke checks and translations.", flush=True)
        with gradio_server(directory, checkpoint) as client:
            for case in SMOKE:
                result = client.submit(case["source"], MODES[case["lang"]], TOKEN_LIMIT,
                                       api_name="/answer").result(timeout=90)
                if result.strip() != case["reference"]:
                    raise RuntimeError(f"Gradio demo failed {case['id']}: {result!r}")
            gradio = score(lambda case, limit: client.submit(
                case["source"], MODES[case["lang"]], limit, api_name="/scorecard",
            ).result(timeout=90), cases)

        print("Running Chrome smoke checks and translations.", flush=True)
        with web_server(directory, gguf) as url, chrome(args.playwright_cli, directory, url) as browser:
            evaluate, smoke_ui = browser
            for case in SMOKE:
                smoke_ui(case)
            chrome_results = score(evaluate, cases)

    paired = zip(gradio["translations"], chrome_results["translations"], strict=True)
    prompt_differences = [
        a["id"] for a, b in paired
        if (a["rendered_prompt"], a["prompt_tokens"]) != (b["rendered_prompt"], b["prompt_tokens"])
    ]
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"system": platform.system(), "macos": platform.mac_ver()[0],
                 "architecture": platform.machine(), "logical_cpus": os.cpu_count()},
        "prompts_sha256": checksum(PROMPTS),
        "models": {
            "gradio": {"repo": "SadCan/Wasl-0.5B", "sha256": CHECKPOINT_SHA256},
            "browser": {
                "repo": "SadCan/Wasl-0.5B" if args.gguf_variant == "f16" else "SadCan/Wasl-0.5B-GGUF",
                "variant": args.gguf_variant,
                "sha256": gguf_checksum,
            },
        },
        "runs": {"gradio": gradio, "browser": chrome_results},
        "prompt_differences": prompt_differences,
        "summary": {"gradio": summarize(gradio["translations"]),
                    "browser": summarize(chrome_results["translations"])},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
