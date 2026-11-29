"""The ordered record of which scripts ran in an experiment.

Every script wraps its work in `step(...)`; one JSON line per run goes to
experiments/<name>/run_log.jsonl with the script, its arguments, the start and
end time, the device, the git commit and the outputs it wrote."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import ExperimentConfig, load_config
from .paths import ROOT, ExperimentPaths


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src", "scripts"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() + ("+dirty" if dirty else "")) or None
    except Exception:
        return None


def _device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.get_device_name(0)}"
        if torch.backends.mps.is_available():
            return f"mps:{platform.machine()}"
    except ImportError:
        pass
    return f"cpu:{platform.machine()}"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Step:
    def __init__(self, cfg: ExperimentConfig, paths: ExperimentPaths, script: str):
        self.cfg, self.paths, self.script = cfg, paths, script
        self.outputs: list[str] = []
        self.summary: dict = {}

    def output(self, path: Path) -> Path:
        """Register a file or folder this step wrote (shown in the report)."""
        try:
            self.outputs.append(str(Path(path).resolve().relative_to(self.paths.root.resolve())))
        except ValueError:
            self.outputs.append(str(path))
        return path


@contextmanager
def step(experiment: str, script: str, argv: list[str] | None = None):
    cfg, paths = load_config(experiment)
    st = Step(cfg, paths, Path(script).name)
    rec = {"script": st.script, "argv": argv if argv is not None else sys.argv[1:],
           "started": _now(), "device": _device(), "git": _git_commit()}
    t0 = time.time()
    print(f"[{cfg.name}] {st.script} started on {rec['device']}")
    try:
        yield st
        rec["status"] = "ok"
    except BaseException as e:  # record failures too, then re-raise
        rec["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        rec["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()[-500:]
        raise
    finally:
        rec["finished"] = _now()
        rec["seconds"] = round(time.time() - t0, 1)
        rec["outputs"] = st.outputs
        rec["summary"] = st.summary
        with paths.run_log.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{cfg.name}] {st.script} {rec['status']} in {rec['seconds']} s")


def read_run_log(paths: ExperimentPaths) -> list[dict]:
    if not paths.run_log.exists():
        return []
    return [json.loads(l) for l in paths.run_log.read_text().splitlines() if l.strip()]


def experiment_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--experiment", "-e", required=True, help="folder name under experiments/")
    return p
