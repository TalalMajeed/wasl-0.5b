"""Where things live. Raw downloads are shared by every experiment; everything an
experiment produces stays inside experiments/<name>/."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("WASL_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("WASL_DATA", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
EXPERIMENTS_DIR = ROOT / "experiments"
PROMPTS_FILE = Path(__file__).resolve().parent / "eval" / "prompts_v1.jsonl"


class ExperimentPaths:
    """Every path an experiment uses, so scripts never build paths by hand."""

    def __init__(self, name: str):
        self.name = name
        self.root = EXPERIMENTS_DIR / name

    # inputs and bookkeeping
    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def run_log(self) -> Path:
        return self.root / "run_log.jsonl"

    @property
    def report(self) -> Path:
        return self.root / "report.html"

    # generated data (large files are git-ignored by size, stats are kept)
    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    def model_dir(self, run: str) -> Path:
        return self.models / run

    def ensure(self) -> "ExperimentPaths":
        for p in (self.data, self.outputs, self.models):
            p.mkdir(parents=True, exist_ok=True)
        return self
