"""Experiment configuration (experiments/<name>/config.yaml), validated with Pydantic.

Every number that changes a result lives here, so an experiment folder is
reproducible from its config and its run log alone."""
from __future__ import annotations

from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .paths import ExperimentPaths


class UrduSource(BaseModel):
    # a1_drive: the cleaned Assignment 01 corpus (train/val/test.txt) from Google Drive.
    # hf_wikipedia: Urdu Wikipedia from the Hub, a fallback when Drive is unreachable.
    kind: Literal["a1_drive", "hf_wikipedia"] = "a1_drive"
    drive_folder: str = "https://drive.google.com/drive/folders/1RvgA6bD_O7ZAgIErOOBVwRBJKV0XhFOB"
    train_keep_percent: float = 100.0  # deterministic md5 sample of train documents
    max_train_docs: int | None = None  # cap after sampling; None = every sampled document
    max_heldout_docs: int = 2000


class EnglishSource(BaseModel):
    # FineWeb sample-10BT streamed from the Hub: the English replay buffer.
    dataset: str = "HuggingFaceFW/fineweb"
    subset: str = "sample-10BT"
    train_docs: int = 60_000
    heldout_docs: int = 2_000


class SFTSources(BaseModel):
    urdu_instruct: str = "large-traversaal/urdu-instruct"
    urdu_instruct_max: int | None = None
    aya: str = "CohereLabs/aya_dataset"
    english: str = "yahma/alpaca-cleaned"
    english_max: int = 20_000


class DataConfig(BaseModel):
    urdu: UrduSource = UrduSource()
    english: EnglishSource = EnglishSource()
    sft: SFTSources = SFTSources()
    min_words: int = 25
    seq_len: int = 1024
    cpt_train_tokens: int = Field(20_000_000, description="tokens per CPT run, equal for every mix")
    heldout_tokens: int = Field(250_000, description="held-out tokens per language for perplexity")
    sft_val_size: int = 500
    sft_max_tokens: int = 1024


class LoRAConfig(BaseModel):
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class TrainConfig(BaseModel):
    method: Literal["lora", "full"] = "lora"
    lora: LoRAConfig = LoRAConfig()
    learning_rate: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    epochs: float = 1.0
    max_steps: int = -1
    per_device_batch_size: int = 8
    grad_accum: int = 4
    eval_steps: int = 100
    save_steps: int = 500  # checkpoints let a disconnected Colab run resume
    save_total_limit: int = Field(default=1, ge=1)
    logging_steps: int = 10
    eval_blocks: int = 64  # held-out blocks per language evaluated during training
    gradient_checkpointing: bool = True


class CPTRun(BaseModel):
    name: str
    urdu_share: float = Field(ge=0.0, le=1.0)


class SFTRun(BaseModel):
    name: str
    init: str  # "base" or the name of a CPT run


class JudgeConfig(BaseModel):
    # Any Pydantic AI model string, e.g. "anthropic:claude-sonnet-5-5",
    # "openai:gpt-5", "google-gla:gemini-2.5-pro", "openrouter:<model>".
    model: str = "anthropic:claude-sonnet-5-5"
    concurrency: int = 4


class EvalConfig(BaseModel):
    ppl_models: list[str] = ["base", "instruct"]
    gen_models: list[str] = ["base", "instruct"]
    max_new_tokens: int = 256
    gen_batch_size: int = 8
    repetition_penalty: float = 1.1
    judge: JudgeConfig = JudgeConfig()


class QuantConfig(BaseModel):
    model: str | None = None  # which run to quantize (usually the final SFT run)
    gguf_types: list[str] = ["f16", "q8_0", "q4_k_m"]


class ReportConfig(BaseModel):
    final_model: str | None = None  # the model the report and demo call Wasl-0.5B
    q2_cpt_sft: str | None = None  # SFT run initialised from a CPT run
    q2_direct_sft: str | None = None  # SFT run initialised from the base model


class ExperimentConfig(BaseModel):
    name: str
    description: str = ""
    seed: int = 42
    base_model: str = "Qwen/Qwen2.5-0.5B"
    instruct_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    hub_repo: str | None = None
    data: DataConfig = DataConfig()
    cpt: TrainConfig = TrainConfig()
    sft: TrainConfig = TrainConfig(learning_rate=1e-4, epochs=2.0, per_device_batch_size=8, grad_accum=2)
    cpt_runs: list[CPTRun] = []
    sft_runs: list[SFTRun] = []
    eval: EvalConfig = EvalConfig()
    quant: QuantConfig = QuantConfig()
    report: ReportConfig = ReportConfig()

    @model_validator(mode="after")
    def _check_refs(self):
        cpt = {r.name for r in self.cpt_runs}
        known = {"base", "instruct"} | cpt | {r.name for r in self.sft_runs}
        for r in self.sft_runs:
            if r.init != "base" and r.init not in cpt:
                raise ValueError(f"SFT run {r.name}: init {r.init!r} is not 'base' or a CPT run")
        for m in self.eval.ppl_models + self.eval.gen_models:
            if m not in known:
                raise ValueError(f"eval model {m!r} is not base, instruct or a run name")
        return self

    def cpt_run(self, name: str) -> CPTRun:
        return next(r for r in self.cpt_runs if r.name == name)

    def sft_run(self, name: str) -> SFTRun:
        return next(r for r in self.sft_runs if r.name == name)


def load_config(experiment: str) -> tuple[ExperimentConfig, ExperimentPaths]:
    paths = ExperimentPaths(experiment)
    if not paths.config.exists():
        raise SystemExit(f"No config at {paths.config}")
    cfg = ExperimentConfig.model_validate(yaml.safe_load(paths.config.read_text()))
    if cfg.name != experiment:
        raise SystemExit(f"config name {cfg.name!r} does not match folder {experiment!r}")
    return cfg, paths.ensure()


def resolve_model(cfg: ExperimentConfig, paths: ExperimentPaths, ref: str) -> str:
    """'base' / 'instruct' -> Hub id; a run name -> its merged model folder."""
    if ref == "base":
        return cfg.base_model
    if ref == "instruct":
        return cfg.instruct_model
    path = paths.model_dir(ref)
    if not (path / "config.json").exists():
        raise SystemExit(f"model {ref!r} has not been trained yet ({path})")
    return str(path)
