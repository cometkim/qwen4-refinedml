"""Declarative environment & `.env` configuration modeled via `pydantic-settings`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings

from refinedml.models.types import NonNegativeInt, PositiveInt


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path(__file__)).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


REPO_ROOT = find_repo_root()


def normalize_api_base(url: str) -> str:
    u = url.strip().rstrip("/")
    if u and not u.endswith("/v1"):
        return u + "/v1"
    return u


class RefinedMLSettings(BaseSettings, env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"):
    """All environment-driven paths, OpenAI-compatible endpoints, engine defaults, and HF targets."""

    repo_root: Path = Field(
        default=REPO_ROOT,
        validation_alias=AliasChoices("REFINEDML_ROOT"),
    )
    # Single host-agnostic runtime data root (defaults to repo root; e.g. /mnt/data/refinedml)
    data_dir: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("REFINEDML_DATA_DIR"),
    )

    # Engine-neutral OpenAI-compatible Student endpoint
    student_api_base: str = Field(
        default="http://127.0.0.1:8095/v1",
        validation_alias=AliasChoices("STUDENT_API_BASE", "STRATA_URL", "STUDENT_URL"),
    )
    student_model: str = Field(
        default="qwen4-35b-a3b",
        validation_alias=AliasChoices("STUDENT_MODEL", "PROBE_MODEL"),
    )
    student_api_key: str = Field(default="", validation_alias=AliasChoices("STUDENT_API_KEY"))

    # Engine-neutral OpenAI-compatible Teacher endpoint
    teacher_api_base: str = Field(
        default="http://127.0.0.1:8085/v1",
        validation_alias=AliasChoices("TEACHER_API_BASE", "TEACHER_URL", "JUDGE_API_BASE"),
    )
    teacher_model: str = Field(default="gemma-4-31b-it", validation_alias=AliasChoices("TEACHER_MODEL"))
    teacher_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("TEACHER_API_KEY", "JUDGE_API_KEY"),
    )

    # Workspace & training paths
    base_model_dir: Path = Field(
        default=Path("weights/Qwen4-35B-A3B"),
        validation_alias=AliasChoices("BASE_MODEL_DIR", "HF_BASE_MODEL"),
    )
    runs_dir: Path = Field(default=Path("runs"), validation_alias=AliasChoices("RUNS_DIR"))
    eval_output_dir: Path = Field(default=Path("runs/eval"), validation_alias=AliasChoices("EVAL_OUTPUT_DIR"))
    train_python: str = Field(default="", validation_alias=AliasChoices("TRAIN_PYTHON"))

    # Optional external binary staging roots for HF releases (keeps large weights off the code drive)
    model_weights_base_dir: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("MODEL_WEIGHTS_BASE_DIR"),
    )
    model_weights_gguf_dir: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("MODEL_WEIGHTS_GGUF_DIR"),
    )

    # Optional external eval & QE paths
    hf_models_dir: Path = Field(default=Path("weights"), validation_alias=AliasChoices("HF_MODELS_DIR"))
    metricx_model_dir: Path = Field(
        default=Path("weights/metricx-24-hybrid-large-v2p6"),
        validation_alias=AliasChoices("METRICX_MODEL_DIR", "HF_METRICX_DIR"),
    )
    mt5_tokenizer_dir: Path = Field(
        default=Path("weights/mt5-base-tokenizer"),
        validation_alias=AliasChoices("MT5_TOKENIZER_DIR", "HF_MT5_TOK_DIR"),
    )
    ibench_dir: Path = Field(
        default=Path("weights/Index-Translate-bench/repo/benchmarks"),
        validation_alias=AliasChoices("IBENCH_DIR", "HF_IBENCH_DIR"),
    )
    datasets_dir: Path = Field(default=Path("datasets"), validation_alias=AliasChoices("DATASETS_DIR"))
    humaneval_data: Path = Field(
        default=Path("datasets/humaneval/humaneval.jsonl"),
        validation_alias=AliasChoices("HUMANEVAL_DATA"),
    )
    math500_data: Path = Field(
        default=Path("datasets/math-500/test.jsonl"),
        validation_alias=AliasChoices("MATH500_DATA"),
    )
    wiki_dir: Path = Field(default=Path("datasets/wikipedia"), validation_alias=AliasChoices("WIKI_DIR"))
    uv_cache_dir: Path = Field(default=Path(".uv-cache"), validation_alias=AliasChoices("UV_CACHE_DIR"))

    # Standalone engine launcher defaults (used ONLY by `engines/*`)
    strata_bin: str = Field(default="strata", validation_alias=AliasChoices("STRATA_BIN"))
    strata_config: Path = Field(
        default=Path("runs/engines/strata.json"), validation_alias=AliasChoices("STRATA_CONFIG")
    )
    strata_base_gguf: str = Field(default="", validation_alias=AliasChoices("STRATA_BASE_GGUF"))
    strata_ple_gguf: str = Field(default="", validation_alias=AliasChoices("STRATA_PLE_GGUF"))
    strata_expert_profile: str = Field(default="", validation_alias=AliasChoices("STRATA_EXPERT_PROFILE"))
    strata_iq_pack: str = Field(default="", validation_alias=AliasChoices("STRATA_IQ_PACK"))
    strata_packs_dir: str = Field(default="runs/engines/packs", validation_alias=AliasChoices("STRATA_PACKS_DIR"))
    strata_host: str = Field(default="127.0.0.1", validation_alias=AliasChoices("STRATA_HOST"))
    strata_port: Annotated[int, Field(ge=1, le=65535)] = Field(
        default=8095, validation_alias=AliasChoices("STRATA_PORT")
    )
    strata_gpu: NonNegativeInt = Field(default=0, validation_alias=AliasChoices("STRATA_GPU"))

    basalt_bin: str = Field(default="basalt", validation_alias=AliasChoices("BASALT_BIN"))
    basalt_dir: Path = Field(default=Path("."), validation_alias=AliasChoices("BASALT_DIR"))
    basalt_config: Path = Field(default=Path("basalt/gemma4-31b.json"), validation_alias=AliasChoices("BASALT_CONFIG"))
    basalt_src_gguf: str = Field(default="", validation_alias=AliasChoices("BASALT_SRC_GGUF"))
    basalt_base_pack: str = Field(default="", validation_alias=AliasChoices("BASALT_BASE_PACK"))
    basalt_dflash2_dir: str = Field(default="", validation_alias=AliasChoices("BASALT_DFLASH2_DIR"))
    basalt_convert_py: str = Field(default="", validation_alias=AliasChoices("BASALT_CONVERT_PY"))
    basalt_teacher_pack: str = Field(default="", validation_alias=AliasChoices("BASALT_TEACHER_PACK"))
    basalt_port: Annotated[int, Field(ge=1, le=65535)] = Field(
        default=8085, validation_alias=AliasChoices("BASALT_PORT")
    )
    basalt_student_port: Annotated[int, Field(ge=1, le=65535)] = Field(
        default=8095, validation_alias=AliasChoices("BASALT_STUDENT_PORT")
    )
    basalt_gpu: NonNegativeInt = Field(default=0, validation_alias=AliasChoices("BASALT_GPU"))

    # Multi-node scheduler & live telemetry defaults (100% topology/node-name agnostic)
    topology: Path | None = Field(default=None, validation_alias=AliasChoices("REFINEDML_TOPOLOGY"))
    train_config: Path | None = Field(default=None, validation_alias=AliasChoices("REFINEDML_TRAIN_CONFIG"))
    local_node_id: str = Field(default="", validation_alias=AliasChoices("REFINEDML_LOCAL_NODE"))
    energy_kwh_rate: float = Field(default=0.0, validation_alias=AliasChoices("REFINEDML_KWH_RATE"))
    energy_currency: str = Field(default="KRW", validation_alias=AliasChoices("REFINEDML_CURRENCY"))

    # Hugging Face sync targets
    hf_model_repo: str = Field(
        default="cometkim/Qwen4-35B-A3B-RefinedML",
        validation_alias=AliasChoices("HF_MODEL_REPO"),
    )
    hf_gguf_repo: str = Field(
        default="cometkim/Qwen4-35B-A3B-RefinedML-GGUF",
        validation_alias=AliasChoices("HF_GGUF_REPO"),
    )
    hf_space_repo: str = Field(
        default="cometkim/qwen4-multilingual-report",
        validation_alias=AliasChoices("HF_SPACE_REPO"),
    )
    hf_token: str | None = Field(default=None, validation_alias=AliasChoices("HF_TOKEN"))

    @field_validator("student_api_base", "teacher_api_base", mode="after")
    @classmethod
    def _normalize_url(cls, v: str) -> str:
        return normalize_api_base(v)

    @property
    def effective_data_dir(self) -> Path:
        if self.data_dir is not None:
            p = self.data_dir.expanduser()
            return p if p.is_absolute() else (self.repo_root / p).resolve()
        return self.repo_root

    @model_validator(mode="after")
    def _derive_from_data_dir(self) -> RefinedMLSettings:
        if self.data_dir is not None:
            root = self.effective_data_dir
            if "runs_dir" not in self.model_fields_set:
                self.runs_dir = root / "runs"
            if "eval_output_dir" not in self.model_fields_set:
                self.eval_output_dir = self.runs_dir / "eval"
            if "model_weights_base_dir" not in self.model_fields_set and self.model_weights_base_dir is None:
                self.model_weights_base_dir = root / "model" / "base"
            if "model_weights_gguf_dir" not in self.model_fields_set and self.model_weights_gguf_dir is None:
                self.model_weights_gguf_dir = root / "model" / "gguf"
        return self

    def resolve(self, path: str | Path) -> Path:
        p = Path(os.path.expandvars(str(path))).expanduser()
        if p.is_absolute():
            return p
        if self.data_dir is not None and p.parts and p.parts[0] == "runs":
            return (self.effective_data_dir / p).resolve()
        cwd_cand = (Path.cwd() / p).resolve()
        if cwd_cand.exists():
            return cwd_cand
        if self.data_dir is not None:
            data_cand = (self.effective_data_dir / p).resolve()
            if data_cand.exists():
                return data_cand
        return (self.repo_root / p).resolve()


@lru_cache(maxsize=1)
def get_settings() -> RefinedMLSettings:
    """Load cached settings from OS env + `.env` (call `get_settings.cache_clear()` in tests)."""
    return RefinedMLSettings()


# Keep PositiveInt referenced cleanly if needed by downstream imports
_ = PositiveInt
