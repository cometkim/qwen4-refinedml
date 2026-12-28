"""Declarative Pydantic v2 models for TOML training recipes, scheduler topologies, and HF sync targets."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from refinedml.models.types import NonEmptyStr, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt


class RunMeta(BaseModel, extra="forbid"):
    name: NonEmptyStr = "refinedml"
    description: str = ""


class TrainPathsConfig(BaseModel, extra="forbid"):
    weights: str = "weights/Qwen4-35B-A3B"
    train_jsonl: str = "runs/assembled/train.jsonl"
    runs_dir: str = "runs"
    resume_adapter: str = ""
    eval_vals: list[str] = Field(default_factory=list)
    diag_files: list[str] = Field(default_factory=list)


class TrainHyperparams(BaseModel, extra="forbid"):
    epochs: Annotated[float, Field(gt=0.0, le=20.0)] = 1.0
    lr: Annotated[float, Field(gt=0.0, le=1e-2)] = 1.5e-5
    rank: Annotated[int, Field(ge=1, le=256)] = 32
    alpha: Annotated[int, Field(ge=1, le=512)] = 64
    accum: Annotated[int, Field(ge=1, le=256)] = 8
    batch: Annotated[int, Field(ge=1, le=128)] = 12
    token_cap: Annotated[int, Field(ge=512, le=65536)] = 4096
    max_len: Annotated[int, Field(ge=512, le=131072)] = 12288
    bucket: Annotated[int, Field(ge=0, le=256)] = 16
    experts: Literal["bf16", "int8"] = "bf16"
    ngram: Literal["cuda", "cpu", "file"] = "file"
    mem_cap: Annotated[float, Field(ge=0.20, le=0.98)] = 0.80
    checkpoint: bool = True
    checkpoint_above: NonNegativeInt = 0
    save_every: PositiveInt = 60

    # LoRA architecture & head chunking
    rslora: bool = False
    no_lm_head: bool = False
    targets: list[str] = Field(default_factory=list)
    router_lora_rank: Annotated[int, Field(ge=0, le=64)] = 0
    router_lora_alpha: Annotated[float, Field(ge=0.0, le=128.0)] = 4.0
    router_lora_layers: str = ""
    router_lr_mult: Annotated[float, Field(gt=0.0, le=2.0)] = 0.25
    head_chunk: Annotated[int, Field(ge=0, le=8192)] = 1024
    focus_weight: Annotated[float, Field(ge=0.0, le=20.0)] = 1.0

    # Decoupled CoT / Answer script-hinge regularization (keep answer sum < 1.0 to avoid CE reversal)
    script_ban: Annotated[float, Field(ge=0.0, le=10.0)] = 0.0
    script_ban_english: Annotated[float, Field(ge=0.0, le=10.0)] = 0.0
    script_ban_answer: Annotated[float, Field(ge=0.0, le=10.0)] | None = 0.45
    script_ban_english_answer: Annotated[float, Field(ge=0.0, le=10.0)] | None = 0.40
    script_ban_eps: Annotated[float, Field(gt=0.0, lt=1.0)] = 3e-4
    script_ban_form: Literal["hinge", "square", "unlike"] = "hinge"
    exempt_tool_calls: bool = True

    # Selective reference-model KL anchor (0.0 = disabled)
    kl_anchor: Annotated[float, Field(ge=0.0, le=5.0)] = 0.0
    kl_mode: Literal["forward", "reverse"] = "forward"
    kl_exempt_focus: bool = True

    # Decoupled <think> CE weighting (keeps kl_think intact while preventing off-policy CoT CE dominance)
    # and stratified on-policy `kl_only` preservation anchors (CE=0, script_ban=OFF, pure Forward-KL to stock)
    think_ce_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    think_kl_weight: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    kl_only_weight: Annotated[float, Field(ge=0.0, le=5.0)] = 0.5
    kl_only_per_step: Annotated[int, Field(ge=0, le=16)] = 1

    # Blackwell SM120/SM121 optimization knobs
    optimizer: Literal["auto", "adamw_fused", "adamw_bf16"] = "auto"
    lora_dtype: Literal["fp32", "bf16"] = "fp32"
    blackwell_fuse: bool = True
    triton_grouped_mm: bool | None = None
    fla_conv1d: bool = True
    mask_empty_think: bool = False
    # A JSON of static weight edits against loops (refinedml.train.static_edit) the run trains under, frozen.
    static_edit: str = ""


class TrainRecipeConfig(BaseModel, extra="forbid"):
    run: RunMeta = Field(default_factory=RunMeta)
    paths: TrainPathsConfig = Field(default_factory=TrainPathsConfig)
    train: TrainHyperparams = Field(default_factory=TrainHyperparams)


class StageConfig(BaseModel, extra="forbid"):
    name: NonEmptyStr
    role: str = "step"
    cmd: NonEmptyStr
    gpu_exclusive: bool = False
    est_minutes: NonNegativeFloat = 0.0
    allow_fail: bool = False
    env: dict[str, str] = Field(default_factory=dict)


class TopologyMeta(BaseModel, extra="forbid"):
    name: NonEmptyStr
    mode: str = "sequential"
    description: str = ""
    max_hours: PositiveFloat = 24.0
    gpu_index: NonNegativeInt = 0
    gpu_idle_mib: NonNegativeInt = 2000


class TopologyFileConfig(BaseModel, extra="forbid"):
    topology: TopologyMeta
    vars: dict[str, str] = Field(default_factory=dict)
    stages: Annotated[list[StageConfig], Field(min_length=1)]

    @field_validator("stages")
    @classmethod
    def _unique_stage_names(cls, stages: list[StageConfig]) -> list[StageConfig]:
        names = [s.name for s in stages]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate stage names in topology config")
        return stages


class SyncTargetConfig(BaseModel, extra="forbid"):
    local_dir: NonEmptyStr
    repo_id: Annotated[str, Field(min_length=3)]
    repo_type: Literal["model", "space", "dataset"] = "model"


class SyncManifestConfig(BaseModel, extra="forbid"):
    base: SyncTargetConfig
    gguf: SyncTargetConfig
    space: SyncTargetConfig
