"""Declarative Pydantic v2 models for preflight hardware checks, memory budgets, and execution plans."""

from __future__ import annotations

from pydantic import BaseModel, Field

from refinedml.models.types import CheckStatus


class CheckResult(BaseModel, extra="forbid"):
    name: str
    status: CheckStatus
    detail: str
    remediation: str = ""


class HardwareProfile(BaseModel, extra="forbid"):
    os_name: str
    arch: str
    cpu_cores: int
    ram_total_gib: float
    ram_avail_gib: float
    gpu_available: bool
    gpu_name: str
    gpu_vram_total_gib: float
    gpu_vram_free_gib: float
    unified_memory: bool
    effective_mem_gib: float
    disk_path: str
    disk_free_gib: float
    torch_version: str
    cuda_version: str
    gpu_bw_gbs: float | None = None
    ram_bw_gbs: float | None = None
    disk_read_mbs: float | None = None
    disk_write_mbs: float | None = None
    bw_method: str = "not-probed"


class DatasetSummary(BaseModel, extra="forbid"):
    train_path: str
    exists: bool
    rows: int = 0
    invalid_rows: int = 0
    invalid_samples: list[str] = Field(default_factory=list)
    est_tokens_total: int = 0
    est_learned_tokens_total: int = 0
    est_tokens_p50: int = 0
    est_tokens_p90: int = 0
    est_tokens_max: int = 0
    val_files: list[str] = Field(default_factory=list)
    val_rows_total: int = 0
    groups: int = 0


class MemoryEstimate(BaseModel, extra="forbid"):
    base_weights_gib: float
    ngram_table_gib: float
    lora_and_optim_gib: float
    activations_gib: float
    runtime_overhead_gib: float
    estimated_peak_gib: float


class TrainingPlan(BaseModel, extra="forbid"):
    hardware: HardwareProfile
    dataset: DatasetSummary
    checks: list[CheckResult]
    memory_estimate: MemoryEstimate
    total_steps: int
    effective_batch_size: int
    checkpoints_planned: int
    est_disk_gib: float
    est_tok_per_s: float
    est_train_minutes: float
    est_eval_minutes: float
    est_total_minutes: float
    ready: bool
