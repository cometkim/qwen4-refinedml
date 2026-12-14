"""Declarative Pydantic v2 models for dataset provenance and HF checkpoint/release manifests."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from refinedml.models.types import NonEmptyStr, NonNegativeInt, PositiveInt, Sha256Hex, UnitFloat


class ShardRecord(BaseModel, extra="forbid"):
    revision: NonEmptyStr
    category: NonEmptyStr
    source_rows: NonNegativeInt
    selected_rows: NonNegativeInt
    is_increment: bool = False
    sha256: Sha256Hex


class DatasetManifest(BaseModel, extra="forbid"):
    mode: Literal["full", "delta", "replay", "custom"]
    since: str | None = None
    replay_ratio: UnitFloat | None = None
    new_upsample: PositiveInt = 1
    seed: int = 42
    total_rows: NonNegativeInt
    unique_row_fingerprints: NonNegativeInt
    increment_rows: NonNegativeInt | None = None
    replay_rows: NonNegativeInt | None = None
    train_jsonl_sha256: Sha256Hex
    shards: dict[str, ShardRecord] = Field(default_factory=dict)
    row_fingerprints: list[str] = Field(default_factory=list)


class TrainedManifest(BaseModel, extra="forbid"):
    run_name: NonEmptyStr
    completed_at: str = ""
    resume_from: str | None = None
    recipe: dict[str, Any] = Field(default_factory=dict)
    dataset_mode: str | None = None
    dataset_since: str | None = None
    train_jsonl_sha256: Sha256Hex | None = None
    shards: dict[str, ShardRecord] = Field(default_factory=dict)
    row_fingerprints: list[str] = Field(default_factory=list)


class FileDigest(BaseModel, extra="forbid"):
    sha256: Sha256Hex
    bytes: NonNegativeInt


class CheckpointEntry(BaseModel, extra="forbid"):
    name: NonEmptyStr
    promoted_at: NonEmptyStr
    notes: str = ""
    files: Annotated[dict[str, FileDigest], Field(min_length=1)]


class MergedBf16Record(BaseModel, extra="forbid"):
    source_checkpoint: NonEmptyStr
    updated_at: NonEmptyStr
    files: dict[str, FileDigest] = Field(default_factory=dict)


class BaseCheckpointManifest(BaseModel, extra="forbid"):
    latest: str | None = None
    policy: str = "archive-all-experimental-checkpoints-canonical-root-latest"
    checkpoints: list[CheckpointEntry] = Field(default_factory=list)
    merged_bf16: MergedBf16Record | None = None


class GgufFileEntry(FileDigest, extra="forbid"):
    quant: NonEmptyStr
    role: Literal["model", "mmproj", "mtp", "imatrix"] = "model"


class GgufLatestManifest(BaseModel, extra="forbid"):
    policy: Literal["latest-only"] = "latest-only"
    quant_range: str = "2-bit to BF16"
    source_checkpoint: str | None = None
    updated_at: str | None = None
    notes: str = ""
    files: dict[str, GgufFileEntry] = Field(default_factory=dict)
