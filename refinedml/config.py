"""Workspace-relative path helpers, typed TOML loading, and endpoint resolution backed by `RefinedMLSettings`."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from refinedml.models.settings import REPO_ROOT, RefinedMLSettings, get_settings, normalize_api_base

T = TypeVar("T", bound=BaseModel)


class EndpointConfig(BaseModel, frozen=True, extra="forbid"):
    api_base: str
    model: str
    api_key: str = ""

    @property
    def root_url(self) -> str:
        base = self.api_base.rstrip("/")
        return base[:-3] if base.endswith("/v1") else base


def resolve_path(raw: str | Path, base: Path | None = None) -> Path:
    if base is None:
        return get_settings().resolve(raw)
    p = Path(os.path.expandvars(str(raw))).expanduser()
    if p.is_absolute():
        return p
    return (base / p).resolve()


def load_toml(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open("rb") as fh:
        return tomllib.load(fh)


def load_typed_toml(path: str | Path, schema: type[T]) -> T:
    """Load a TOML file and validate it declaratively against a Pydantic v2 schema."""
    return schema.model_validate(load_toml(path))


def get_student_endpoint(
    api_base: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> EndpointConfig:
    s = RefinedMLSettings()
    return EndpointConfig(
        api_base=normalize_api_base(api_base or s.student_api_base),
        model=model or s.student_model,
        api_key=s.student_api_key if api_key is None else api_key,
    )


def get_teacher_endpoint(
    api_base: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> EndpointConfig:
    s = RefinedMLSettings()
    return EndpointConfig(
        api_base=normalize_api_base(api_base or s.teacher_api_base),
        model=model or s.teacher_model,
        api_key=s.teacher_api_key if api_key is None else api_key,
    )


__all__ = [
    "REPO_ROOT",
    "EndpointConfig",
    "RefinedMLSettings",
    "get_settings",
    "get_student_endpoint",
    "get_teacher_endpoint",
    "load_toml",
    "load_typed_toml",
    "normalize_api_base",
    "resolve_path",
]
