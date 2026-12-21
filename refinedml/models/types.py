"""Shared reusable constrained Pydantic v2 annotated types."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

NonEmptyStr = Annotated[str, Field(min_length=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(ge=1)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{64}$")]

EffortLevel = Literal["high", "low", "off", "xhigh"]
TurnRole = Literal["system", "user", "assistant", "tool"]
CheckStatus = Literal["PASS", "WARN", "FAIL"]
