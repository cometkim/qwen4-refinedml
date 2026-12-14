"""Declarative Pydantic v2 models for synthetic training, validation, and evaluation JSONL rows."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from refinedml.models.types import EffortLevel, NonEmptyStr, TurnRole


class ToolFunctionSpec(BaseModel, extra="allow"):
    name: NonEmptyStr
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel, extra="forbid"):
    """OpenAI-compatible function tool declaration."""

    type: Literal["function"] = "function"
    function: ToolFunctionSpec


ToolsField = bool | list[ToolDefinition]


class ToolCall(BaseModel, extra="forbid"):
    id: str = ""
    name: NonEmptyStr
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class Turn(BaseModel, extra="forbid"):
    role: TurnRole
    content: str | None = None
    think: str | None = None
    answer: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    issues: list[Any] | None = None
    focus: list[Any] | None = None

    @model_validator(mode="after")
    def _validate_role_fields(self) -> Self:
        if self.role in ("system", "user") and self.content is None:
            raise ValueError(f"role={self.role!r} requires non-null `content`")
        if self.role == "tool" and (self.content is None or not self.tool_call_id):
            raise ValueError("role='tool' requires both `content` and `tool_call_id`")
        if self.role == "assistant" and self.answer is None and not self.tool_calls:
            raise ValueError("role='assistant' requires `answer` or `tool_calls`")
        return self


class ConversationRow(BaseModel, extra="forbid"):
    """Standard single-turn, multi-turn, or tool-calling training trajectory."""

    id: NonEmptyStr
    group: NonEmptyStr
    effort: EffortLevel
    turns: Annotated[list[Turn], Field(min_length=2)]
    tools: ToolsField = False
    history: str | None = None
    part: str | None = None
    lang: str | None = None
    fresh: bool | None = None
    val: bool | str | None = None

    @model_validator(mode="after")
    def _validate_conversation(self) -> Self:
        roles = {t.role for t in self.turns}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("ConversationRow must contain at least one 'user' and one 'assistant' turn")
        return self

    def first_user_prompt(self) -> str:
        for t in self.turns:
            if t.role == "user" and t.content:
                return t.content.strip()
        return ""

    def char_counts(self) -> tuple[int, int]:
        total = learned = 0
        for t in self.turns:
            c = len(t.content or "")
            th = len(t.think or "")
            an = len(t.answer or "")
            tc = sum(len(x.name) + len(str(x.arguments)) for x in (t.tool_calls or []))
            total += c + th + an + tc
            if t.role == "assistant":
                learned += th + an + tc
        return total, learned


class PrefixExitRow(BaseModel, extra="forbid"):
    """Prefix-conditioned loop-exit trajectory (loss masked on `prefix`, learned on `learn`)."""

    id: NonEmptyStr
    group: NonEmptyStr
    effort: EffortLevel
    prefix: NonEmptyStr
    learn: NonEmptyStr
    turns: list[Turn] = Field(default_factory=list)
    tools: ToolsField = False
    lang: str | None = None
    part: str | None = None

    def first_user_prompt(self) -> str:
        for t in self.turns:
            if t.role == "user" and t.content:
                return t.content.strip()
        return ""

    def char_counts(self) -> tuple[int, int]:
        return len(self.prefix) + len(self.learn), len(self.learn)


TrainingRow = PrefixExitRow | ConversationRow
_PREFIX_ADAPTER = TypeAdapter(PrefixExitRow)
_CONV_ADAPTER = TypeAdapter(ConversationRow)


def parse_training_row(raw: dict[str, Any]) -> TrainingRow:
    """Validate a raw JSON dict strictly as `PrefixExitRow` or `ConversationRow`."""
    if "prefix" in raw or "learn" in raw:
        return _PREFIX_ADAPTER.validate_python(raw)
    return _CONV_ADAPTER.validate_python(raw)


class EvalTaskRow(BaseModel, extra="allow"):
    """Validated schema covering all 6 held-out evaluation suite task formats."""

    id: NonEmptyStr
    turns: list[dict[str, Any]] | None = None
    messages: list[dict[str, Any]] | None = None
    prompt: str | None = None

    @model_validator(mode="after")
    def _has_prompt_source(self) -> Self:
        if not (self.turns or self.messages or self.prompt):
            raise ValueError("EvalTaskRow must define one of `turns`, `messages`, or `prompt`")
        return self

    def first_user_prompt(self) -> str:
        if self.prompt:
            return self.prompt.strip()
        for seq in (self.turns or [], self.messages or []):
            for item in seq:
                if item.get("role") == "user" and item.get("content"):
                    return str(item["content"]).strip()
        return ""
