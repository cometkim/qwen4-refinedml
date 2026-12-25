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
    arguments: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel, extra="forbid"):
    role: TurnRole
    content: str | None = None
    think: str | None = None
    answer: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    issues: list[Any] | None = None
    focus: list[Any] | None = None
    mask: bool | None = None

    @model_validator(mode="after")
    def _validate_role_fields(self) -> Self:
        if self.role in ("system", "user") and not (self.content or "").strip():
            raise ValueError(f"role={self.role!r} requires non-empty `content`")
        if self.role == "tool" and (self.content is None or not (self.tool_call_id or "").strip()):
            raise ValueError("role='tool' requires both `content` and `tool_call_id`")
        if self.role == "assistant":
            has_ans = bool((self.answer or "").strip())
            has_tc = bool(self.tool_calls)
            if not has_ans and not has_tc:
                raise ValueError("role='assistant' requires non-empty `answer` or `tool_calls`")
            if self.focus is not None:
                ans_len = len((self.answer or "").strip())
                for item in self.focus:
                    if not isinstance(item, list) or len(item) < 2:
                        raise ValueError(f"invalid focus range entry: {item!r}")
                    s, e = int(item[0]), int(item[1])
                    if s < 0 or e < s or e > ans_len:
                        raise ValueError(f"focus range [{s}, {e}) out of bounds for answer len {ans_len}")
        return self


class ConversationRow(BaseModel, extra="forbid"):
    """Standard single-turn, multi-turn, or tool-calling training trajectory."""

    id: NonEmptyStr
    group: NonEmptyStr
    effort: EffortLevel
    turns: Annotated[list[Turn], Field(min_length=2)]
    tools: ToolsField = False
    history: Literal["keep", "drop"] | None = None
    preserve_thinking: bool | None = None
    learn_last_n: Annotated[int, Field(ge=1)] | None = None
    part: str | None = None
    lang: str | None = None
    fresh: bool | None = None
    val: bool | str | None = None
    kl_only: bool = False

    @model_validator(mode="after")
    def _validate_conversation(self) -> Self:
        roles = {t.role for t in self.turns}
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("ConversationRow must contain at least one 'user' and one 'assistant' turn")
        if self.turns[-1].role != "assistant":
            raise ValueError("ConversationRow must end on an 'assistant' turn")
        has_tc = any(bool(t.tool_calls) for t in self.turns if t.role == "assistant")
        if has_tc and not self.tools:
            raise ValueError("ConversationRow has tool_calls but `tools` is False/empty")
        seen_ids: set[str] = set()
        ass_turns = [t for t in self.turns if t.role == "assistant"]
        keep_hist = (self.history or "keep") == "keep"
        eff_learned = []
        for idx_a, t in enumerate(ass_turns):
            if t.mask:
                eff_learned.append(False)
            elif self.learn_last_n is not None:
                eff_learned.append(idx_a >= len(ass_turns) - int(self.learn_last_n))
            else:
                eff_learned.append(keep_hist or idx_a == len(ass_turns) - 1)
        if not any(eff_learned):
            raise ValueError("ConversationRow has zero effective learned assistant turns (check mask/history/learn_last_n)")
        for t in self.turns:
            if t.role == "assistant" and t.tool_calls:
                for c in t.tool_calls:
                    if c.id:
                        seen_ids.add(c.id)
            elif t.role == "tool" and (not seen_ids or t.tool_call_id not in seen_ids):
                raise ValueError(f"role='tool' tool_call_id={t.tool_call_id!r} not declared by prior assistant turn")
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
    turns: Annotated[list[Turn], Field(min_length=1)]
    tools: ToolsField = False
    lang: str | None = None
    part: str | None = None

    @model_validator(mode="after")
    def _validate_prefix_exit(self) -> Self:
        if self.effort == "off":
            raise ValueError("PrefixExitRow cannot use effort='off'")
        if "</think>" not in self.learn:
            raise ValueError("PrefixExitRow `learn` must contain '</think>'")
        return self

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
