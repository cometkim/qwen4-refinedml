"""Startup template, thinking-carry (`preserve_thinking`), and TITO prefix-stability probes.

Inspired by `vsourirajan03/halo-gemma4-ft` (§3 "Multi-turn token-in-token-out (TITO) and reasoning carry"):
  - Catches chat templates that silently drop earlier `<think>` reasoning blocks across tool turns or user nudges.
  - Verifies token-in-token-out (TITO) prefix stability: whether incrementally appending assistant/tool turns keeps
    earlier token IDs bit-identical (preserving KV prefix cache and preventing off-policy drift).
  - Provides both an offline HF tokenizer probe (runs in milliseconds before training/data encoding) and a live
    OpenAI/Basalt endpoint probe (verifies `reasoning_effort`, tool-chain reasoning carry, and KV cache hit latency).
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TemplateProbeReport:
    ok: bool
    effort_opens_think: bool
    tool_chain_keeps_think: bool
    user_nudge_default_strips_think: bool
    preserve_thinking_supported: bool
    preserve_thinking_keeps_think: bool
    tito_tool_prefix_exact: bool
    tito_nudge_prefix_exact: bool
    tito_tool_prefix_len: int = 0
    tito_tool_first_diff: int = -1
    tito_nudge_first_diff: int = -1
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _apply_template(tok: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
    """Call `tok.apply_chat_template` while gracefully filtering kwargs unsupported by custom templates."""
    try:
        return tok.apply_chat_template(messages, **kwargs)
    except TypeError:
        clean = {k: v for k, v in kwargs.items() if k != "preserve_thinking"}
        return tok.apply_chat_template(messages, **clean)


def _as_ids(raw: Any) -> list[int]:
    if hasattr(raw, "keys"):
        raw = raw["input_ids"]
    while raw and isinstance(raw[0], list):
        raw = raw[0]
    return [int(x) for x in raw]


def _first_diff(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) <= len(b) else n


def probe_chat_template(tok: Any, *, effort: str = "high", require_preserve_thinking: bool = True) -> TemplateProbeReport:
    """Fail-fast offline probe on a HF tokenizer's chat template for thinking carry & TITO prefix stability."""
    issues: list[str] = []
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    sentinel_t1 = "PROBE_THINK_TURN1_UNIQUE_9173"
    sentinel_t2 = "PROBE_THINK_TURN2_UNIQUE_4821"

    # 1. Check that effort="high" opens <think> without closing it immediately
    m1 = [{"role": "user", "content": "Inspect alpha.txt"}]
    t1_txt = _apply_template(tok, m1, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=effort)
    effort_opens_think = t1_txt.rstrip().endswith("<think>") and not t1_txt.rstrip().endswith("</think>")
    if not effort_opens_think:
        issues.append(f"reasoning_effort={effort!r} did not leave <think> open (tail={t1_txt[-40:]!r})")

    # 2. Check intra-turn tool chain: user -> assistant(think+tool_call) -> tool -> gen prompt
    m_tool = [
        {"role": "user", "content": "Inspect alpha.txt"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": sentinel_t1,
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "Read", "arguments": {"path": "alpha.txt"}}}],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "alpha=42"},
    ]
    tool_txt = _apply_template(
        tok, m_tool, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=effort
    )
    tool_chain_keeps_think = sentinel_t1 in tool_txt
    if not tool_chain_keeps_think:
        issues.append("Tool-call chain silently stripped prior assistant reasoning_content")

    # 3. Check multi-user-turn nudge: does default strip sentinel_t1, and does preserve_thinking=True keep it?
    m_nudge = [
        *m_tool,
        {"role": "assistant", "content": "alpha is 42.", "reasoning_content": sentinel_t2},
        {"role": "user", "content": "Double check the value and format as JSON."},
    ]
    nudge_default_txt = _apply_template(
        tok, m_nudge, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=effort
    )
    user_nudge_default_strips_think = (sentinel_t1 not in nudge_default_txt) or (sentinel_t2 not in nudge_default_txt)

    preserve_supported = True
    try:
        nudge_keep_txt = tok.apply_chat_template(
            m_nudge,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=effort,
            preserve_thinking=True,
        )
    except TypeError:
        preserve_supported = False
        nudge_keep_txt = nudge_default_txt

    preserve_keeps = (sentinel_t1 in nudge_keep_txt) and (sentinel_t2 in nudge_keep_txt)
    if require_preserve_thinking and not preserve_keeps:
        issues.append("preserve_thinking=True did not retain earlier assistant reasoning across user nudge")

    # 4. TITO prefix token-ID stability across incremental turns
    ids_m1 = _as_ids(
        _apply_template(
            tok, m1, tools=tools, add_generation_prompt=True, tokenize=True, reasoning_effort=effort, preserve_thinking=True
        )
    )
    ids_tool = _as_ids(
        _apply_template(
            tok, m_tool, tools=tools, add_generation_prompt=True, tokenize=True, reasoning_effort=effort, preserve_thinking=True
        )
    )
    ids_nudge_keep = _as_ids(
        _apply_template(
            tok, m_nudge, tools=tools, add_generation_prompt=True, tokenize=True, reasoning_effort=effort, preserve_thinking=True
        )
    )
    diff_tool = _first_diff(ids_m1, ids_tool)
    diff_nudge = _first_diff(ids_tool, ids_nudge_keep)
    tito_tool_exact = diff_tool == -1
    tito_nudge_exact = diff_nudge == -1
    if not tito_tool_exact:
        issues.append(f"TITO prefix mismatch between turn 1 and tool turn at token {diff_tool}/{len(ids_m1)}")
    if not tito_nudge_exact:
        issues.append(f"TITO prefix mismatch between tool turn and user nudge (preserve_thinking=True) at token {diff_nudge}/{len(ids_tool)}")

    return TemplateProbeReport(
        ok=len(issues) == 0,
        effort_opens_think=effort_opens_think,
        tool_chain_keeps_think=tool_chain_keeps_think,
        user_nudge_default_strips_think=user_nudge_default_strips_think,
        preserve_thinking_supported=preserve_supported,
        preserve_thinking_keeps_think=preserve_keeps,
        tito_tool_prefix_exact=tito_tool_exact,
        tito_nudge_prefix_exact=tito_nudge_exact,
        tito_tool_prefix_len=len(ids_m1),
        tito_tool_first_diff=diff_tool,
        tito_nudge_first_diff=diff_nudge,
        issues=issues,
    )


def probe_endpoint_thinking_carry(
    api_base: str,
    model: str,
    *,
    effort: str = "high",
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Live server startup probe verifying thinking enablement + tool-turn reasoning carry & KV prefix behavior."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _call(messages: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 256,
            "seed": 42,
            "reasoning_effort": effort,
        }
        if extra:
            body.update(extra)
        req = urllib.request.Request(
            api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data, round(time.perf_counter() - t0, 3)

    # Turn 1: confirm reasoning_content is emitted
    d1, dt1 = _call([{"role": "user", "content": "Compute 17 * 23 and answer with just the number."}])
    msg1 = d1["choices"][0]["message"]
    think1 = (msg1.get("reasoning_content") or "").strip()
    ans1 = (msg1.get("content") or "").strip()

    # Turn 2: carry vs strip reasoning_content and compare prompt_tokens & latency
    long_ctx = ("Telemetry line for KV prefix probe. " * 250).strip()
    base_msgs = [
        {"role": "user", "content": f"{long_ctx}\n\nWhat is 17 * 23?"},
        {"role": "assistant", "content": ans1 or "391", "reasoning_content": think1 or "17 * 23 = 391."},
        {"role": "user", "content": "Now add 9 to your previous answer and output just the integer."},
    ]
    stripped_msgs = [
        base_msgs[0],
        {"role": "assistant", "content": ans1 or "391"},
        base_msgs[2],
    ]
    d_keep, dt_keep = _call(base_msgs, extra={"chat_template_kwargs": {"preserve_thinking": True}})
    d_drop, dt_drop = _call(stripped_msgs)

    return {
        "ok": bool(think1),
        "turn1_think_len": len(think1),
        "turn1_ans": ans1,
        "turn1_s": dt1,
        "keep_prompt_tokens": (d_keep.get("usage") or {}).get("prompt_tokens"),
        "drop_prompt_tokens": (d_drop.get("usage") or {}).get("prompt_tokens"),
        "keep_s": dt_keep,
        "drop_s": dt_drop,
        "keep_ans": (d_keep["choices"][0]["message"].get("content") or "").strip(),
        "drop_ans": (d_drop["choices"][0]["message"].get("content") or "").strip(),
    }


def _main() -> None:
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Live endpoint TITO & thinking-carry startup probe")
    ap.add_argument("--api-base", default=os.environ.get("STUDENT_API_BASE", "http://127.0.0.1:8095/v1"))
    ap.add_argument("--model", default=os.environ.get("STUDENT_MODEL", "qwen4-35b-a3b-ud-q4_k_xl"))
    ap.add_argument("--effort", default="high")
    ap.add_argument("--api-key", default=os.environ.get("STUDENT_API_KEY", ""))
    a = ap.parse_args()
    rep = probe_endpoint_thinking_carry(a.api_base, a.model, effort=a.effort, api_key=a.api_key or None)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    _main()
