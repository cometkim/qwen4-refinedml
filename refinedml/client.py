"""Engine-neutral OpenAI-compatible HTTP client for Student and Teacher endpoints.

This module intentionally has ZERO knowledge of inference server implementations
(Strata, Basalt, vLLM, SGLang, llama.cpp, hosted APIs). Point `STUDENT_API_BASE`
and `TEACHER_API_BASE` at any OpenAI-compatible `/v1/chat/completions` server.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from refinedml.config import EndpointConfig, get_student_endpoint, get_teacher_endpoint

_THINK_RX = re.compile(r"<think>(.*?)</think>\s*(.*)", re.S)


@dataclass
class ChatReply:
    think: str
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish: str = ""
    prompt_tokens: int = 0
    reasoning_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class OpenAICompatClient:
    """Zero-dependency OpenAI-compatible Chat Completions client."""

    def __init__(self, endpoint: EndpointConfig, timeout_s: float = 600.0, retries: int = 3):
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.retries = retries
        # Bypass system proxies for loopback/LAN endpoints unless explicitly configured
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            h["Authorization"] = f"Bearer {self.endpoint.api_key}"
        return h

    def health(self, timeout_s: float = 5.0) -> tuple[bool, dict[str, Any]]:
        """Probe `/health` or `/v1/models` to check if an OpenAI-compatible server is ready."""
        for url in (f"{self.endpoint.root_url}/health", f"{self.endpoint.api_base}/models"):
            req = urllib.request.Request(url, headers=self._headers(), method="GET")
            try:
                with self._opener.open(req, timeout=timeout_s) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    data = json.loads(body) if body.strip().startswith("{") else {"raw": body[:200]}
                    if isinstance(data, dict) and data.get("loaded") is False:
                        return False, data
                    return True, data
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                continue
        return False, {"error": f"unreachable: {self.endpoint.api_base}"}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.6,
        max_tokens: int = 16384,
        effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ChatReply:
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
        elif effort in ("low", "medium", "high"):
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = tools
        if seed is not None:
            payload["seed"] = seed
        if extra:
            payload.update(extra)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = f"{self.endpoint.api_base}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
            try:
                with self._opener.open(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                elapsed = time.perf_counter() - t0
                return self._parse_reply(data, elapsed)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2.0 * (attempt + 1), 8.0))
        raise RuntimeError(f"Chat request failed after {self.retries} attempts ({url}): {last_err}")

    @staticmethod
    def _parse_reply(data: dict[str, Any], elapsed_s: float) -> ChatReply:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        think = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not think and "<think>" in content:
            m = _THINK_RX.search(content)
            if m:
                think, content = m.group(1).strip(), m.group(2).strip()
        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        rtok = int(comp_details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
        ctok = int(usage.get("completion_tokens") or 0)
        ptok = int(usage.get("prompt_tokens") or 0)

        tcs: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                with contextlib.suppress(json.JSONDecodeError):
                    args = json.loads(args)
            tcs.append({"id": tc.get("id", ""), "name": fn.get("name", ""), "arguments": args})

        return ChatReply(
            think=think,
            answer=content,
            tool_calls=tcs,
            finish=str(choice.get("finish_reason") or ""),
            prompt_tokens=ptok,
            reasoning_tokens=rtok,
            completion_tokens=ctok,
            elapsed_s=elapsed_s,
            raw=data,
        )

    def probe_throughput(self, prompt: str = "Count from 1 to 20 separated by spaces.") -> dict[str, Any]:
        """Measure live endpoint round-trip latency and generation tok/s."""
        ok, info = self.health()
        if not ok:
            return {"ok": False, "error": info}
        reply = self.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=64,
            effort="off",
        )
        toks = max(reply.completion_tokens, len(reply.answer.split()))
        tps = toks / max(reply.elapsed_s, 1e-3)
        return {
            "ok": True,
            "api_base": self.endpoint.api_base,
            "model": self.endpoint.model,
            "completion_tokens": toks,
            "elapsed_s": round(reply.elapsed_s, 3),
            "tok_per_s": round(tps, 1),
        }


def student_client(
    api_base: str | None = None, model: str | None = None, api_key: str | None = None
) -> OpenAICompatClient:
    return OpenAICompatClient(get_student_endpoint(api_base=api_base, model=model, api_key=api_key))


def teacher_client(
    api_base: str | None = None, model: str | None = None, api_key: str | None = None
) -> OpenAICompatClient:
    return OpenAICompatClient(get_teacher_endpoint(api_base=api_base, model=model, api_key=api_key))
