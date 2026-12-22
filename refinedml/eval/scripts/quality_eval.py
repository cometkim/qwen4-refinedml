"""Self-contained OpenAI-compatible helper for MMLU / HumanEval / GSM8K regression checks."""
from __future__ import annotations

import collections
import json
import os
import re
import time
import urllib.request
from typing import Any


def chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    effort: str = "off",
    max_tokens: int = 1024,
    sampling: dict[str, Any] | None = None,
    budget: int | None = None,
) -> dict[str, Any]:
    off_override = os.environ.get("OFF_EFFORT_OVERRIDE", "").strip() if effort in ("off", "none") else ""
    eff_val = off_override or ("none" if effort in ("off", "none") else effort)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning_effort": eff_val,
    }
    if effort in ("off", "none") and not off_override:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if sampling:
        body.update(sampling)
    if budget is not None:
        body["thinking_budget"] = budget

    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("STUDENT_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        from refinedml.eval.loop_guard import loop_guard_enabled, post_chat_stream

        use_guard = loop_guard_enabled()
    except Exception:
        use_guard = False
        post_chat_stream = None  # type: ignore[assignment]
    if use_guard and post_chat_stream is not None:
        try:
            r = post_chat_stream(url, body, timeout=600.0, tries=3, api_key=api_key, opener=opener)
            return {
                "answer": (r.get("answer") or "").strip(),
                "reasoning": (r.get("think") or "").strip(),
                "finish": r.get("finish") or "",
                "completion_tokens": int(r.get("completion_tokens") or 0),
                "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            }
        except Exception as exc:
            return {"answer": "", "reasoning": "", "finish": "error", "completion_tokens": 0, "reasoning_tokens": 0, "error": str(exc)}
    last_err = ""
    for _ in range(3):
        try:
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
            with opener.open(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            usage = data.get("usage") or {}
            comp_det = usage.get("completion_tokens_details") or {}
            return {
                "answer": (msg.get("content") or "").strip(),
                "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
                "finish": ch.get("finish_reason") or "",
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "reasoning_tokens": int(comp_det.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2)
    return {"answer": "", "reasoning": "", "finish": "error", "completion_tokens": 0, "reasoning_tokens": 0, "error": last_err}


_LETTER_RX = re.compile(r"(?:^|\b)([ABCD])(?:\b|$)")


def grade_letter(text: str | None) -> str | None:
    if not text:
        return None
    s = text.strip()
    if len(s) == 1 and s in "ABCD":
        return s
    m = re.search(r"(?:answer|option)\s*(?:is|:)\s*\*?\*?([ABCD])\b", s, re.I)
    if m:
        return m.group(1).upper()
    hits = _LETTER_RX.findall(s.splitlines()[-1])
    return hits[-1] if hits else None


def load_prompts() -> tuple[list[str], list[str], list[dict[str, str]], list[dict[str, str]]]:
    """Load round-robin 300-item MMLU sample and 40-item GSM8K sample from Hugging Face datasets."""
    from datasets import load_dataset  # type: ignore

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    by_subject: dict[str, list[Any]] = collections.defaultdict(list)
    for row in mmlu:
        by_subject[row["subject"]].append(row)
    sample: list[Any] = []
    subjects = sorted(by_subject)
    while len(sample) < 300:
        for subject in subjects:
            if by_subject[subject] and len(sample) < 300:
                sample.append(by_subject[subject].pop(0))
    letters = "ABCD"
    mmlu_items = [
        {
            "prompt": "Solve this multiple-choice question. Answer with only the letter of the correct option.\n\n"
            f"Question: {row['question']}\n"
            + "\n".join(f"{letter}. {choice}" for letter, choice in zip(letters, row["choices"], strict=False))
            + "\n\nAnswer:",
            "gold": letters[row["answer"]],
        }
        for row in sample
    ]

    gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    gsm8k_items = [
        {
            "prompt": "Solve this problem. Reason step by step, then give the final numeric answer on the last line "
            f"in the form '#### <number>'.\n\n{row['question']}",
            "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for row in list(gsm8k)[:40]
    ]
    return [], [], mmlu_items, gsm8k_items
