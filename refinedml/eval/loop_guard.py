"""Real-time streaming infinite-loop detector and SSE client for OpenAI-compatible evals.

Aborts degenerate repetition / hesitation / syllable-breakdown / collapse loops in seconds
by closing the HTTP SSE stream immediately (canceling server-side GPU generation) instead of
waiting 2-5+ minutes for `max_tokens=16384` to fill up.

Calibration goal:
  - 0% false positives on legitimate long math derivations, coding answers, and 95-item JSON/TSV batches
  - Fast early abort (typically within 200-600 tokens of loop onset) across Latin, CJK, Cyrillic,
    Greek, Arabic, Thai, and tool-call JSON payloads.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

_CODE_BLK_RX = re.compile(r"```.*?```", re.S)
_MD_TABLE_LINE_RX = re.compile(r"^\s*\|.*\|\s*$", re.M)
_NL_RUN_RX = re.compile(r"\n{20,}")
# Syllable-breakdown arrow chains inside `<think>` (strictly `→`, never `=` so Python assignments never false-fire).
_SYL_ARROW_RX = re.compile(r"(?:→\s*[\"']?[^\n\"'→]{1,18}[\"']?\s*){10,}")
# Post-loop Korean `?` uncertainty collapse (e.g. "별들의? 십자를? 그리는? ...").
_QMARK_COLLAPSE_RX = re.compile(r"(?:[\uac00-\ud7a3]{1,8}\?\s*){7,}")
# Strict pre-tool-call hesitation lines ("Let me write the file. OK. Now. Writing...").
_HESIT_LINE_RX = re.compile(
    r"^(?:"
    r"(?:ok|okay|alright|right|yes|done|ready|now|so|well|good|great|fine|wait|next|go|begin|start|proceed|writing|outputting|calling|saving|creating)[\s.,!:;-]*"
    r"|(?:let(?:'s| me| us)|i(?:'ll| will| am going to|'m going to| should| need to| can)|time to|ready to|going to|now (?:let(?:'s| me)|i(?:'ll| will)|write|output|call|save|create))\s+"
    r"(?:write|output|save|create|call|emit|generate|produce|make|run|do|put|finish|start|proceed|begin)\b.*"
    r"|(?:writing|outputting|saving|calling|creating|generating)\s+(?:now|it|the\b|this\b|file|script|json|out|tool).*"
    r")$",
    re.I,
)


def loop_guard_enabled() -> bool:
    """True unless explicitly disabled via `REFINEDML_STREAM_LOOP_GUARD=0|false|off`."""
    raw = (os.environ.get("REFINEDML_STREAM_LOOP_GUARD") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _has_periodic_tail(s: str, *, min_p: int = 4, max_p: int = 240, min_reps: int = 8, min_span: int = 240) -> bool:
    """Return True if `s` ends with an exact periodic cycle of length `p in [min_p, max_p]`."""
    n_orig = len(s)
    if n_orig < min_span:
        return False
    # Allow up to 2 trailing delimiter/closing chars (e.g. `]}`, `."`) after the repeating cycle.
    for trim in (0, 1, 2):
        n = n_orig - trim
        if n < min_span:
            break
        upper = min(max_p, n // min_reps)
        tail4 = s[n - 4 : n]
        for p in range(min_p, upper + 1):
            # Fast O(1) rejection before any slice allocation: the previous period must end with the same 4 chars.
            if s[n - p - 4 : n - p] != tail4:
                continue
            reps = max(min_reps, (min_span + p - 1) // p)
            span = p * reps
            if span > n:
                continue
            unit = s[n - p : n]
            # Skip low-entropy separator/punctuation/zero runs (e.g. "--------", "========", "00000000").
            if len(set(unit)) < 4:
                continue
            if s[n - span : n] == unit * reps:
                return True
    return False


def detect_text_loop(text: str, *, is_answer: bool = False) -> str | None:
    """Check the trailing window of `think` or `answer` text for a confirmed infinite loop.

    Returns a short machine-readable reason code (e.g. `"periodic_tail"`, `"ngram_rep"`, `"hesit_loop"`)
    or `None` when the text looks healthy.
    """
    if not text or len(text) < 180:
        return None
    tail = text[-4500:]
    if _NL_RUN_RX.search(tail):
        return "nl_run"
    if _QMARK_COLLAPSE_RX.search(tail):
        return "qmark_collapse"
    if not is_answer and _SYL_ARROW_RX.search(tail):
        return "syl_arrow"

    clean = _MD_TABLE_LINE_RX.sub(" ", _CODE_BLK_RX.sub(" ", tail)) if is_answer else tail

    # 1. Exact periodic suffix cycle (catches CJK/Thai/Latin sentence loops & token stutter immediately)
    compact = re.sub(r"\s+", "", clean[-2600:])
    if _has_periodic_tail(compact, min_p=4, max_p=240, min_reps=8, min_span=240):
        return "periodic_tail"

    # 2. Exact repeating non-trivial line burst in the recent tail
    lines = [ln.strip() for ln in clean[-3200:].splitlines() if len(ln.strip()) >= 18]
    if len(lines) >= 10:
        recent_lines = lines[-24:]
        top_ln, top_cnt = collections.Counter(recent_lines).most_common(1)[0]
        if top_cnt >= 8 and len(set(top_ln)) >= 6:
            return "line_rep"

    # 3. Dense 6-word n-gram repetition in the recent 650-word window
    ws = clean[-4000:].split()
    if len(ws) >= 60:
        recent_ws = ws[-650:]
        ng = collections.Counter(" ".join(recent_ws[i : i + 6]) for i in range(len(recent_ws) - 5))
        top_ng, cnt = ng.most_common(1)[0]
        if cnt >= 12 and len(set(top_ng.replace(" ", ""))) >= 6:
            return "ngram_rep"

    # 4. Non-adjacent 24-char shingle burst in spaceless tail (catches interleaved CJK/Thai prose loops
    #    without false-firing on a repeated 20-char proper noun being checked across paragraphs in <think>).
    if len(compact) >= 480:
        k = 24
        min_shingle = 10 if is_answer else 14
        counts: collections.Counter[str] = collections.Counter()
        last_pos: dict[str, int] = {}
        for i in range(0, len(compact) - k + 1, 5):
            g = compact[i : i + k]
            if len(set(g)) <= 4:
                continue
            if i - last_pos.get(g, -k) >= k:
                counts[g] += 1
                last_pos[g] = i
        if counts and counts.most_common(1)[0][1] >= min_shingle:
            return "shingle_rep"

    # 5. Pre-tool-call hesitation doom loop inside `<think>` ("Let me write it. OK. Writing now...")
    if not is_answer:
        raw_units = [u.strip() for u in re.split(r"\n+|(?<=[.!?])\s+", tail[-2500:]) if u.strip()]
        if len(raw_units) >= 15:
            flags = [len(u.split()) <= 10 and bool(_HESIT_LINE_RX.match(u)) for u in raw_units]
            win = 15
            for i in range(len(raw_units) - win + 1):
                if sum(flags[i : i + win]) >= 12:
                    return "hesit_loop"

    return None


def detect_tool_args_loop(args_text: str) -> str | None:
    """Check streaming tool-call argument JSON for exact repeating-block doom loops.

    Deliberately restricts detection to exact periodic suffix cycles and blank-newline floods
    so legitimate 95-item localization JSON/TSV payloads with repeated keys never false-fire.
    """
    if not args_text or len(args_text) < 400:
        return None
    tail = args_text[-3200:]
    if _NL_RUN_RX.search(tail):
        return "tool_nl_run"
    compact = re.sub(r"\s+", "", tail)
    if _has_periodic_tail(compact, min_p=8, max_p=300, min_reps=8, min_span=320):
        return "tool_periodic"
    return None


class StreamLoopDetector:
    """Incremental low-overhead loop detector fed SSE chunks from `/v1/chat/completions`."""

    def __init__(self, *, check_every_chars: int = 160) -> None:
        self.check_every_chars = max(32, int(check_every_chars))
        self._think_buf: list[str] = []
        self._answer_buf: list[str] = []
        self._tool_bufs: dict[int, list[str]] = {}
        self._think_len = 0
        self._answer_len = 0
        self._tool_lens: dict[int, int] = {}
        self._since_think = 0
        self._since_answer = 0
        self._since_tool: dict[int, int] = {}
        self.aborted_reason: str | None = None

    @staticmethod
    def _tail_text(parts: list[str], limit: int = 4800) -> str:
        if not parts:
            return ""
        joined = "".join(parts)
        if len(joined) > limit * 2:
            del parts[:-1]
            parts[0] = joined[-limit:]
            return parts[0]
        return joined[-limit:]

    def feed_think(self, chunk: str) -> str | None:
        if not chunk or self.aborted_reason:
            return self.aborted_reason
        self._think_buf.append(chunk)
        n = len(chunk)
        self._think_len += n
        self._since_think += n
        if self._think_len >= 180 and self._since_think >= self.check_every_chars:
            self._since_think = 0
            hit = detect_text_loop(self._tail_text(self._think_buf), is_answer=False)
            if hit:
                self.aborted_reason = f"think:{hit}"
                return self.aborted_reason
        return None

    def feed_answer(self, chunk: str) -> str | None:
        if not chunk or self.aborted_reason:
            return self.aborted_reason
        self._answer_buf.append(chunk)
        n = len(chunk)
        self._answer_len += n
        self._since_answer += n
        if self._answer_len >= 240 and self._since_answer >= self.check_every_chars:
            self._since_answer = 0
            hit = detect_text_loop(self._tail_text(self._answer_buf), is_answer=True)
            if hit:
                self.aborted_reason = f"answer:{hit}"
                return self.aborted_reason
        return None

    def feed_tool_args(self, idx: int, chunk: str) -> str | None:
        if not chunk or self.aborted_reason:
            return self.aborted_reason
        buf = self._tool_bufs.setdefault(idx, [])
        buf.append(chunk)
        n = len(chunk)
        self._tool_lens[idx] = self._tool_lens.get(idx, 0) + n
        self._since_tool[idx] = self._since_tool.get(idx, 0) + n
        if self._tool_lens[idx] >= 400 and self._since_tool[idx] >= self.check_every_chars:
            self._since_tool[idx] = 0
            hit = detect_tool_args_loop(self._tail_text(buf, limit=3400))
            if hit:
                self.aborted_reason = f"tool:{hit}"
                return self.aborted_reason
        return None


def _parse_non_stream_json(data: dict[str, Any]) -> dict[str, Any]:
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    calls: list[dict[str, Any]] = []
    for c in msg.get("tool_calls") or []:
        f = c.get("function") or {}
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append(
            {
                "name": f.get("name") or c.get("name", ""),
                "arguments": args if isinstance(args, dict) else {},
                "id": c.get("id") or f"call_{len(calls)}",
            }
        )
    usage = data.get("usage") or {}
    comp_det = usage.get("completion_tokens_details") or {}
    return {
        "think": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "answer": msg.get("content") or "",
        "tool_calls": calls,
        "finish": ch.get("finish_reason"),
        "reasoning_tokens": comp_det.get("reasoning_tokens") or usage.get("reasoning_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def post_chat_stream(
    url: str,
    body: dict[str, Any],
    *,
    timeout: float = 3600.0,
    tries: int = 3,
    api_key: str | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    on_abort: Any = None,
) -> dict[str, Any]:
    """Send a streaming `/v1/chat/completions` request with real-time early loop abort.

    Closes the HTTP response stream immediately when `StreamLoopDetector` detects a confirmed
    infinite loop, returning `finish="loop_abort"` and `loop_abort_reason`. Gracefully parses
    standard JSON responses if the endpoint ignores `stream=True`, and strips `stream_options`
    automatically if an older proxy rejects it with HTTP 400.
    """
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    full_url = url.rstrip("/")
    if not full_url.endswith("/chat/completions"):
        if full_url.endswith("/v1"):
            full_url += "/chat/completions"
        else:
            full_url += "/v1/chat/completions"

    include_stream_opts = True
    last_err: Exception | None = None
    open_fn = opener.open if opener is not None else urllib.request.urlopen

    for attempt in range(max(1, tries)):
        req_body = dict(body)
        req_body["stream"] = True
        if include_stream_opts:
            req_body["stream_options"] = {"include_usage": True}
        else:
            req_body.pop("stream_options", None)

        det = StreamLoopDetector()
        think_parts: list[str] = []
        ans_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        think_chunks = 0
        total_chunks = 0
        t0 = time.monotonic()

        try:
            req = urllib.request.Request(full_url, data=json.dumps(req_body).encode("utf-8"), headers=headers)
            with open_fn(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "application/json" in ctype and "text/event-stream" not in ctype:
                    return _parse_non_stream_json(json.loads(resp.read().decode("utf-8", errors="replace")))

                aborted_reason: str | None = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        # Handle servers that return JSON without setting Content-Type: application/json
                        if line.startswith("{") and total_chunks == 0:
                            rest = raw_line + resp.read()
                            return _parse_non_stream_json(json.loads(rest.decode("utf-8", errors="replace")))
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue

                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta") or {}

                    r_tok = delta.get("reasoning_content")
                    if r_tok is None:
                        r_tok = delta.get("reasoning")
                    if r_tok:
                        think_parts.append(r_tok)
                        think_chunks += 1
                        total_chunks += 1
                        aborted_reason = det.feed_think(r_tok)
                        if aborted_reason:
                            break

                    c_tok = delta.get("content")
                    if c_tok:
                        ans_parts.append(c_tok)
                        total_chunks += 1
                        aborted_reason = det.feed_answer(c_tok)
                        if aborted_reason:
                            break

                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        slot = tc_acc.setdefault(idx, {"id": "", "name": "", "args": []})
                        if tc_delta.get("id"):
                            slot["id"] = tc_delta["id"]
                        fn_d = tc_delta.get("function") or {}
                        if fn_d.get("name"):
                            slot["name"] += fn_d["name"]
                        a_part = fn_d.get("arguments")
                        if a_part:
                            slot["args"].append(a_part)
                            total_chunks += 1
                            aborted_reason = det.feed_tool_args(idx, a_part)
                            if aborted_reason:
                                break
                    if aborted_reason:
                        break

                if aborted_reason:
                    # Explicitly close underlying socket so inference server aborts generation immediately.
                    with contextlib.suppress(Exception):
                        resp.close()
                    think_txt = "".join(think_parts)
                    ans_txt = "".join(ans_parts)
                    tool_arg_chars = sum(len("".join(v["args"])) for v in tc_acc.values())
                    est_rt = max(think_chunks, len(think_txt) // 4) if think_txt else 0
                    est_ct = max(total_chunks, (len(think_txt) + len(ans_txt) + tool_arg_chars) // 4)
                    if callable(on_abort):
                        with contextlib.suppress(Exception):
                            on_abort(aborted_reason, len(think_txt) + len(ans_txt) + tool_arg_chars, time.monotonic() - t0)
                    return {
                        "think": think_txt,
                        "answer": ans_txt,
                        "tool_calls": [],
                        "finish": "loop_abort",
                        "loop_abort_reason": aborted_reason,
                        "reasoning_tokens": est_rt,
                        "completion_tokens": est_ct,
                    }

            # Completed stream cleanly: assemble tool calls & usage
            calls: list[dict[str, Any]] = []
            for idx in sorted(tc_acc):
                slot = tc_acc[idx]
                raw_args = "".join(slot["args"])
                parsed_args: Any = {}
                if raw_args:
                    try:
                        parsed_args = json.loads(raw_args)
                    except ValueError:
                        parsed_args = {}
                calls.append(
                    {
                        "name": slot["name"],
                        "arguments": parsed_args if isinstance(parsed_args, dict) else {},
                        "id": slot["id"] or f"call_{len(calls)}",
                    }
                )
            comp_det = (usage.get("completion_tokens_details") or {}) if isinstance(usage, dict) else {}
            rt = comp_det.get("reasoning_tokens") or (usage.get("reasoning_tokens") if isinstance(usage, dict) else None)
            ct = usage.get("completion_tokens") if isinstance(usage, dict) else None
            think_txt = "".join(think_parts)
            ans_txt = "".join(ans_parts)
            if rt is None and think_txt:
                rt = max(think_chunks, len(think_txt) // 4)
            if ct is None and (think_txt or ans_txt or calls):
                ct = max(total_chunks, (len(think_txt) + len(ans_txt)) // 4)
            return {
                "think": think_txt,
                "answer": ans_txt,
                "tool_calls": calls,
                "finish": finish_reason or ("tool_calls" if calls else "stop"),
                "reasoning_tokens": rt,
                "completion_tokens": ct,
            }
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 400 and include_stream_opts:
                include_stream_opts = False
                continue
            if attempt + 1 < tries:
                time.sleep(3)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < tries:
                time.sleep(3)

    raise RuntimeError(f"gave up on /v1/chat/completions (stream): {str(last_err)[:200]}")
