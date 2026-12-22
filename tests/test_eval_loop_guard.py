"""Tests for real-time streaming loop detection/abort and 5-way distributed extra-stress topologies."""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "refinedml" / "eval" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from refinedml.dashboard import detect_eval_progress  # noqa: E402
from refinedml.eval.loop_guard import (  # noqa: E402
    StreamLoopDetector,
    detect_text_loop,
    detect_tool_args_loop,
    post_chat_stream,
)
from refinedml.scheduler import compute_schedule, load_multi_topology  # noqa: E402


def test_stream_loop_detector_catches_all_degenerate_loop_patterns() -> None:
    # 1) Periodic CJK/Latin/Thai sentence loop
    det = StreamLoopDetector(check_every_chars=64)
    hit = None
    for _ in range(30):
        hit = det.feed_think("分かりました。次のステップに進みましょう。")
        if hit:
            break
    assert hit is not None and hit.startswith("think:")

    # 2) Pre-tool hesitation doom loop
    det_h = StreamLoopDetector(check_every_chars=64)
    hesit_trace = (
        "Let me write the file.\nOK.\nLet me write the script.\nNow.\nWriting.\n"
        "Let me write it.\nOK.\nWriting now.\nLet me write the file.\nNow.\n"
        "OK.\nWriting.\nLet me write the script.\nReady.\nWriting now.\nOK.\n"
        "Let me output the file.\nNow.\nWriting now.\n"
    )
    hit_h = det_h.feed_think(hesit_trace)
    assert hit_h == "think:hesit_loop"

    # 3) Dense 6-word n-gram loop in <think>
    det_ng = StreamLoopDetector(check_every_chars=64)
    hit_ng = None
    for i in range(25):
        hit_ng = det_ng.feed_think(f"Step {i}: we need to double check the exact final output format carefully. ")
        if hit_ng:
            break
    assert hit_ng == "think:ngram_rep"

    # 4) Syllable arrow breakdown chain in <think>
    assert detect_text_loop("prefix " + " ".join("→ ト" for _ in range(14)) + (" x" * 120)) == "syl_arrow"

    # 5) Korean `?` collapse
    assert detect_text_loop(("앞부분 설명입니다. " * 20) + "별들의? 십자를? 그리는? 빛나는? 어둠을? 뚫는? 성스러운? 창이?") == "qmark_collapse"

    # 6) Newline flood
    assert detect_text_loop(("normal line\n" * 30) + ("\n" * 24), is_answer=True) == "nl_run"

    # 7) Tool-call JSON argument repetition loop
    bad_args = '{"items": [' + ",".join('{"i":"jpA_001","ko":"비가 내린다"}' for _ in range(18)) + "]}"
    assert detect_tool_args_loop(bad_args) == "tool_periodic"


def test_stream_loop_detector_zero_false_positives_on_legit_long_outputs() -> None:
    # 1) Legitimate 95-item JSON Write payload with repeated control codes and distinct IDs
    items = [
        {"i": f"jpA_{k:03d}", "ko": f"\\C[6]항목 {k}\\C[0]: {k * 3 + 7}번째 대사입니다 (HP \\V[{k}])."}
        for k in range(95)
    ]
    good_tool_args = json.dumps({"path": "out/batch_ko.json", "content": json.dumps(items, ensure_ascii=False)})
    det = StreamLoopDetector(check_every_chars=64)
    for i in range(0, len(good_tool_args), 64):
        assert det.feed_tool_args(0, good_tool_args[i : i + 64]) is None

    # 2) Legitimate Python dataclass assignments inside <think> (must NOT trip syl_arrow!)
    py_think = "\n".join(f"    field_{k}: float = {k}.0  # parameter {k} for hydraulic model" for k in range(40))
    assert detect_text_loop(py_think, is_answer=False) is None

    # 3) Legitimate Markdown table + horizontal rule + fenced code in answer
    md_ans = (
        "Here is the summary:\n\n"
        + ("-" * 80)
        + "\n| id | status | note |\n|---|---|---|\n"
        + "\n".join(f"| row_{i:02d} | ok | translated entry number {i} |" for i in range(40))
        + "\n```python\n"
        + "\n".join(f"x_{i} = x_{i} + 1  # repeated code pattern" for i in range(40))
        + "\n```\n"
    )
    assert detect_text_loop(md_ans, is_answer=True) is None


class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
    chunks_sent = 0
    mode = "normal"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def _send(obj: dict) -> bool:
            try:
                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                type(self).chunks_sent += 1
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        if type(self).mode == "normal":
            self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()
            _send({"choices": [{"index": 0, "delta": {"reasoning_content": "Let me solve this. "}, "finish_reason": None}]})
            _send({"choices": [{"index": 0, "delta": {"content": "Final answer."}, "finish_reason": None}]})
            _send(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_1", "function": {"name": "Write", "arguments": '{"path":"a.txt",'}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            )
            _send(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '"content":"hello"}'}}]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )
            _send(
                {
                    "choices": [],
                    "usage": {"completion_tokens": 18, "completion_tokens_details": {"reasoning_tokens": 6}},
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        # Infinite-loop mode: stream 500 identical repeating reasoning sentences with tiny pauses
        for _ in range(500):
            if not _send(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": "We must check this exact line again and again. "},
                            "finish_reason": None,
                        }
                    ]
                }
            ):
                break
            time.sleep(0.002)


def test_post_chat_stream_reassembles_normal_and_aborts_infinite_loop() -> None:
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1) Normal stream: reassembles reasoning, content, chunked tool_calls, and usage cleanly
        _MockSSEHandler.mode = "normal"
        _MockSSEHandler.chunks_sent = 0
        res = post_chat_stream(base, {"model": "demo", "messages": [{"role": "user", "content": "hi"}]})
        assert res["think"] == "Let me solve this. "
        assert res["answer"] == "Final answer."
        assert res["finish"] == "tool_calls"
        assert res["reasoning_tokens"] == 6
        assert res["completion_tokens"] == 18
        assert res["tool_calls"] == [{"name": "Write", "arguments": {"path": "a.txt", "content": "hello"}, "id": "call_1"}]

        # 2) Looping stream: aborts early (far before 500 chunks!) and sets finish="loop_abort"
        _MockSSEHandler.mode = "loop"
        _MockSSEHandler.chunks_sent = 0
        aborts: list[str] = []
        res_loop = post_chat_stream(
            base,
            {"model": "demo", "messages": [{"role": "user", "content": "loop"}]},
            on_abort=lambda why, _c, _s: aborts.append(why),
        )
        assert res_loop["finish"] == "loop_abort"
        assert res_loop.get("loop_abort_reason", "").startswith("think:")
        assert aborts and aborts[0].startswith("think:")
        # Must abort well before all 500 chunks were streamed
        assert _MockSSEHandler.chunks_sent < 60
    finally:
        srv.shutdown()
        srv.server_close()


def test_scorers_treat_loop_abort_as_loop_failure() -> None:
    import p4_cotstress_eval as cs
    import p4_eval as ev
    import p4_rpgbatch_eval as rpg
    import p4_translit_eval as tl

    # 1) p4_eval (core + euro6)
    t_core = {
        "id": "demo-trans",
        "kind": "trans",
        "tgt": "ko",
        "turns": [{"role": "user", "content": "Translate: Hello"}],
        "ref": {"answer": "안녕하세요"},
    }
    d_core = {
        "id": "demo-trans",
        "finish": "loop_abort",
        "reasoning_tokens": 300,
        "turns": [
            {"role": "user", "content": "Translate: Hello"},
            {"role": "assistant", "think": "repeat...", "answer": "", "tool_calls": []},
        ],
    }
    m_core = ev.score(t_core, d_core)
    assert m_core["cut"] is True and m_core["loop"] is True and m_core["hard"] is True

    # 2) translit
    t_tl = {"id": "tl1", "tgt": "ko", "prompt": "SAGA", "checks": [{"src": "SAGA", "good": ["사가"], "bad": ["서가"]}]}
    s_tl = tl.score_run(t_tl, {"think": "", "answer": "", "finish": "loop_abort", "rtok": 200})
    assert s_tl["loop"] is True

    # 3) rpgbatch
    t_rpg = {
        "id": "r1",
        "cat": "rpg_write",
        "tgt": "ko",
        "expect_tool": "Write",
        "expect_kind": "json",
        "out_key": "ko",
        "entries": [{"i": "a", "s": "hi"}],
    }
    s_rpg = rpg._score_row(t_rpg, {"reasoning": "", "answer": "", "tool_calls": [], "finish_reason": "loop_abort"})
    assert s_rpg["rep"] is True and s_rpg["malformed"] is True

    # 4) cotstress
    t_cs = {"id": "c1", "cat": "kata_text", "tgt": "ko", "use_tools": False, "expect_rows": 0}
    s_cs = cs._score_row(t_cs, {"think": "", "answer": "", "tool_calls": [], "finish_reason": "loop_abort"})
    assert s_cs["loop"] is True


@pytest.mark.parametrize(
    "topo_rel",
    [
        "configs/topology-spark-5090-r4-basalt.toml",
        "configs/topology-spark-5090-eval-pack-basalt.toml",
    ],
)
def test_split_extra_stress_suites_are_independently_distributable(topo_rel: str) -> None:
    import re

    cfg = load_multi_topology(REPO / topo_rel)
    tasks = {t.id: t for t in cfg.tasks}
    split_ids = (
        "eval-euro6",
        "eval-toolbatch",
        "eval-translit",
        "eval-rpgbatch",
        "eval-cotstress",
        "eval-humaneval",
        "eval-mmlu",
        "eval-gsm8k",
    )
    assert "eval-extra-stress" not in tasks
    assert "eval-code-mmlu" not in tasks
    # Hard guardrail: no eval task in active Basalt topologies may bundle comma-separated `--suites a,b`!
    for t in cfg.tasks:
        m = re.search(r"--suites\s+([^\s]+)", t.cmd)
        assert not (m and "," in m.group(1)), f"bundled multi-suite task `{t.id}` in {topo_rel}: {m.group(0)}"
    for sid in split_ids:
        assert sid in tasks, f"missing {sid} in {topo_rel}"
        assert tasks[sid].movable is True
        assert tasks[sid].preferred_node is None
        assert sid in tasks["stop-spark-basalt"].depends_on
        assert sid in tasks["score-summary"].depends_on

    slots, ms = compute_schedule(cfg, optimize=True)
    assert ms > 0 and len(slots) == len(cfg.tasks)
    by_id = {s.task_id: s for s in slots}
    for sid in split_ids:
        assert by_id[sid].node_id in ("spark", "rtx5090")


def test_detect_eval_progress_emits_both_split_and_legacy_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import refinedml.dashboard as dash

    monkeypatch.setattr(dash, "resolve_path", lambda rel: tmp_path / rel)
    ev_dir = tmp_path / "runs" / "eval"
    rec_dir = tmp_path / "runs" / "records"
    ev_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "runs_euro6.jsonl").write_text(
        "\n".join(json.dumps({"tag": "t1", "id": f"e{i}", "seconds": 12.0}) for i in range(81)) + "\n",
        encoding="utf-8",
    )
    (ev_dir / "runs_rpgbatch.jsonl").write_text(
        "\n".join(json.dumps({"tag": "t1", "id": f"r{i}", "seconds": 20.0}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    (rec_dir / "humaneval-t1.json").write_text("{}", encoding="utf-8")
    (rec_dir / "mmlu2-t1.json").write_text("{}", encoding="utf-8")
    (rec_dir / "think-t1.json").write_text("{}", encoding="utf-8")
    prog = detect_eval_progress("demo", "t1")
    assert prog["eval-euro6"]["done"] == 81 and prog["eval-euro6"]["total"] == 162
    assert prog["eval-euro6"]["status"] == "running"
    assert prog["eval-rpgbatch"]["done"] == 12 and prog["eval-rpgbatch"]["status"] == "done"
    assert prog["eval-humaneval"]["status"] == "done"
    assert prog["eval-mmlu"]["status"] == "done"
    assert prog["eval-gsm8k"]["status"] == "done"
    assert "eval-extra-stress" in prog
    assert "eval-code-mmlu" in prog
