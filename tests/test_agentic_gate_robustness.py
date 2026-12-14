"""A refused request must fail its own agentic gate task instead of abandoning the whole gate."""

from __future__ import annotations

import pytest

ag = pytest.importorskip("refinedml.eval.scripts.p4_agentic_eval")


def _task() -> dict:
    return {
        "id": "t-ctx",
        "cat": "longctx",
        "effort": "high",
        "turns": [{"role": "user", "content": "Translate the batch and report."}],
        "ref": {},
    }


def test_refused_request_is_recorded_as_that_tasks_failure(monkeypatch, tmp_path) -> None:
    def _refuse(*args, **kwargs):
        raise RuntimeError("gave up on /v1/chat/completions: HTTP Error 400: Bad Request")

    monkeypatch.setattr(ag, "student", _refuse)
    monkeypatch.setattr(ag, "SANDBOX", str(tmp_path))
    rec = ag.run_task(_task(), "unit", 0)
    # Basalt refuses a prompt that no longer fits the window: the task ends as a cut, with the cause kept.
    assert rec["finish"] == "error:http_400"
    assert rec["calls"] == 1
    assert rec["request_error"].startswith("gave up on /v1/chat/completions")
    scored = ag.score_run(_task(), rec)
    assert scored["pass"] is False
    assert scored["cut"] is True
    assert scored["fails"][0] == "cut(error:http_400)"


def test_other_request_failures_get_a_readable_slug() -> None:
    slug = ag._short_request_error(RuntimeError("gave up on /v1/chat/completions: connection reset"))
    assert slug == "gave_up_on_v1_chat_completions_connect"
    assert ag._short_request_error(RuntimeError("HTTP Error 503: Service Unavailable")) == "http_503"
