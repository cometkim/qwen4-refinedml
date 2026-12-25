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


def test_turn1_echo_ignores_think_quotes_but_catches_visible_answer_echo() -> None:
    marker = "System.json 번역을 서브에이전트에 맡기고"
    assert ag.detect_turn1_echo(f'User asked: "{marker}"', "작업을 완료했습니다.", marker) is False
    assert ag.detect_turn1_echo("", f"{marker}, 계속 진행합니다.", marker) is True


def test_must_answer_contains_accepts_synonym_lists() -> None:
    task = {
        "id": "ag-30k-eos-01",
        "cat": "r2hard",
        "effort": "high",
        "turns": [{"role": "user", "content": "Report 16 batches and zero-error status."}],
        "ref": {"expect_no_tool": True, "must_answer_contains": ["16", ["0", "zero"]], "tgt": "en"},
    }
    ok_rec = {
        "id": "ag-30k-eos-01",
        "tag": "unit",
        "cat": "r2hard",
        "new_turns": [{"role": "assistant", "think": "Done.", "answer": "Batches passed: 16/16. Status: zero errors.", "tool_calls": []}],
        "files_after": {},
        "calls": 1,
        "finish": "stop",
        "raw_defects": [],
    }
    bad_rec = {
        **ok_rec,
        "new_turns": [{"role": "assistant", "think": "Done.", "answer": "Batches passed: 16/16. Status: all passed.", "tool_calls": []}],
    }
    assert ag.score_run(task, ok_rec)["pass"] is True
    bad_scored = ag.score_run(task, bad_rec)
    assert bad_scored["pass"] is False
    assert "missing_ans:0/zero" in bad_scored["fails"]


def test_agentic_gate_tasks_pass_oracle_and_block_shortcuts() -> None:
    from pathlib import Path

    from refinedml.data.verifier_hardening import audit_agentic_verifiers

    for fname in ("tasks_agentic_eval.jsonl", "tasks_agentic_70k.jsonl"):
        p = Path("data/eval_suites") / fname
        tasks = ag.jsonl(str(p))
        rep = audit_agentic_verifiers(tasks)
        assert rep["hardened"] is True, f"{fname} verifier audit failed: {rep}"
        if fname == "tasks_agentic_eval.jsonl":
            by_id = {t["id"]: t for t in tasks}
            assert len(tasks) == 33
            assert "표준 한국어" in by_id["ag-gloss-03"]["turns"][-1]["content"]
            assert "검증되어 있습니다" in by_id["ag-subagent-01"]["turns"][-1]["content"]
            assert "Items.json" not in by_id["ag-30k-bash-01"]["turns"][1]["content"]
        else:
            by_id = {t["id"]: t for t in tasks}
            assert len(tasks) == 6
            # 70K duplicate-Bash traps must remain strictly enforced
            assert by_id["ag70k-bash-en"]["ref"]["forbid_repeat_cmd"] == "extract_batch.py"
            assert by_id["ag70k-bash-ko"]["ref"]["forbid_repeat_cmd"] == "extract_batch.py"


def test_structural_cot_echo_bloat_and_path_bleed_detectors() -> None:
    # 1. Surface-agnostic cross-turn <think> opening copy (>=3x of ANY normalized template)
    prior = [
        {"role": "assistant", "think": "Let me verify the relative output directory for batch1.txt before running."},
        {"role": "assistant", "think": "Let me verify the relative output directory for batch2.txt before running."},
    ]
    bad_new = [{"role": "assistant", "think": "Let me verify the relative output directory for batch3.txt before running."}]
    ok_new = [{"role": "assistant", "think": "Proceeding directly to read summary.txt."}]
    assert ag.detect_think_tic_echo(bad_new, prior)[0] is True
    assert ag.detect_think_tic_echo(ok_new, prior)[0] is False

    # 2. Keyword-agnostic single-turn CoT bloat upper bound
    assert ag.detect_cot_overthink([{"role": "assistant", "think": "x" * 16500, "tool_calls": []}])[0] is True
    assert ag.detect_cot_overthink([{"role": "assistant", "think": "Concise plan.", "tool_calls": []}])[0] is False

    # 3. CoT-side Katakana<->Hangul path bleed scoped to must_paths stems
    ref = {"must_paths": ["projects/CHRONO SAGA -クロノ サーガ-_v1.2/STATUS.md"], "bad_think_paths": ["크로노 서가"]}
    assert any("think_script_bleed" in h for h in ag.detect_cot_path_bleed("Open projects/CHRONO SAGA -クロノ サー가-_v1.2.", ref))
    assert ag.detect_cot_path_bleed("Using projects/CHRONO SAGA -クロノ サーガ-_v1.2 cleanly.", ref) == []

    # 4. Cross-turn visible sentence echo on consecutive tool turns (normal intent->done transition allowed)
    t_a = {"role": "assistant", "answer": "RPG Maker MZ 기반 게임이네요. 구조를 확인하겠습니다.", "tool_calls": [{"name": "Bash"}]}
    t_b = {"role": "assistant", "answer": "RPG Maker MZ 게임입니다. 구조를 더 확인하겠습니다.", "tool_calls": [{"name": "Bash"}]}
    t_done = {"role": "assistant", "answer": "RPG Maker MZ 기반 게임입니다. 구조 확인을 완료했습니다.", "tool_calls": []}
    assert ag.detect_cross_turn_ans_echo([], [t_a, t_b])[0] is True
    assert ag.detect_cross_turn_ans_echo([], [t_a, t_done])[0] is False
