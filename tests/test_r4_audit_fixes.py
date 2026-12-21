# ruff: noqa: RUF001
"""Regression tests for every P0 and P1 bug uncovered in the 6-subagent r4 forensic audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_SCRIPTS = REPO_ROOT / "refinedml" / "eval" / "scripts"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))


class _StrictCharTok:
    """Minimal deterministic tokenizer supporting preserve_thinking and offsets for encode_conv / train_dpo tests."""

    def apply_chat_template(
        self,
        msgs,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        reasoning_effort="high",
        preserve_thinking=False,
        **_,
    ):
        out = []
        for m in msgs:
            if m["role"] == "assistant":
                rc = m.get("reasoning_content") or ""
                if reasoning_effort == "off":
                    out.append("<|im_start|>assistant\n<think></think>\n\n" + (m.get("content") or "") + "<|im_end|>\n")
                else:
                    body = f"\n{rc}\n</think>\n\n" if (preserve_thinking and rc) else "\n\n</think>\n\n"
                    out.append("<|im_start|>assistant\n<think>" + body + (m.get("content") or "") + "<|im_end|>\n")
            else:
                out.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            if reasoning_effort == "off":
                out.append("<|im_start|>assistant\n<think></think>\n\n")
            else:
                out.append("<|im_start|>assistant\n<think>")
        return "".join(out)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids = [ord(c) for c in text]
        res = {"input_ids": ids}
        if return_offsets_mapping:
            res["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return res

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(int(i)) for i in ids)


def test_p0_combine_pass_losses_no_ce_dilution() -> None:
    torch = pytest.importorskip("torch")
    from refinedml.train import train_lora as tl

    ce = torch.tensor(200.0, requires_grad=True)
    kl = torch.tensor(10.0, requires_grad=True)
    ban = torch.tensor(4.0, requires_grad=True)
    loss = tl.combine_pass_losses(
        ce=ce,
        n_ce=100,
        kl_sum=kl,
        n_kl=100.0,
        kl_anchor=0.10,
        banned=ban,
        n_ban=20,
        ban_scale=0.50,
    )
    # Exact additive composite: (200/100) + 0.10*(10/100) + 0.50*(4/20) = 2.0 + 0.01 + 0.10 = 2.11
    assert float(loss.detach()) == pytest.approx(2.11, rel=1e-5)
    g_ce = torch.autograd.grad(loss, ce, retain_graph=True)[0]
    assert float(g_ce) == pytest.approx(1.0 / 100.0, rel=1e-5)


def test_p0_script_ban_loss_counts_only_positive_weight_positions() -> None:
    torch = pytest.importorskip("torch")
    from refinedml.train import train_lora as tl

    vocab = 16
    group_of = torch.zeros(vocab, dtype=torch.long)
    foreign = torch.zeros(len(tl.GROUPS), vocab, dtype=torch.bool)
    foreign[0, 8:] = True
    want = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    logits = torch.zeros(5, vocab)
    logits[:, 8:] = 5.0
    # First 3 tokens are <think> (pos_w == 0), last 2 are answer (pos_w == 1)
    pos_w = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0])
    total, n_ban, _ = tl.script_ban_loss(logits, want, group_of, foreign, eps=1e-3, pos_w=pos_w)
    assert n_ban == 2
    assert float(total) > 0.0


def test_p0_encode_conv_tito_newlines_marks_inline_backticks_and_learn_last_n() -> None:
    pytest.importorskip("torch")
    from refinedml.train import train_lora as tl

    tok = _StrictCharTok()
    row = {
        "id": "r4-test-1",
        "effort": "high",
        "history": "drop",
        "learn_last_n": 2,
        "tools": True,
        "turns": [
            {"role": "user", "content": "Run task"},
            {
                "role": "assistant",
                "think": "Prior thought to drop from loss but keep in context.",
                "answer": "",
                "tool_calls": [{"id": "c1", "name": "Bash", "arguments": {"command": "ls"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {
                "role": "assistant",
                "think": "Switching to Agent.",
                "answer": "Delegating now.",
                "tool_calls": [
                    {"id": "c2", "name": "Agent", "arguments": {"description": "batch", "prompt": "go"}},
                    {"id": "c3", "name": "Read", "arguments": {"path": "a.json"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "Agent subagent dispatched. Task queued cleanly."},
            {"role": "assistant", "think": "Agent dispatched asynchronously; yield cleanly.", "answer": "완료했습니다: `projects/星屑の記録/out.json`"},
        ],
    }
    marks: list = []
    exempt: list = []
    ids, _labels = tl.encode_conv(tok, row, 8192, marks=marks, exempt=exempt)
    rendered = tok.decode(ids)
    # 1. Prior thinking preserved in context even with history="drop"
    assert "Prior thought to drop from loss but keep in context." in rendered
    # 2. Newline between answer and <tool_call>, and between parallel </tool_call> and <tool_call>
    assert "Delegating now.\n<tool_call>" in rendered
    assert "</tool_call>\n<tool_call>" in rendered
    # 3. Exactly last 2 assistant turns supervised
    assert len(marks) == 2
    think0_ids = [ids[p] for p in marks[0][0]]
    assert tok.decode(think0_ids) == "Switching to Agent."
    think1_ids = [ids[p] for p in marks[1][0]]
    assert tok.decode(think1_ids) == "Agent dispatched asynchronously; yield cleanly."
    # 4. Inline backtick non-ASCII path exempted from script-ban
    exempt_txt = "".join(chr(ids[p]) for p in sorted(set(exempt)))
    assert "`projects/星屑の記録/out.json`" in exempt_txt


def test_p0_dpo_raw_gen_newline_and_shared_prefix_mask() -> None:
    pytest.importorskip("torch")
    from refinedml.train import train_dpo as td

    tok = _StrictCharTok()
    pturns = [
        {"role": "user", "content": "Translate"},
        {"role": "assistant", "think": "Earlier CoT kept.", "answer": "Step 1"},
        {"role": "user", "content": "Now finish"},
    ]
    raw_ids, raw_lab = td.encode_pair_side(
        tok, pturns, {"raw_gen": "Still thinking..."}, effort="high", tools=False, max_len=4096
    )
    rendered = tok.decode(raw_ids)
    assert "Earlier CoT kept." in rendered
    assert "<think>\nStill thinking..." in rendered
    assert any(x >= 0 for x in raw_lab)

    ch = td.encode_pair_side(
        tok, pturns, {"think": "Shared CoT.", "answer": "Good longer answer here."}, effort="high", tools=False, max_len=4096
    )
    rj = td.encode_pair_side(
        tok, pturns, {"think": "Shared CoT.", "answer": "Bad."}, effort="high", tools=False, max_len=4096
    )
    assert ch is not None and rj is not None
    c_dpo_lab, r_dpo_lab = td.mask_shared_learned_prefix(ch[0], ch[1], rj[0], rj[1])
    c_kept = tok.decode([tid for tid, lab in zip(ch[0], c_dpo_lab, strict=True) if lab >= 0])
    r_kept = tok.decode([tid for tid, lab in zip(rj[0], r_dpo_lab, strict=True) if lab >= 0])
    assert "Shared CoT." not in c_kept and "Shared CoT." not in r_kept
    assert "Good longer answer here." in c_kept
    assert "Bad." in r_kept


def test_p0_p4_lang_quote_arrow_single_splice_ja_simp_and_uk() -> None:
    import gen_tasks
    import p4_lang

    # Unanchored `>` used to wipe out everything after `->`
    assert p4_lang.foreign_where("결과 -> 简体中文错误和俄语тест", "ko")
    # 1-char word-internal foreign splice
    assert p4_lang.foreign_where("クロノ サー가", "ja")
    # Simplified-Chinese-only Hanzi inside Japanese
    assert p4_lang.foreign_where("記録の验证が完了しました。", "ja")
    # Ukrainian must not be classified as Russian
    uk_txt = "Українська мова має літери ґ, є, ї, і. Після дощу мокра бруківка відбивала тепле світло ліхтарів на центральній площі міста."
    assert gen_tasks.lang_of(uk_txt) == "uk"
    assert gen_tasks.in_language(uk_txt, "uk") is True


def test_p0_agentic_formal_cjk_loop_saga_trap_and_posix_bash(tmp_path: Path) -> None:
    import p4_agentic_eval as pae

    # Vowel-stem -ㅂ니다 endings (ag-long-01 `깨집니다.`)
    assert pae.count_formal_endings("바이트가 깨집니다.") == 1
    assert pae.count_formal_endings("오류가 생깁니다. 수정이 완료되었습니다.") == 2
    assert pae.CASUAL_RX.search("확인해 보세요.") is not None

    # Bare `서가` must NOT false-trigger on 보고서가 / 문서가 / 순서가, MUST trigger on standalone 서가
    assert pae.has_bad_content_trap("서가", "진행 상태 보고서가 작성되었습니다.") is False
    assert pae.has_bad_content_trap("서가", "문서가 정상 저장되었습니다.") is False
    assert pae.has_bad_content_trap("서가", "크로노 서가 ver1.2") is True

    # CJK spaceless 20x infinite answer loop MUST be caught
    ok_rep, _ = pae.detect_answer_rep("全30バッチの検証がエラー0件で正常に完了しました。" * 20)
    assert ok_rep is True

    # POSIX bash works cleanly on Windows AND Linux
    (tmp_path / "hello.txt").write_text("hi\n", encoding="utf-8")
    out = pae.run_sandbox_bash("ls -1", str(tmp_path))
    assert "Exit code 0." in out and "hello.txt" in out
    out_py = pae.run_sandbox_bash("python3 -c \"print('PY3_OK')\"", str(tmp_path))
    assert "Exit code 0." in out_py and "PY3_OK" in out_py
    # Quoted CSS '../fonts' must not be blocked while parent traversal IS blocked
    assert "blocked" not in pae.run_sandbox_bash("echo '../fonts/a.ttf'", str(tmp_path)).lower()
    assert "blocked" in pae.run_sandbox_bash("cat ../../etc/passwd", str(tmp_path)).lower()


def test_p0_dpo_rule_gate_empty_write_eos_zero_and_audit_pairs() -> None:
    from refinedml.data.build_r1_dpo import rule_gate_check
    from refinedml.data.build_r2_dpo import audit_pairs

    write_p = {
        "id": "p-write-1",
        "group": "r2b-verbatimpath",
        "effort": "high",
        "tgt": "en",
        "expect_tool": "Write",
        "must_paths": ["ws/check.py"],
        "require_valid_python": True,
        "prompt_turns": [{"role": "user", "content": "Write ws/check.py"}],
    }
    ok_empty, why_empty = rule_gate_check(
        write_p,
        {
            "think": "Writing empty file.",
            "answer": "",
            "tool_calls": [{"id": "c1", "name": "Write", "arguments": {"path": "ws/check.py", "content": ""}}],
            "finish": "tool_calls",
        },
    )
    assert not ok_empty and "empty_write_content" in why_empty

    eos_p = {
        "id": "p-eos-1",
        "group": "r2b-eos",
        "effort": "high",
        "tgt": "de",
        "expect_no_tool": True,
        "must_terms": ["20", "0"],
        "max_answer_lines": 5,
        "prompt_turns": [{"role": "user", "content": "Report 20 batches and 0 errors"}],
    }
    ok_bad_eos, why_bad_eos = rule_gate_check(
        eos_p,
        {"think": "Summarizing.", "answer": "Alle 20 Stapel wurden geprüft, aber es gab 5 schwere Fehler.", "tool_calls": [], "finish": "stop"},
    )
    assert not ok_bad_eos and "missing_term:0" in why_bad_eos

    # audit_pairs MUST ignore stale meta['rule_reasons_rejected'] and re-run rule_gate_check
    fake_pair = {
        "id": "p-eos-1-rulesplit",
        "group": "r2b-eos",
        "effort": "high",
        "chosen": {"think": "Summarizing 20 batches with zero errors cleanly.", "answer": "Alle 20 Stapel bestanden mit 0 Fehlern."},
        "rejected": {"think": "Summarizing 20 batches with zero errors cleanly.", "answer": "Alle 20 Stapel bestanden mit 0 Fehlern (OK)."},
        "meta": {"rule_reasons_rejected": ["stale_fake_reason"]},
    }
    probs = audit_pairs([fake_pair], [eos_p])
    assert any("rejected also passes" in p for p in probs)


def test_p0_translit_protagonist_and_assemble_strict(tmp_path: Path) -> None:
    import p4_translit_eval as pt
    from pydantic import ValidationError

    from refinedml.data.assemble import _row_matches_prefix, verify_data
    from refinedml.models.dataset import parse_training_row

    # Protagonist `프로타고니스트` must PASS and NOT trigger `프로타고니스` trap
    task = {
        "id": "tle-ko-novel-03",
        "tgt": "ko",
        "prompt": "Translate Protagonist",
        "checks": [{"src": "Protagonist", "good": ["프로타고니스트", "주인공"], "bad": ["프로타고니스"]}],
    }
    sc = pt.score_run(task, {"answer": "프로타고니스트가 등장한다.", "think": "", "finish": "stop", "rtok": 10})
    assert sc["ok"] == 1 and sc["trap"] == 0

    # `_row_matches_prefix` must respect hyphen boundary
    assert _row_matches_prefix("trans-ko", ("trans",)) is True
    assert _row_matches_prefix("transliteration", ("trans",)) is False

    # Tightened Pydantic validators reject empty assistant answer and invalid history
    with pytest.raises(ValidationError):
        parse_training_row(
            {
                "id": "bad1",
                "group": "g",
                "effort": "high",
                "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "answer": ""}],
            }
        )
    with pytest.raises(ValidationError):
        parse_training_row(
            {
                "id": "bad2",
                "group": "g",
                "effort": "high",
                "history": "INVALID",
                "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "answer": "ok"}],
            }
        )

    # verify_data(strict=True) catches Train <-> Val passage leak
    (tmp_path / "core_translation").mkdir()
    (tmp_path / "core_translation" / "README.md").write_text("ok", encoding="utf-8")
    (tmp_path / "validation").mkdir()
    (tmp_path / "eval_suites").mkdir()
    passage = "A unique clean-room paragraph longer than sixty characters for strict leak detection testing."
    row = {
        "id": "tr-1",
        "group": "g",
        "effort": "off",
        "turns": [{"role": "user", "content": f"Translate:\n\n{passage}"}, {"role": "assistant", "think": "", "answer": "번역"}],
    }
    val_row = {
        "id": "val-1",
        "group": "g",
        "effort": "off",
        "turns": [{"role": "user", "content": f"Please translate:\n\n{passage}"}, {"role": "assistant", "think": "", "answer": "번역"}],
    }
    (tmp_path / "core_translation" / "05_r4_test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (tmp_path / "validation" / "val-r4.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
    ok, rep = verify_data(tmp_path, strict=True, include_shards=["05_r4_"])
    assert ok is False and "passage_body=1" in rep

    # verify_data MUST fail when 0 training rows match include_shards
    ok_empty, rep_empty = verify_data(tmp_path, strict=True, include_shards=["99_missing_"])
    assert ok_empty is False and "total_train == 0" in rep_empty

    # P1-B: multiline seed_files body leak MUST be caught by verify_data(strict=True)
    seed_body = "Line one of unique multiline eval fixture text for leak detection.\nLine two of fixture text."
    ev_row = {"id": "ev-seed-1", "prompt": "Check file", "ref": {"seed_files": {"a.txt": seed_body}}}
    tr_seed_row = {
        "id": "tr-seed-1",
        "group": "g",
        "effort": "off",
        "turns": [{"role": "user", "content": f"Inspect:\n\n{seed_body}"}, {"role": "assistant", "think": "", "answer": "ok"}],
    }
    (tmp_path / "eval_suites" / "tasks_seed.jsonl").write_text(json.dumps(ev_row) + "\n", encoding="utf-8")
    (tmp_path / "core_translation" / "05_r4_test.jsonl").write_text(json.dumps(tr_seed_row) + "\n", encoding="utf-8")
    (tmp_path / "validation" / "val-r4.jsonl").write_text("", encoding="utf-8")
    ok_sf, rep_sf = verify_data(tmp_path, strict=True, include_shards=["05_r4_"])
    assert ok_sf is False and "Train<->Eval" in rep_sf and "passage_body=1" in rep_sf


def test_auditor_b_p0_p1_regressions() -> None:
    import p4_agentic_eval as pae
    import p4_eval as pe
    import p4_lang
    import p4_translit_eval as pt
    from pydantic import ValidationError

    from refinedml.data.build_r1_dpo import rule_gate_check
    from refinedml.data.build_r2_dpo import audit_pairs
    from refinedml.models.dataset import parse_training_row
    from refinedml.train import train_lora as tl

    # P0-3: Read -> Edit -> Read is valid verification (NOT a tool loop), while Read -> Read IS a loop
    base_task = {"id": "t1", "cat": "r2hard", "turns": [{"role": "user", "content": "fix"}], "ref": {"tgt": "en"}}
    ok_rec = {
        "finish": "stop",
        "calls": 3,
        "files_after": {},
        "new_turns": [
            {"role": "assistant", "think": "read", "answer": "", "tool_calls": [{"id": "1", "name": "Read", "arguments": {"path": "a.py"}}]},
            {"role": "assistant", "think": "edit", "answer": "", "tool_calls": [{"id": "2", "name": "Edit", "arguments": {"path": "a.py", "old_string": "x", "new_string": "y"}}]},
            {"role": "assistant", "think": "verify", "answer": "", "tool_calls": [{"id": "3", "name": "Read", "arguments": {"path": "a.py"}}]},
            {"role": "assistant", "think": "done", "answer": "Verified cleanly.", "tool_calls": []},
        ],
    }
    assert pae.score_run(base_task, ok_rec)["tool_loop"] is False
    loop_rec = {
        "finish": "stop",
        "calls": 3,
        "files_after": {},
        "new_turns": [
            {"role": "assistant", "think": "r1", "answer": "", "tool_calls": [{"id": "1", "name": "Read", "arguments": {"path": "a.py"}}]},
            {"role": "assistant", "think": "g", "answer": "", "tool_calls": [{"id": "2", "name": "Glob", "arguments": {"pattern": "*.py"}}]},
            {"role": "assistant", "think": "r2", "answer": "", "tool_calls": [{"id": "3", "name": "Read", "arguments": {"path": "a.py"}}]},
            {"role": "assistant", "think": "done", "answer": "Done.", "tool_calls": []},
        ],
    }
    assert pae.score_run(base_task, loop_rec)["tool_loop"] is True

    # P1-1: Korean postposition-attached traps MUST fire (`서가의`, `서가가`, `시길의`), while `보고서가`/`가산점` MUST NOT
    assert pae.has_bad_content_trap("서가", "크로노 서가의 비밀") is True
    assert pae.has_bad_content_trap("서가", "서가가 등장한다") is True
    assert pae.has_bad_content_trap("서가", "보고서가 작성되었습니다") is False
    assert pae.has_bad_content_trap("가산", "가산점을 부여합니다") is False
    assert pt._bad_hits_outside_good(["시길"], ["시질"], "고대 시길의 문양") is True

    # P1-2 & P1-A: max_run catches spaceless CJK doom loop after English preamble, WITHOUT false-firing on spaced English mentioning a long token
    assert pe.max_run("Let me check the Japanese summary carefully now: " + "全30バッチの検証がエラー0件で正常に完了しました。" * 20) >= 15
    spaced_with_long_tok = (
        "Checking Japanese translation details. " * 2
        + "A" * 85
        + " Japanese translation note one. Japanese translation note two. Japanese translation note three. "
        + "Japanese translation note four. Japanese translation note five. Japanese translation note six."
    )
    assert pe.max_run(spaced_with_long_tok) < 5

    # P1-3: Sandbox escape blocks `cd .. && ls`, `head ../`, and `python3` parent traversal
    assert pae._is_unsafe_sandbox_cmd("cd .. && ls") is True
    assert pae._is_unsafe_sandbox_cmd("head -n 5 ../secret.txt") is True
    assert pae._is_unsafe_sandbox_cmd("python3 -c \"open('../../etc/passwd').read()\"") is True

    # P1-4: EffortLevel rejects `medium` (unsupported by Qwen4 tokenizer) & rejects orphan tool / all-masked turns
    with pytest.raises(ValidationError):
        parse_training_row({"id": "m1", "group": "g", "effort": "medium", "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "answer": "ok"}]})
    with pytest.raises(ValidationError):
        parse_training_row({"id": "m2", "group": "g", "effort": "high", "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "answer": "ok", "mask": True}]})

    # P1-6: Unclosed ``` in <think> must NOT span across </think> to exempt Korean prose in <answer>
    tok = _StrictCharTok()
    gen = "\nDo not use ``` fences.\n</think>\n\n여기 번역 결과입니다:\n```python\nprint('hi')\n```"
    ids = tok(gen)["input_ids"]
    a0 = gen.index("여기")
    think_end = gen.index("\n</think>")
    ex_pos = tl.exempt_token_positions(tok, gen, ids, segment_spans=((1, think_end), (a0, len(gen))))
    ex_txt = "".join(chr(ids[p]) for p in ex_pos)
    assert "여기 번역" not in ex_txt and "```python\nprint('hi')\n```" in ex_txt

    # P1-7: `"nullable"` must NOT satisfy must_terms=["0"]; `-dualjudge2` ordinal suffix must be accepted
    eos_p = {"id": "p0", "group": "r2b-eos", "effort": "high", "tgt": "en", "expect_no_tool": True, "must_terms": ["0"], "prompt_turns": [{"role": "user", "content": "report"}]}
    ok_n, why_n = rule_gate_check(eos_p, {"think": "Checking results cleanly.", "answer": "The field is nullable, 5 errors found.", "tool_calls": [], "finish": "stop"})
    assert not ok_n and "missing_term:0" in why_n
    dj_pair = {
        "id": "p0-dualjudge2",
        "group": "r2b-eos",
        "effort": "high",
        "chosen": {"think": "Checking all batch outputs and confirming 0 errors cleanly.", "answer": "0 errors found."},
        "rejected": {"think": "Checking all batch outputs and confirming 0 errors cleanly.", "answer": "0 errors found (rough)."},
    }
    assert audit_pairs([dj_pair], [eos_p]) == []

    # P1-9: Space-separated single foreign char caught (`한국어 的 테스트`)
    assert p4_lang.foreign_where("한국어 的 테스트", "ko") == ["的"]

    # P1-10: Wrong \boxed{C} must NOT false-pass via earlier `Option B` in tail
    logic_t = {"id": "l1", "kind": "logic", "tgt": "en", "ref": {"answer": "B"}}
    logic_r = {"finish": "stop", "turns": [{"role": "user", "content": "pick"}, {"role": "assistant", "think": "", "answer": "Option B is wrong.\n\\boxed{C}"}]}
    assert pe.score(logic_t, logic_r)["right"] is False

    # P1-11: `대중가요` must not trigger CASUAL_RX, and `아니다.` must not trigger FORMAL_RX
    assert pae.CASUAL_RX.search("대중가요 목록을 정리했습니다.") is None
    assert pae.FORMAL_RX.search("그것은 사실이 아니다.") is None
    assert pae.count_formal_endings("완료했습니다, 감사합니다.") == 2
