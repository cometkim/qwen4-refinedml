"""Unit tests for oracle-verified contrast selection and family balancing in the DPO pair builder."""

from __future__ import annotations

import json

import pytest

from refinedml.data.build_r1_dpo import (
    _contrast_pair,
    append_pair_files,
    balance_pairs_per_group,
    load_negative_pool,
    merge_rollout_pools,
    select_contrast_pairs,
)

THINK = "Checking the repository layout and the exact verbatim path before delegating the batch. " * 2
TOOLS = [{"type": "function", "function": {"name": "Agent"}}]


def _rollout(tag: str, ok: bool, *, think: str = THINK, finish: str = "stop") -> dict:
    return {
        "think": think,
        "answer": "",
        "tool_calls": [{"name": "Agent", "arguments": {"description": f"delegate-{tag}"}}],
        "finish": finish,
        "rule_ok": ok,
        "rule_reasons": [] if ok else ["cot_loop"],
    }


def _prompt(expect_tool: str = "Agent", group: str = "g1") -> dict:
    return {
        "id": "p-01",
        "group": group,
        "effort": "high",
        "tools": TOOLS,
        "expect_tool": expect_tool,
        "prompt_turns": [{"role": "user", "content": "Translate the batch."}],
    }


def test_own_pass_fail_split_precedes_borrowed_contrasts() -> None:
    g1, g2, b1, pb1 = _rollout("g1", True), _rollout("g2", True), _rollout("b1", False), _rollout("pb1", False)
    cands = select_contrast_pairs(_prompt(), [g1, b1, g2], [pb1], max_pairs=4)
    names = [(g["tool_calls"][0]["arguments"]["description"], b["tool_calls"][0]["arguments"]["description"]) for g, b, _ in cands]
    assert names == [("delegate-g1", "delegate-b1"), ("delegate-g2", "delegate-b1"), ("delegate-g1", "delegate-pb1"), ("delegate-g2", "delegate-pb1")]
    assert [kind for _, _, kind in cands] == ["onpolicy", "onpolicy", "stockneg", "stockneg"]


def test_all_pass_student_borrows_a_pool_failure_and_all_fail_takes_a_pool_pass() -> None:
    g1, b1, pg, pb = _rollout("g1", True), _rollout("b1", False), _rollout("pg", True), _rollout("pb", False)
    kinds = select_contrast_pairs(_prompt(), [g1], [pg, pb])
    assert [(id(g), id(b), k) for g, b, k in kinds] == [(id(g1), id(pb), "stockneg")]
    kinds = select_contrast_pairs(_prompt(), [b1], [pg, pb])
    assert [(id(g), id(b), k) for g, b, k in kinds] == [(id(pg), id(b1), "stockpos")]
    assert select_contrast_pairs(_prompt(), [b1], [pg, pb], pool_label="stockb2")[0][2] == "stockb2pos"


def test_pool_is_never_paired_with_itself() -> None:
    pg, pb = _rollout("pg", True), _rollout("pb", False)
    assert select_contrast_pairs(_prompt(), [], [pg, pb], max_pairs=8) == []


def test_same_mode_guard_blocks_a_lobotomized_chosen_side() -> None:
    short = _rollout("short", True, think="ok")
    b1 = _rollout("b1", False)
    # A near-empty chosen <think> at high effort would teach `</think>` to close early (the r1b0 collapse).
    assert select_contrast_pairs(_prompt(), [short, b1], max_pairs=8) == []
    assert select_contrast_pairs(_prompt(), [b1], [short], max_pairs=8) == []
    # A short *rejected* think is fine: only the chosen side must carry real reasoning.
    g1 = _rollout("g1", True)
    short_bad = _rollout("short", False, think="ok")
    assert [k for _, _, k in select_contrast_pairs(_prompt(), [g1], [short_bad])] == ["stockneg"]


def test_max_pairs_caps_the_contrasts_per_prompt() -> None:
    g1, g2, b1, b2 = _rollout("g1", True), _rollout("g2", True), _rollout("b1", False), _rollout("b2", False)
    assert len(select_contrast_pairs(_prompt(), [g1, g2, b1, b2])) == 1
    assert len(select_contrast_pairs(_prompt(), [g1, g2, b1, b2], max_pairs=2)) == 2


def test_contrast_pair_records_for_tool_and_text_prompts() -> None:
    g1 = _rollout("g1", True)
    g1["answer"] = "Delegating now."
    b1 = _rollout("b1", False)
    tool_pair = _contrast_pair(_prompt(), g1, b1, "stockneg")
    assert tool_pair["id"] == "p-01-stockneg"
    assert tool_pair["tools"] is TOOLS
    assert tool_pair["chosen"] == {"think": THINK, "answer": "Delegating now.", "tool_calls": g1["tool_calls"]}
    assert tool_pair["rejected"] == {"think": THINK, "answer": "", "tool_calls": b1["tool_calls"]}
    assert tool_pair["meta"]["source"] == "stockneg"
    assert tool_pair["meta"]["rule_reasons_rejected"] == ["cot_loop"]

    cut = _rollout("cut", False, finish="length")
    cut["tool_calls"] = []
    cut_pair = _contrast_pair(_prompt(), g1, cut, "onpolicy", 1)
    # A length-cut loop keeps its raw reasoning only, and later contrasts get a unique ordinal id.
    assert cut_pair["rejected"] == {"raw_gen": THINK}
    assert cut_pair["id"] == "p-01-onpolicy2"

    text_prompt = _prompt(expect_tool="")
    text_pair = _contrast_pair(text_prompt, g1, b1, "onpolicy", id_kind="rulesplit")
    assert text_pair["id"] == "p-01-rulesplit"
    assert text_pair["tools"] is False
    assert "tool_calls" not in text_pair["chosen"] and "tool_calls" not in text_pair["rejected"]
    assert _contrast_pair(text_prompt, g1, cut, "onpolicy")["rejected"] == {"raw_gen": THINK}


def _pair(group: str, source: str, n: int) -> dict:
    return {"id": f"{group}-{source}-{n}", "group": group, "meta": {"source": source}}


def test_balance_keeps_own_onpolicy_contrasts_before_borrowed_ones() -> None:
    accepted = [
        _pair("dup", "stockneg", 1),
        _pair("dup", "stockneg", 2),
        _pair("dup", "onpolicy", 3),
        _pair("eos", "onpolicy", 4),
        _pair("dup", "onpolicy", 5),
        _pair("dup", "stockneg", 6),
    ]
    kept, dropped = balance_pairs_per_group(accepted, 2)
    assert [p["id"] for p in kept] == ["dup-onpolicy-3", "eos-onpolicy-4", "dup-onpolicy-5"]
    assert dropped == {"dup": 3, "eos": 0}
    # A cap of 3 keeps one borrowed contrast per the original order, and 0 disables the cap entirely.
    kept, dropped = balance_pairs_per_group(accepted, 3)
    assert [p["id"] for p in kept] == ["dup-stockneg-1", "dup-onpolicy-3", "eos-onpolicy-4", "dup-onpolicy-5"]
    assert dropped == {"dup": 2, "eos": 0}
    assert balance_pairs_per_group(accepted, 0) == (accepted, {})


def test_merge_rollout_pools_unions_and_dedupes_identical_rollouts() -> None:
    g1, b1, b2 = _rollout("g1", True), _rollout("b1", False), _rollout("b2", False)
    same_as_b1 = dict(b1)  # equal text and tool calls: the same contrast sampled twice
    merged = merge_rollout_pools([{"p-01": [g1, b1]}, {"p-01": [same_as_b1, b2], "p-02": []}])
    assert [id(r) for r in merged["p-01"]] == [id(g1), id(b1), id(b2)]
    assert merged["p-02"] == []
    assert merge_rollout_pools([]) == {}


def _text_prompt(turns: list[dict]) -> dict:
    return {
        "id": "p-01",
        "group": "r2b-eos",
        "effort": "high",
        "tools": False,
        "tgt": "ko",
        "max_answer_lines": 5,
        "expect_tool": "",
        "prompt_turns": turns,
    }


def _pool(tmp_path, prompts: list[dict], rollouts: list[dict]):
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(exist_ok=True)
    (pool_dir / "prompts.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8"
    )
    path = pool_dir / "rollouts.jsonl"
    path.write_text(json.dumps({"id": "p-01", "rollouts": rollouts}, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_load_negative_pool_reverifies_rollouts_with_the_same_oracle(tmp_path) -> None:
    turns = [{"role": "user", "content": "최종 보고를 한 번만 출력하세요."}]
    clean = {"think": THINK, "answer": "모든 파일의 검증과 패치 적용을 마쳤습니다.", "tool_calls": [], "finish": "stop"}
    # Six report lines break `max_answer_lines: 5` (the long-context summary that never stops).
    rambling = {"think": THINK, "answer": "\n".join(f"검증 결과 {i}단계를 보고합니다." for i in range(6)), "finish": "stop"}
    # Stored flags are deliberately wrong: the pool is re-judged, never trusted.
    clean["rule_ok"], rambling["rule_ok"] = False, True
    pool = load_negative_pool(_pool(tmp_path, [_text_prompt(turns)], [clean, rambling]), {"p-01": _text_prompt(turns)})
    assert [r["rule_ok"] for r in pool["p-01"]] == [True, False]
    assert pool["p-01"][1]["rule_reasons"] == ["answer_lines:6>5"]


def test_pair_audit_resolves_borrowed_and_ordinal_pair_ids() -> None:
    from refinedml.data.build_r2_dpo import audit_pairs

    turns = [{"role": "user", "content": "최종 보고를 한 번만 출력하세요."}]
    prompt = _text_prompt(turns)
    clean = {"think": THINK, "answer": "모든 파일의 검증과 패치 적용을 마쳤습니다.", "tool_calls": []}
    rambling = {"think": THINK, "answer": "\n".join(f"검증 결과 {i}단계를 보고합니다." for i in range(6)), "tool_calls": []}

    def pair(pair_id: str, chosen: dict, rejected: dict) -> dict:
        return {
            "id": pair_id,
            "group": prompt["group"],
            "effort": "high",
            "tools": False,
            "prompt_turns": turns,
            "chosen": chosen,
            "rejected": rejected,
            "meta": {"source": "stockneg", "rule_reasons_rejected": ["answer_lines:6>5"]},
        }

    # Borrowed and numbered contrasts must still map back to their prompt for oracle re-verification.
    assert audit_pairs([pair("p-01-stockneg", clean, rambling), pair("p-01-onpolicy2", clean, rambling)], [prompt]) == []
    problems = audit_pairs([pair("p-01-stockpos", rambling, rambling)], [prompt])
    assert any("chosen fails the rule gate" in p for p in problems)


def test_load_negative_pool_refuses_a_different_conversation(tmp_path) -> None:
    turns = [{"role": "user", "content": "최종 보고를 한 번만 출력하세요."}]
    rollout = {"think": THINK, "answer": "검증을 마쳤습니다.", "tool_calls": [], "finish": "stop", "rule_ok": True}
    other = _text_prompt([{**turns[0], "content": "다른 대화입니다."}])
    with pytest.raises(SystemExit, match="prompt mismatch"):
        load_negative_pool(_pool(tmp_path, [other], [rollout]), {"p-01": _text_prompt(turns)})
    with pytest.raises(SystemExit, match="prompt mismatch"):
        load_negative_pool(_pool(tmp_path, [_text_prompt(turns)], [rollout]), {"p-99": _text_prompt(turns)})


def test_append_pair_files_skips_known_ids_and_refuses_incomplete_rows(tmp_path) -> None:
    def row(pair_id: str, group: str) -> dict:
        return {
            "id": pair_id,
            "group": group,
            "effort": "high",
            "prompt_turns": [],
            "chosen": {},
            "rejected": {},
            "meta": {"source": "onpolicy"},
        }

    own = row("a-01-onpolicy", "anchor")
    other = tmp_path / "other_dpo_pairs.jsonl"
    other.write_text(
        "\n".join(
            [json.dumps(row("a-01-onpolicy", "copied")), "", json.dumps(row("r2b-x-01-onpolicy", "r2b-dupescape"))]
        )
        + "\n",
        encoding="utf-8",
    )
    out = append_pair_files([own], [other])
    assert [(p["id"], p["group"]) for p in out] == [
        ("a-01-onpolicy", "anchor"),
        ("r2b-x-01-onpolicy", "r2b-dupescape"),
    ]

    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps({"id": "z-03", "chosen": {}, "rejected": {}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks"):
        append_pair_files([], [broken])


def test_pair_audit_also_knows_the_r1_pool_and_lets_an_off_pair_think_nothing() -> None:
    from refinedml.data.build_r2_dpo import audit_pairs, audit_prompt_index

    index = audit_prompt_index()
    assert any(pid.startswith("dpo-") for pid in index), "the r1 pool's prompts belong to a merged Stage-2 file"
    off = {
        "id": "x-01-onpolicy",
        "group": "g",
        "effort": "off",
        "prompt_turns": [],
        "chosen": {"think": "", "answer": "a"},
        "rejected": {"think": "", "answer": "b"},
        "meta": {},
    }
    assert audit_pairs([off], list(index.values())) == []
    thinking = {**off, "id": "x-02-onpolicy", "effort": "high"}
    assert "x-02-onpolicy: chosen think is empty" in audit_pairs([thinking], list(index.values()))


def test_long_rejected_think_is_split_off_for_thinking_pairs_only() -> None:
    from refinedml.data.build_r1_dpo import drop_long_rejected_think

    def pair(pid: str, effort: str, chosen: str, rejected: str, **extra) -> dict:
        return {
            "id": pid,
            "effort": effort,
            "chosen": {"think": chosen, "answer": "a"},
            "rejected": {"think": rejected, "answer": "b", **extra},
        }

    rows = [
        pair("balanced", "high", "x" * 200, "y" * 300),
        pair("verbose", "high", "x" * 100, "y" * 500),
        pair("cut", "high", "x" * 100, "", raw_gen="z" * 400),
        pair("off", "off", "", "y" * 500),
    ]
    kept, dropped = drop_long_rejected_think(rows, 2.0)
    assert [p["id"] for p in kept] == ["balanced", "off"]
    assert [p["id"] for p in dropped] == ["verbose", "cut"]


def test_excluded_groups_leave_the_emitted_file() -> None:
    from refinedml.data.build_r1_dpo import exclude_groups

    rows = [{"id": "a-1", "group": "tool-anchor"}, {"id": "b-1", "group": "translation"}, {"id": "c-1", "group": "tool-anchor"}]
    kept, banned = exclude_groups(rows, "tool-anchor, ,nosuch")
    assert [p["id"] for p in kept] == ["b-1"]
    assert banned == ["nosuch", "tool-anchor"]
    assert exclude_groups(rows, "")[0] == rows


def test_bidirectional_think_length_balance_at_selection_and_post_filter() -> None:
    from refinedml.data.build_r1_dpo import drop_unbalanced_think_pairs, select_contrast_pairs

    prompt = {"id": "r3b-01", "group": "r2b-microbatch", "effort": "high", "expect_tool": "Agent", "prompt_turns": []}
    good_short = {"think": "a" * 80, "answer": "", "tool_calls": [{"name": "Agent", "arguments": {}}], "rule_ok": True}
    good_match = {"think": "b" * 220, "answer": "", "tool_calls": [{"name": "Agent", "arguments": {}}], "rule_ok": True}
    good_bloat = {"think": "c" * 1200, "answer": "", "tool_calls": [{"name": "Agent", "arguments": {}}], "rule_ok": True}
    bad_mid = {"think": "d" * 240, "answer": "", "tool_calls": [{"name": "Bash", "arguments": {}}], "rule_ok": False}

    # With max_think_ratio=2.0, select_contrast_pairs skips both 80vs240 (3x) and 1200vs240 (5x) and picks 220vs240!
    picked = select_contrast_pairs(prompt, [good_short, good_bloat, good_match, bad_mid], max_pairs=2, max_think_ratio=2.0)
    assert len(picked) == 1
    assert picked[0][0]["think"] == "b" * 220

    # Post-append filter rejects BOTH over-short chosen and over-long chosen, while keeping off-mode unconstrained
    pairs = [
        {"id": "ok", "effort": "high", "chosen": {"think": "x" * 200}, "rejected": {"think": "y" * 300}},
        {"id": "short-chosen", "effort": "high", "chosen": {"think": "x" * 80}, "rejected": {"think": "y" * 300}},
        {"id": "long-chosen", "effort": "high", "chosen": {"think": "x" * 600}, "rejected": {"think": "y" * 150}},
        {"id": "empty-rej", "effort": "high", "chosen": {"think": "x" * 200}, "rejected": {"think": ""}},
        {"id": "off-ok", "effort": "off", "chosen": {"think": ""}, "rejected": {"think": "y" * 400}},
    ]
    kept, dropped = drop_unbalanced_think_pairs(pairs, 2.0)
    assert [p["id"] for p in kept] == ["ok", "off-ok"]
    assert [p["id"] for p in dropped] == ["short-chosen", "long-chosen", "empty-rej"]
