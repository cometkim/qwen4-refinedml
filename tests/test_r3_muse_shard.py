"""Unit tests for the clean-room r3 Hybrid Muse 1.5 distillation builder (`build_r3_muse_shard.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refinedml.data.build_r2_agentic import RESERVED_EVAL_VAL_MARKERS, TOOLS
from refinedml.data.build_r2_dpo import PROJECTS as R2_DPO_PROJECTS
from refinedml.data.build_r3_muse_shard import (
    DEFAULT_MAX_THINK_CHARS,
    HARD_MAX_THINK_CHARS,
    R3_PROJECTS,
    _sync_shard_to_peer,
    audit_r3_rows,
    build_r3_specs,
    compress_teacher_think,
    verify_r3_row,
)


def test_r3_specs_are_clean_room_disjoint_and_balanced() -> None:
    specs = build_r3_specs()
    assert len(specs) == 48
    ids = [s.rid for s in specs]
    assert len(ids) == len(set(ids)), "duplicate r3 spec IDs"

    # Zero overlap with eval/val reserved markers and r2b DPO projects
    r2_dpo_slugs = {p["slug"] for p in R2_DPO_PROJECTS}
    for pr in R3_PROJECTS:
        assert pr["slug"] not in r2_dpo_slugs
        pdir = f"{pr['root']}/{pr['slug']}"
        for bad in pr["bad"]:
            assert bad and bad not in pdir

    for s in specs:
        pos = {k: v for k, v in s.__dict__.items() if k not in ("bad_tokens", "write_forbid_contain", "forbid_answer_contain")}
        blob = json.dumps(pos, ensure_ascii=False)
        for marker in RESERVED_EVAL_VAL_MARKERS:
            assert marker not in blob, f"{s.rid} leaked reserved marker {marker!r}"
        for dpo_slug in r2_dpo_slugs:
            assert dpo_slug not in blob, f"{s.rid} overlaps r2b DPO project {dpo_slug!r}"

    # Verify high-inertia dupescape uses 18-28 prior turns (significantly harder than r2's 5-8 turns)
    inertia = [s for s in specs if s.group == "r3-muse-inertia-escape"]
    assert len(inertia) == 14
    assert all(16 <= s.dup_n_attempts <= 30 and s.history_drop for s in inertia)


def test_compress_teacher_think_caps_bloat_and_preserves_verbatim_paths() -> None:
    path_tok = "Fjordbrücke_Süd -南の橋梁-_v2.0"
    verbose = (
        "The user wants to delegate translation of the extracted batch immediately.\n"
        "Wait, let me double-check every single character of the log line by line.\n"
        "Actually, I should re-read the entire log again just to be completely certain.\n"
        f"Exact target directory verified verbatim: `{path_tok}`.\n"
        + ("Checking line item again for completeness without changing any parameter. " * 25)
        + "\nStop repeating Bash and invoke Agent once with the exact verbatim path."
    )
    comp = compress_teacher_think(verbose, required_tokens=[path_tok], max_chars=DEFAULT_MAX_THINK_CHARS)
    assert 60 <= len(comp) <= DEFAULT_MAX_THINK_CHARS
    assert path_tok in comp
    assert "Wait, let me double-check" not in comp
    assert "Actually, I should" not in comp


def test_verify_r3_row_rejects_bloated_muse_cot_and_accepts_compressed_oracle() -> None:
    specs = {s.rid: s for s in build_r3_specs()}
    sp = specs["r3-delegate-ko-01"]
    good_row = {
        "id": sp.rid,
        "group": sp.group,
        "effort": "high",
        "tools": TOOLS,
        "part": "sft-r3-muse",
        "lang": "ko",
        "turns": [
            {"role": "system", "content": sp.system},
            {"role": "user", "content": sp.user},
            {
                "role": "assistant",
                "think": f"제시된 4개 파일은 이미 검증되어 있으므로 경로 `{sp.must_think_tokens[0]}`를 그대로 유지해 한 번의 Agent 호출로 위임합니다.",
                "answer": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "Agent",
                        "arguments": {
                            "description": "Translate 4 JSON files",
                            "prompt": "Translate " + ", ".join(sp.must_paths),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": sp.agent_result},
            {
                "role": "assistant",
                "think": "위임이 완료되었으므로 합쇼체로 간결하게 보고하고 종료합니다.",
                "answer": "4개 JSON 파일의 한국어 번역을 단일 Agent 배치로 위임 완료했습니다.",
            },
        ],
    }
    assert verify_r3_row(good_row, sp) == []

    # Bloated raw Muse CoT (> HARD_MAX_THINK_CHARS) must be rejected!
    bloated = json.loads(json.dumps(good_row))
    bloated["turns"][2]["think"] = bloated["turns"][2]["think"] + (" 추가 점검 내용입니다." * 100)
    assert len(bloated["turns"][2]["think"]) > HARD_MAX_THINK_CHARS
    errs = verify_r3_row(bloated, sp)
    assert any("compressed CoT cap" in e for e in errs)

    # Global contamination audit passes against real eval_suites & validation!
    assert audit_r3_rows([good_row], Path("data/eval_suites"), Path("data/validation")) == []


def test_sync_shard_to_peer_uses_dotenv_and_fails_loudly_when_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess

    from refinedml import dashboard

    shard = tmp_path / "04_muse_agentic.jsonl"
    shard.write_text("{}\n", encoding="utf-8")

    # Empty in both os.environ and .env -> must raise, never silently skip!
    monkeypatch.delenv("TEST_PEER_HOST", raising=False)
    monkeypatch.setattr(dashboard, "_read_dotenv_var", lambda _k: "")
    with pytest.raises(RuntimeError, match="refusing to silently skip"):
        _sync_shard_to_peer(shard, "TEST_PEER_HOST", "~/repo")

    # Populated via .env fallback -> resolves host and invokes scp with exact remote target.
    monkeypatch.setattr(dashboard, "_read_dotenv_var", lambda k: "peer-host" if k == "TEST_PEER_HOST" else "")
    monkeypatch.setattr(dashboard, "resolve_scp_bin", lambda: "scp-mock")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check=False: calls.append(list(cmd)))

    rel = Path("data/tool_calling_batch/04_muse_agentic.jsonl")
    _sync_shard_to_peer(rel, "TEST_PEER_HOST", "~/repo/")
    assert calls == [["scp-mock", "-q", str(rel), "peer-host:~/repo/data/tool_calling_batch/04_muse_agentic.jsonl"]]
