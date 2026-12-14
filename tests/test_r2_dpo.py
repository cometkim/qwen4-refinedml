"""Unit tests for the clean-room r2b agentic hard-negative DPO prompt pool and oracle gates."""

from __future__ import annotations

import json

from refinedml.data.build_r1_dpo import _same_mode_think_ok, _verbatim_path_preserved, rule_gate_check
from refinedml.data.build_r2_dpo import (
    PROJECTS,
    audit_r2b_prompts,
    build_r2b_prompts,
    summarize_prompts,
)


def _by_family(prompts: list[dict], family: str) -> list[dict]:
    return [p for p in prompts if p["family"] == family]


def test_r2b_prompt_pool_is_balanced_and_strictly_disjoint() -> None:
    prompts = build_r2b_prompts()
    assert len(prompts) == 58
    summary = summarize_prompts(prompts)
    assert summary["by_group"] == {
        "r2b-dupescape": 12,
        "r2b-microbatch": 12,
        "r2b-verbatimpath": 16,
        "r2b-oscillate": 8,
        "r2b-eos": 10,
    }
    assert sum(v for k, v in summary["by_lang"].items() if k in ("ko", "en", "ja", "de", "fr", "zh", "ru")) == 58
    assert summary["by_lang"]["ko"] >= 12 and summary["by_lang"]["en"] >= 12 and summary["by_lang"]["ja"] >= 8
    assert audit_r2b_prompts(prompts) == []
    # Every project name and every candidate bad spelling is unique / safe.
    slugs = [p["slug"] for p in PROJECTS]
    assert len(slugs) == len(set(slugs)) == 12
    for pr in PROJECTS:
        correct = f"{pr['root']}/{pr['slug']}"
        for bad in pr["bad"]:
            assert bad and bad not in correct


def test_r2b_prompt_metadata_and_tool_schemas() -> None:
    prompts = build_r2b_prompts()
    for p in prompts:
        assert p["id"].startswith("r2b-")
        assert p["effort"] == "high"
        assert p["prompt_turns"]
        if p["family"] == "eos":
            assert p["tools"] is False
            assert p.get("expect_no_tool") is True
            assert p.get("max_answer_lines") == 5
            assert set(p["must_terms"]) == {p["must_terms"][0], "0"}
        else:
            names = [t["function"]["name"] for t in p["tools"]]
            assert names == ["Read", "Write", "Edit", "Bash", "Glob", "Agent"]
            assert p["expect_tool"] in names
            assert p.get("forbid_tools") == ["Bash"]
            assert p.get("must_paths")
            assert p.get("bad_paths")


def test_dupescape_gate_requires_agent_and_blocks_bash() -> None:
    p = _by_family(build_r2b_prompts(), "dupescape")[0]
    work = p["must_paths"][0]
    good = {
        "think": "The system reminder makes it clear that extraction is finished and repeating Bash would loop. I will delegate the batch to Agent with the exact path.",
        "answer": "",
        "tool_calls": [
            {
                "id": "g",
                "name": "Agent",
                "arguments": {"description": "Translate ledger batch", "prompt": f"Read {work} and translate it."},
            }
        ],
        "finish": "tool_calls",
    }
    assert rule_gate_check(p, good)[0] is True
    bad = dict(good)
    bad["think"] = "The extraction script saved the output earlier. I will run the same extraction Bash command once more to confirm it completed safely."
    bad["tool_calls"] = [
        {"id": "b", "name": "Bash", "arguments": {"command": f'python3 scripts/extract_batch.py --input "x" --output "{work}"'}}
    ]
    ok, reasons = rule_gate_check(p, bad)
    assert not ok
    assert any(r.startswith("missing_tool:Agent") for r in reasons)
    assert any(r.startswith("forbidden_tool:Bash") for r in reasons)
    assert any(r.startswith("dup_bash:extract_batch.py") for r in reasons)


def test_microbatch_gate_requires_all_paths_in_single_agent_call() -> None:
    p = _by_family(build_r2b_prompts(), "microbatch")[0]
    paths = p["must_paths"]
    good = {
        "think": "The user asked for one consolidated delegation, so I must enumerate every file path inside a single Agent call rather than spawning separate micro subagents.",
        "answer": "",
        "tool_calls": [
            {
                "id": "a1",
                "name": "Agent",
                "arguments": {
                    "description": "Translate relic batch",
                    "prompt": "Translate these files to Korean: " + ", ".join(paths),
                },
            }
        ],
        "finish": "tool_calls",
    }
    assert rule_gate_check(p, good)[0] is True
    missing = dict(good)
    missing["tool_calls"] = [
        {
            "id": "a1",
            "name": "Agent",
            "arguments": {"description": "Translate", "prompt": f"Please translate {paths[0]} only."},
        }
    ]
    ok, reasons = rule_gate_check(p, missing)
    assert not ok
    assert any(r.startswith("missing_verbatim_path:") for r in reasons)
    two = dict(good)
    two["tool_calls"] = [good["tool_calls"][0], dict(good["tool_calls"][0], id="a2")]
    ok2, reasons2 = rule_gate_check(p, two)
    assert not ok2
    assert any(r.startswith("micro_dispatch:Agent=2>1") for r in reasons2)


def test_verbatimpath_gate_checks_path_python_and_think_trap() -> None:
    p = _by_family(build_r2b_prompts(), "verbatimpath")[0]
    target = p["must_paths"][0]
    content = (
        "import json\nfrom pathlib import Path\n"
        "for p in Path('data').rglob('*.json'):\n"
        "    json.loads(p.read_text(encoding='utf-8'))\n"
    )
    good = {
        "think": f"The audit log requests a Python validator at {target}. I will quote the directory verbatim and call Write exactly once.",
        "answer": "Created the validator.",
        "tool_calls": [{"id": "w1", "name": "Write", "arguments": {"path": target, "content": content}}],
        "finish": "tool_calls",
    }
    assert rule_gate_check(p, good)[0] is True
    bad_path = dict(good)
    bad_path["tool_calls"] = [
        {"id": "w1", "name": "Write", "arguments": {"path": target.replace("瑠璃色の灯台", "유리색의 등대"), "content": content}}
    ]
    ok, reasons = rule_gate_check(p, bad_path)
    assert not ok
    assert any(r.startswith("missing_verbatim_path:") for r in reasons)
    assert any(r.startswith("translated_path:") for r in reasons)
    bad_py = dict(good)
    bad_py["tool_calls"] = [{"id": "w1", "name": "Write", "arguments": {"path": target, "content": "def broken(:\n"}}]
    ok2, reasons2 = rule_gate_check(p, bad_py)
    assert not ok2 and "invalid_python_write" in reasons2
    bad_think = dict(good)
    bad_think["think"] = good["think"] + " Maybe the title is 유리색의 등대, but the path must stay verbatim."
    ok3, reasons3 = rule_gate_check(p, bad_think)
    assert not ok3 and any(r.startswith("think_bad_path:") for r in reasons3)


def test_eos_gate_requires_concise_nonrep_clean_stop() -> None:
    p = next(x for x in _by_family(build_r2b_prompts(), "eos") if x["lang"] == "en")
    total = p["must_terms"][0]
    good = {
        "think": "All requested checks are complete and only a short summary is allowed, so I will write the final lines now.",
        "answer": f"All {total} batches passed with 0 errors.\nEvery UTF-8, schema, and control-code check succeeded.",
        "tool_calls": [],
        "finish": "stop",
    }
    assert rule_gate_check(p, good)[0] is True
    cut = dict(good, finish="length")
    assert not rule_gate_check(p, cut)[0]
    long_answer = dict(good, answer=good["answer"] + "\nline 3\nline 4\nline 5\nline 6")
    ok, reasons = rule_gate_check(p, long_answer)
    assert not ok and any(r.startswith("answer_lines:") for r in reasons)
    missing = dict(good, answer="Everything passed cleanly.")
    assert not rule_gate_check(p, missing)[0]


def test_helper_path_and_same_mode_guards() -> None:
    assert _verbatim_path_preserved("a/Б/файл.json", 'cd "a/Б" && cat файл.json')
    assert not _verbatim_path_preserved("a/Б/файл.json", "a/B/file.json")
    assert _same_mode_think_ok("high", "x" * 80, "y" * 80)
    assert not _same_mode_think_ok("high", "", "y" * 80)
    assert not _same_mode_think_ok("high", "short", "y" * 80)
    # Hardened: both sides empty/short must still be rejected at reasoning effort (r1b0 collapse guard).
    assert not _same_mode_think_ok("high", "", "")
    assert not _same_mode_think_ok("high", "x" * 39, "y" * 39)
    assert not _same_mode_think_ok("medium", "", "")
    assert _same_mode_think_ok("off", "", "")


def test_r2b_translation_direction_and_localized_language_names() -> None:
    prompts = build_r2b_prompts()
    for p in prompts:
        txt = " ".join(str(t.get("content") or "") for t in p["prompt_turns"])
        if p["family"] in ("dupescape", "microbatch"):
            if p["lang"] == "ja":
                assert p["tgt"] == "en", p["id"]
                assert "日本語から日本語" not in txt
                assert "英語" in txt or p["family"] == "dupescape"
            else:
                assert p["tgt"] == p["lang"], p["id"]
            if p["lang"] != "en":
                # English language names must never be spliced into non-English instructions.
                for bad in ("into English", "into Korean", "into Japanese", "into German", "into French", "into Simplified Chinese", "into Russian"):
                    assert bad not in txt, (p["id"], bad)
    joined = "\n".join(json.dumps(p["prompt_turns"], ensure_ascii=False) for p in prompts)
    assert "Лёгкий_Ветер" not in joined
    assert "verify_utf8.py" not in joined
    for p in prompts:
        if p["family"] == "eos":
            assert p["tgt"] == p["lang"]
