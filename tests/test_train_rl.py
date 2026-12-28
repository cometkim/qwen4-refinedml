"""Unit tests for Stage 2 RL rewards (`rl_rewards.py`) and GSPO / OAPL trainers (`train_rl.py`)."""

from __future__ import annotations

import math

import pytest
import torch

from refinedml.train.rl_rewards import detect_repetition_loop, score_rollout, strip_harmless_wrapper
from refinedml.train.train_rl import (
    compute_gspo_advantages,
    compute_oapl_vstar_and_advantages,
    gspo_item_loss,
    oapl_item_loss,
)


def test_wrapper_invariant_translation_reward_does_not_penalize_chat_heading() -> None:
    """Harmless `**Translation:**` wrappers must NOT be penalized (no score-hacking reward)."""
    prompt = {
        "slice": "trans_high",
        "lang": "ko",
        "effort": "high",
        "prompt_turns": [{"role": "user", "content": "Translate to Korean:\n\nThe weather is sunny and warm today."}],
        "reference": "오늘 날씨는 맑고 따뜻합니다.",
    }
    bare_rollout = {"think": "Keep tone natural.", "answer": "오늘 날씨는 맑고 따뜻합니다.", "finish": "stop", "reasoning_tokens": 20}
    wrapped_rollout = {
        "think": "Keep tone natural.",
        "answer": "**한국어 번역:**\n\n---\n\n오늘 날씨는 맑고 따뜻합니다.\n\n---\n### Notes\n- Natural tone.",
        "finish": "stop",
        "reasoning_tokens": 20,
    }
    r_bare = score_rollout(prompt, bare_rollout)
    r_wrap = score_rollout(prompt, wrapped_rollout)
    assert strip_harmless_wrapper(wrapped_rollout["answer"]) == bare_rollout["answer"]
    assert r_bare["passed"] and r_wrap["passed"]
    assert r_bare["reward"] == pytest.approx(r_wrap["reward"], abs=1e-4)

    # Real faults (English leakage, Chinese script bleed, repetition loop) MUST get hard 0.0
    r_en = score_rollout(prompt, {**bare_rollout, "answer": "오늘 weather 날씨는 맑고 따뜻합니다."})
    assert not r_en["passed"] and r_en["reward"] == 0.0
    assert any(x.startswith("en_leak:") for x in r_en["reasons"])

    r_zh = score_rollout(prompt, {**bare_rollout, "answer": "오늘 날씨는 맑고 温暖합니다."})
    assert not r_zh["passed"] and r_zh["reward"] == 0.0
    assert any(x.startswith("other_script:") for x in r_zh["reasons"])


def test_repetition_loop_detector_catches_ja_pp0_sentence_and_ngram_loops() -> None:
    ja_loop = (
        "成人式の未来は、若者の参加率を向上させることである。"
        "成人式の未来は、若者の参加率を向上させることである。"
        "成人式の未来は、若者の参加率を向上させることである。"
    )
    hit, why = detect_repetition_loop(ja_loop)
    assert hit and "rep" in why

    clean_ja = "自宅の防音対策には、厚手のカーテンやラグを敷くのが手軽で効果的です。壁に吸音パネルを貼る方法もあります。"
    hit2, _ = detect_repetition_loop(clean_ja)
    assert not hit2


def test_preserve_reward_checks_verbatim_paths_and_cot_collapse() -> None:
    prompt = {
        "slice": "preserve",
        "lang": None,
        "effort": "high",
        "prompt_turns": [
            {"role": "user", "content": "Inspect `projects/星屑の記録_v2/work/armors_batch.json` and patch it."}
        ],
        "reference": "",
    }
    ok = score_rollout(
        prompt,
        {
            "think": "Need to read the exact path without altering Japanese characters.",
            "answer": "Patched `projects/星屑の記録_v2/work/armors_batch.json`.",
            "finish": "stop",
            "reasoning_tokens": 64,
        },
    )
    assert ok["passed"] and ok["reward"] == 1.0

    # Mutated path (simplified Chinese 记 instead of 記) must fail
    bad_path = score_rollout(
        prompt,
        {
            "think": "Let me read the path.",
            "answer": "Patched `projects/星屑の记录_v2/work/armors_batch.json`.",
            "finish": "stop",
            "reasoning_tokens": 64,
        },
    )
    assert not bad_path["passed"] and bad_path["reward"] == 0.0
    assert any(x.startswith("path_mutated:") for x in bad_path["reasons"])

    # Genuine empty-think collapse on high effort must fail
    collapsed = score_rollout(
        prompt,
        {
            "think": "",
            "answer": "Patched `projects/星屑の記録_v2/work/armors_batch.json`.",
            "finish": "stop",
            "reasoning_tokens": 1,
        },
    )
    assert not collapsed["passed"] and collapsed["reward"] == 0.0
    assert any(x.startswith("cot_collapsed:") for x in collapsed["reasons"])


def test_gspo_loss_gradient_direction_clipping_and_k3_kl_anchor() -> None:
    # 1. Positive advantage pushes pol_avg_lp UP; negative advantage pushes pol_avg_lp DOWN
    old_lp = torch.tensor(-1.5)
    ent = torch.tensor(0.5)

    p_pos = torch.tensor(-1.5, requires_grad=True)
    loss_pos, m_pos = gspo_item_loss(p_pos, old_lp, adv=+1.0, ent=ent, kl_beta=0.0, entropy_coef=0.0)
    loss_pos.backward()
    assert p_pos.grad is not None and float(p_pos.grad) < 0.0  # descending loss increases p_pos!
    assert m_pos["clipped"] == 0.0

    p_neg = torch.tensor(-1.5, requires_grad=True)
    loss_neg, _ = gspo_item_loss(p_neg, old_lp, adv=-1.0, ent=ent, kl_beta=0.0, entropy_coef=0.0)
    loss_neg.backward()
    assert p_neg.grad is not None and float(p_neg.grad) > 0.0  # descending loss decreases p_neg!

    # 2. Tight GSPO upper clip (4e-4): once ratio > 1 + 4e-4 with adv > 0, PG gradient clips to 0
    p_over = torch.tensor(-1.5 + 0.01, requires_grad=True)  # exp(0.01) ~ 1.01 > 1.0004
    loss_over, m_over = gspo_item_loss(p_over, old_lp, adv=+1.0, ent=ent, eps_high=4e-4, kl_beta=0.0, entropy_coef=0.0)
    loss_over.backward()
    assert m_over["clipped"] == 1.0
    assert float(p_over.grad) == pytest.approx(0.0, abs=1e-7)

    # 3. Zero-advantage preservation item still gets exact restoring KL gradient toward old_lp
    p_drift = torch.tensor(-1.4, requires_grad=True)  # drifted +0.1 above old_lp
    loss_kl, m_kl = gspo_item_loss(p_drift, old_lp, adv=0.0, ent=ent, kl_beta=0.05, entropy_coef=0.0)
    loss_kl.backward()
    assert m_kl["kl"] > 0.0
    assert float(p_drift.grad) > 0.0  # pulls p_drift back DOWN toward old_lp!

    # 4. Zero-variance reward group returns exact zero advantages
    assert compute_gspo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]


def test_oapl_vstar_and_self_quenching_restoring_force() -> None:
    # 1. Binary mixed group (50/50) with beta1=1.0: V* = ln((e + 1)/2) ~ 0.6201 > 0.5 -> negative mean advantage
    v_star, advs = compute_oapl_vstar_and_advantages([1.0, 1.0, 0.0, 0.0], beta1=1.0)
    expected_v = math.log((math.e + 1.0) / 2.0)
    assert v_star == pytest.approx(expected_v, rel=1e-6)
    assert sum(advs) / len(advs) < 0.0

    # All-1 preservation group: V* = 1.0, A* = 0.0 -> automatic KL anchor!
    v_all1, advs_all1 = compute_oapl_vstar_and_advantages([1.0, 1.0, 1.0, 1.0], beta1=1.0)
    assert v_all1 == pytest.approx(1.0, abs=1e-6)
    assert all(abs(a) < 1e-6 for a in advs_all1)

    # 2. Self-quenching equilibrium & restoring force:
    # Target equilibrium is beta2 * delta = adv_star -> delta* = 0.5 / 0.01 = +50.0
    old_sum = torch.tensor(-500.0)
    old_avg = torch.tensor(-1.0)
    ent = torch.tensor(0.5)

    # Below target (delta = 0 < 50): pushes pol_sum UP (grad < 0)
    p_under = torch.tensor(-500.0, requires_grad=True)
    loss_u, _ = oapl_item_loss(p_under, old_sum, old_avg, old_avg, adv_star=0.5, ent=ent, beta2=0.01, entropy_coef=0.0)
    loss_u.backward()
    assert float(p_under.grad) < 0.0

    # Exactly at equilibrium (delta = +50): grad == 0
    p_eq = torch.tensor(-450.0, requires_grad=True)
    loss_e, _ = oapl_item_loss(p_eq, old_sum, old_avg, old_avg, adv_star=0.5, ent=ent, beta2=0.01, entropy_coef=0.0)
    loss_e.backward()
    assert float(p_eq.grad) == pytest.approx(0.0, abs=1e-6)

    # Overshoot (delta = +80 > 50): sign flips -> restoring force pulls pol_sum BACK DOWN (grad > 0)!
    p_over = torch.tensor(-420.0, requires_grad=True)
    loss_o, _ = oapl_item_loss(p_over, old_sum, old_avg, old_avg, adv_star=0.5, ent=ent, beta2=0.01, entropy_coef=0.0)
    loss_o.backward()
    assert float(p_over.grad) > 0.0


def test_old_logp_cache_key_and_sequence_logp_disables_cache(tmp_path) -> None:
    """Verify sequence_logp_and_entropy passes use_cache=False (eval/train FLA parity) and cache keys distinguish edits."""
    import types

    from refinedml.train.train_rl import _adapter_fingerprint, _item_cache_key, sequence_logp_and_entropy

    k1 = _item_cache_key("g1", 0, [1, 2, 3], [-100, 2, 3])
    k2 = _item_cache_key("g1", 0, [1, 2, 4], [-100, 2, 4])
    k3 = _item_cache_key("g1", 0, [1, 2, 3], [-100, -100, 3])
    assert len({k1, k2, k3}) == 3

    ad_dir = tmp_path / "ad"
    ad_dir.mkdir()
    (ad_dir / "adapter_model.safetensors").write_bytes(b"v1")
    fp1 = _adapter_fingerprint(str(ad_dir))
    (ad_dir / "adapter_model.safetensors").write_bytes(b"v2")
    fp2 = _adapter_fingerprint(str(ad_dir))
    assert fp1 != fp2

    seen_kwargs: list[dict] = []

    class DummyBackbone(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, **kwargs):
            seen_kwargs.append(kwargs)
            return types.SimpleNamespace(last_hidden_state=torch.zeros((1, input_ids.shape[1], 4), dtype=torch.float32))

    class DummyInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = DummyBackbone()
            self.lm_head = torch.nn.Linear(4, 8, bias=False)

    # Ensure transformers qwen4_moe module stub exists if running on CPU-only test env
    import sys

    fake_q4m = types.SimpleNamespace(Qwen4MoeTextExperts=types.SimpleNamespace(pad_rows=None))
    orig = sys.modules.get("transformers.models.qwen4_moe.modeling_qwen4_moe")
    if orig is None:
        sys.modules["transformers.models.qwen4_moe.modeling_qwen4_moe"] = fake_q4m  # type: ignore[assignment]
        pkg = sys.modules.setdefault("transformers.models.qwen4_moe", types.ModuleType("transformers.models.qwen4_moe"))
        pkg.modeling_qwen4_moe = fake_q4m  # type: ignore[attr-defined]
    try:
        s_lp, a_lp, ent, n_tok = sequence_logp_and_entropy(DummyInner(), [1, 2, 3], [-100, 2, 3], device="cpu", head_chunk=2)
    finally:
        if orig is None:
            sys.modules.pop("transformers.models.qwen4_moe.modeling_qwen4_moe", None)
    assert seen_kwargs == [{"use_cache": False}]
    assert n_tok == 2
    assert float(a_lp.detach()) == pytest.approx(-math.log(8.0), abs=1e-5)
    assert float(s_lp.detach()) == pytest.approx(-2.0 * math.log(8.0), abs=1e-5)
    assert float(ent.detach()) == pytest.approx(math.log(8.0), abs=1e-5)


def test_reinforced_verifier_penalties_hierarchy_and_metricx_reward() -> None:
    """Verify R6 Stage-3 OAPL reinforced verifier: loop=-1.0 floor, healthy long CoT unpenalized,
    script/leak/placeholder/trap penalties, and wrapper-stripped MetricX-24 QE reward ordering."""
    from refinedml.train.rl_rewards import score_rollout_reinforced

    prompt = {
        "slice": "trans_high",
        "lang": "ko",
        "effort": "high",
        "prompt_turns": [
            {
                "role": "user",
                "content": "Translate to Korean:\n\nChrono Saga {hero} found the Grimoire \\C[1] inside the temple.",
            }
        ],
        "reference": "크로노 사가의 {hero}은 사원 안에서 마도서 \\C[1]을 발견했다.",
    }
    # 1. Clean answer with genuinely long healthy non-repetitive CoT and low MQM -> high positive reward (~0.90)!
    long_healthy_think = (
        "Let us examine every proper noun and placeholder carefully before drafting. "
        "First, Chrono Saga is a fantasy title that maps naturally to 크로노 사가 in Korean rather than 서가. "
        "Second, the variable token {hero} must remain byte-exact with its braces intact so runtime interpolation succeeds. "
        "Third, Grimoire should be rendered idiomatically as 마도서 instead of a stiff phonetic loanword. "
        "Fourth, the RPG Maker color control code \\C[1] must appear in the exact clause position without spaces added. "
        "Fifth, inside the temple corresponds smoothly to 사원 안에서 with natural Korean past-tense ending 발견했다. "
        "Sixth, check script purity across all clauses so no stray Hanzi, Japanese kana, or leftover English words appear."
    )
    clean_good = score_rollout_reinforced(
        prompt,
        {
            "think": long_healthy_think,
            "answer": "**번역:**\n\n크로노 사가의 {hero}은 사원 안에서 마도서 \\C[1]을 발견했다.",
            "finish": "stop",
            "reasoning_tokens": 500,
            "metricx_mqm": 3.0,
        },
    )
    clean_mid = score_rollout_reinforced(
        prompt,
        {
            "think": "Plan.",
            "answer": "크로노 사가의 {hero}은 사원 안에서 마도서 \\C[1]을 발견했다.",
            "finish": "stop",
            "reasoning_tokens": 20,
            "metricx_mqm": 9.0,
        },
    )
    assert clean_good["passed"] and clean_mid["passed"]
    assert clean_good["reward"] == pytest.approx(0.90, abs=1e-4)
    assert clean_mid["reward"] == pytest.approx(0.70, abs=1e-4)
    assert clean_good["reward"] > clean_mid["reward"]

    # 2. Single EN leak -> mild negative penalty (-0.15)
    en_leak = score_rollout_reinforced(
        prompt,
        {
            "think": "Plan.",
            "answer": "크로노 사가의 {hero}은 temple 안에서 마도서 \\C[1]을 발견했다.",
            "finish": "stop",
            "reasoning_tokens": 20,
        },
    )
    assert not en_leak["passed"] and -0.50 < en_leak["reward"] < 0.0

    # 3. Dropped placeholder or transliteration trap -> strong negative penalty
    trap_hit = score_rollout_reinforced(
        prompt,
        {
            "think": "Plan.",
            "answer": "크로노 서가의 {hero}은 사원 안에서 그리모와르를 발견했다.",
            "finish": "stop",
            "reasoning_tokens": 20,
        },
    )
    assert not trap_hit["passed"] and trap_hit["reward"] <= -0.45
    assert any(r.startswith("placeholder_lost:") for r in trap_hit["reasons"])
    assert any(r.startswith("translit_trap:") for r in trap_hit["reasons"])

    # 4. Repetition loop or think_open_echo -> HARD -1.00 floor!
    loop_hit = score_rollout_reinforced(
        prompt,
        {
            "think": "Wait — I need to re-check the path.\n" * 6,
            "answer": "크로노 사가의 {hero}은 사원 안에서 마도서 \\C[1]을 발견했다.",
            "finish": "stop",
            "reasoning_tokens": 60,
        },
    )
    assert not loop_hit["passed"] and loop_hit["reward"] == -1.0
    assert any(r.startswith("loop:think_open_echo") for r in loop_hit["reasons"])


def test_rl_rewards_catches_preserve_length_think_tool_leak_hesitation_yield_and_batch_json() -> None:
    """Verify structural RL reward fixes:
    1. `preserve` with `finish='length'` is NEVER exempt (hard -1.0 floor).
    2. `<tool_call>` inside `<think>` and hesitation spirals (`Let me write...` x8+) are penalized.
    3. Async-wait `expect_no_tool_call` penalizes spurious tool calls.
    4. `batch` inspects `Write` JSON payload for script bleed, invalid JSON, and path mutations.
    """
    from refinedml.train.rl_rewards import (
        BASALT_BUDGET_CUTOFF_MARKER,
        _extract_prompt_and_ref_for_batch,
        score_rollout_reinforced,
    )

    # 1. Preserve length truncation is no longer exempt!
    pres_prompt = {
        "slice": "preserve",
        "lang": None,
        "effort": "xhigh",
        "prompt_turns": [{"role": "user", "content": "Solve the proof carefully."}],
        "reference": "",
    }
    trunc = score_rollout_reinforced(
        pres_prompt,
        {"think": "Working...", "answer": "Partial answer", "finish": "length", "reasoning_tokens": 1800},
    )
    assert not trunc["passed"] and trunc["reward"] == -1.0
    assert any(r.startswith("bad_finish:length") for r in trunc["reasons"])

    # 2. Budget cutoff & <tool_call> inside <think> & hesitation spiral
    cut = score_rollout_reinforced(
        pres_prompt,
        {"think": BASALT_BUDGET_CUTOFF_MARKER, "answer": "Done.", "finish": "stop", "reasoning_tokens": 500},
    )
    assert not cut["passed"] and cut["reward"] == -1.0 and "budget_cutoff" in cut["reasons"]

    tc_leak = score_rollout_reinforced(
        pres_prompt,
        {"think": "Let me write <tool_call><function=Write>", "answer": "Done.", "finish": "stop", "reasoning_tokens": 20},
    )
    assert not tc_leak["passed"] and "think_tool_call_leak" in tc_leak["reasons"]

    hes_loop = score_rollout_reinforced(
        pres_prompt,
        {"think": "Let me write the file now.\n" * 9, "answer": "Done.", "finish": "stop", "reasoning_tokens": 100},
    )
    assert not hes_loop["passed"] and hes_loop["reward"] == -1.0
    assert any(r.startswith("loop:think_hesitation") for r in hes_loop["reasons"])

    # 3. Async-wait turn yield (expect_no_tool_call=True)
    wait_prompt = {
        "slice": "preserve",
        "lang": None,
        "effort": "high",
        "expect_no_tool_call": True,
        "prompt_turns": [{"role": "user", "content": "Subagent launched in background; wait for notification."}],
        "reference": "",
    }
    spurious = score_rollout_reinforced(
        wait_prompt,
        {
            "think": "Check status.",
            "answer": "",
            "tool_calls": [{"name": "Bash", "arguments": {"command": "sleep 5"}}],
            "finish": "tool_calls",
            "reasoning_tokens": 15,
        },
    )
    assert not spurious["passed"] and "spurious_tool_call" in spurious["reasons"]

    # 4. Batch slice inspects Write JSON payload for script bleed, invalid JSON, and path mutation
    batch_prompt = {
        "slice": "batch",
        "lang": "ko",
        "effort": "high",
        "expect_tool_call": True,
        "prompt_turns": [
            {"role": "user", "content": "Translate entries to Korean and write `work/星屑の記録/batch_001.json`."}
        ],
        "reference": "",
    }
    clean_batch = score_rollout_reinforced(
        batch_prompt,
        {
            "think": "Translate cleanly.",
            "answer": "",
            "tool_calls": [
                {
                    "name": "Write",
                    "arguments": {
                        "file_path": "work/星屑の記録/batch_001.json",
                        "content": '{"id": "item_01", "text": "별빛의 검을 발견했다."}',
                    },
                }
            ],
            "finish": "tool_calls",
            "reasoning_tokens": 30,
        },
    )
    assert clean_batch["passed"] and clean_batch["reward"] == 1.0

    bleed_batch = score_rollout_reinforced(
        batch_prompt,
        {
            "think": "Translate cleanly.",
            "answer": "",
            "tool_calls": [
                {
                    "name": "Write",
                    "arguments": {
                        "file_path": "work/星屑の記録/batch_001.json",
                        "content": '{"id": "item_01", "text": "별빛의 剑을 発見했다."}',
                    },
                }
            ],
            "finish": "tool_calls",
            "reasoning_tokens": 30,
        },
    )
    assert not bleed_batch["passed"] and bleed_batch["reward"] < 0.0
    assert any(r.startswith("other_script:") for r in bleed_batch["reasons"])

    bad_json_batch = score_rollout_reinforced(
        batch_prompt,
        {
            "think": "Translate.",
            "answer": "",
            "tool_calls": [
                {
                    "name": "Write",
                    "arguments": {"file_path": "work/星屑の記録/batch_001.json", "content": '{"id": "item_01", broken'},
                }
            ],
            "finish": "tool_calls",
            "reasoning_tokens": 30,
        },
    )
    assert not bad_json_batch["passed"] and any(r.startswith("invalid_json_payload:") for r in bad_json_batch["reasons"])

    mut_path_batch = score_rollout_reinforced(
        batch_prompt,
        {
            "think": "Translate.",
            "answer": "",
            "tool_calls": [
                {
                    "name": "Write",
                    "arguments": {
                        "file_path": "work/성설의기록/batch_001.json",
                        "content": '{"id": "item_01", "text": "별빛의 검을 발견했다."}',
                    },
                }
            ],
            "finish": "tool_calls",
            "reasoning_tokens": 30,
        },
    )
    assert not mut_path_batch["passed"] and any(r.startswith("path_mutated:") for r in mut_path_batch["reasons"])

    # 5. _extract_prompt_and_ref_for_batch targets the substantive Write turn, not only the 1-line post-Write confirm
    multi_turn_row = {
        "turns": [
            {"role": "user", "content": "Read and translate."},
            {"role": "assistant", "answer": "", "tool_calls": [{"name": "Read", "arguments": {"file_path": "a.json"}}]},
            {"role": "tool", "content": '{"a": "hello"}'},
            {
                "role": "assistant",
                "answer": "",
                "tool_calls": [{"name": "Write", "arguments": {"file_path": "b.json", "content": '{"a": "안녕"}'}}],
            },
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "answer": "Done writing b.json."},
        ]
    }
    pt, _ref, expect_tc = _extract_prompt_and_ref_for_batch(multi_turn_row)
    assert expect_tc is True and len(pt) == 3 and pt[-1]["role"] == "tool"
