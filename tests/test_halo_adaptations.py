"""Unit tests for Blackwell SM120/SM121 AdamWBF16, TITO probes, pass@k filtering, and verifier hardening."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from refinedml.data.difficulty_filter import bernoulli_variance, score_prompt_difficulty, unbiased_pass_at_k
from refinedml.data.verifier_hardening import (
    audit_agentic_verifiers,
    audit_contamination,
    guarded_rewrite,
    ngram_jaccard,
    validate_persona_rewrite,
)
from refinedml.eval.tito_probe import probe_chat_template
from refinedml.train.adamw_bf16 import MULTI_TENSOR_LAUNCH_CAPABILITIES, AdamWBF16, clip_and_step
from refinedml.train.router_lora import attach_router_lora

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_adamw_bf16_capabilities_include_blackwell_sm121() -> None:
    assert (12, 0) in MULTI_TENSOR_LAUNCH_CAPABILITIES
    assert (12, 1) in MULTI_TENSOR_LAUNCH_CAPABILITIES


def test_adamw_bf16_eliminates_small_lr_stall_and_reproduces_deterministically() -> None:
    torch.manual_seed(0)
    w0 = torch.empty((4, 512), dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(w0, a=math.sqrt(5))
    grad = torch.randn_like(w0) * 0.01

    p_fp32 = torch.nn.Parameter(w0.clone())
    p_bf16_plain = torch.nn.Parameter(w0.to(torch.bfloat16).clone())
    p_bf16_sr_a = torch.nn.Parameter(w0.to(torch.bfloat16).clone())
    p_bf16_sr_b = torch.nn.Parameter(w0.to(torch.bfloat16).clone())

    o_fp32 = torch.optim.AdamW([p_fp32], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0)
    o_plain = torch.optim.AdamW([p_bf16_plain], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0)
    o_sr_a = AdamWBF16([("layer.lora_A", p_bf16_sr_a)], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0, use_triton=False)
    o_sr_b = AdamWBF16([("layer.lora_A", p_bf16_sr_b)], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0, use_triton=False)

    for _ in range(80):
        p_fp32.grad = grad.clone()
        p_bf16_plain.grad = grad.to(torch.bfloat16)
        p_bf16_sr_a.grad = grad.to(torch.bfloat16)
        p_bf16_sr_b.grad = grad.to(torch.bfloat16)
        o_fp32.step()
        o_plain.step()
        o_sr_a.step()
        o_sr_b.step()
        o_fp32.zero_grad(set_to_none=True)
        o_plain.zero_grad(set_to_none=True)
        o_sr_a.zero_grad(set_to_none=True)
        o_sr_b.zero_grad(set_to_none=True)

    d_fp32 = (p_fp32.detach() - w0).abs().mean().item()
    d_plain = (p_bf16_plain.detach().float() - w0.to(torch.bfloat16).float()).abs().mean().item()
    d_sr = (p_bf16_sr_a.detach().float() - w0.to(torch.bfloat16).float()).abs().mean().item()

    # Plain BF16 stalls (>80% update lost), whereas AdamWBF16 SR tracks FP32 closely and reproduces bit-for-bit.
    assert d_plain < 0.25 * d_fp32
    assert 0.85 * d_fp32 <= d_sr <= 1.15 * d_fp32
    assert torch.equal(p_bf16_sr_a, p_bf16_sr_b)


def test_adamw_bf16_mixed_dtype_and_deferred_clip() -> None:
    p_bf16 = torch.nn.Parameter(torch.ones((16, 32), dtype=torch.bfloat16) * 0.1)
    p_fp32 = torch.nn.Parameter(torch.ones((4, 32), dtype=torch.float32) * 0.1)
    opt = AdamWBF16(
        [
            {"params": [p_bf16], "param_names": ["base.lora"], "lr": 1e-3},
            {"params": [p_fp32], "param_names": ["router.lora"], "lr": 2.5e-4},
        ],
        use_triton=False,
    )
    p_bf16.grad = torch.full_like(p_bf16, 10.0)
    p_fp32.grad = torch.full_like(p_fp32, 10.0)
    norm = clip_and_step(opt, [p_bf16, p_fp32], max_norm=1.0)
    assert float(norm) > 10.0
    assert float(p_fp32.detach().mean()) < 0.1
    assert float(p_bf16.detach().float().mean()) < 0.1


def test_router_lora_defaults_to_fp32_to_prevent_bf16_stall() -> None:
    class _FakeGate(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 16
            self.num_experts = 8
            self.top_k = 2
            self.norm_topk_prob = True
            self.weight = torch.nn.Parameter(torch.zeros((8, 16), dtype=torch.bfloat16))

        def forward(self, hs: torch.Tensor):
            return hs, hs, hs

    class _FakeInner:
        def __init__(self) -> None:
            gate = _FakeGate()
            layer = type("L", (), {"mlp": type("M", (), {"gate": gate})()})()
            self.model = type("Model", (), {"layers": [layer]})()

    inner = _FakeInner()
    params = attach_router_lora(inner, rank=4, alpha=4.0, layer_ids=[0])
    assert len(params) == 2
    assert all(p.dtype == torch.float32 for p in params)


def test_tito_probe_detects_good_and_broken_templates() -> None:
    class _MockTok:
        def __init__(self, *, strip_tool_think: bool = False) -> None:
            self.strip_tool_think = strip_tool_think

        def apply_chat_template(
            self,
            messages,
            tools=None,
            add_generation_prompt=False,
            tokenize=False,
            reasoning_effort="high",
            preserve_thinking=False,
        ):
            parts = []
            last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
            for idx, m in enumerate(messages):
                r = m["role"]
                if r == "assistant":
                    rc = m.get("reasoning_content", "")
                    if self.strip_tool_think or (not preserve_thinking and idx < last_user):
                        rc = ""
                    parts.append(f"<|im_start|>assistant\n<think>{rc}</think>{m.get('content', '')}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{r}\n{m.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>" + ("</think>" if reasoning_effort == "off" else ""))
            txt = "".join(parts)
            if tokenize:
                return [ord(ch) for ch in txt]
            return txt

    good = probe_chat_template(_MockTok(strip_tool_think=False))
    assert good.ok
    assert good.user_nudge_default_strips_think is True
    assert good.preserve_thinking_keeps_think is True
    assert good.tito_tool_prefix_exact is True
    assert good.tito_nudge_prefix_exact is True

    bad = probe_chat_template(_MockTok(strip_tool_think=True))
    assert not bad.ok
    assert not bad.tool_chain_keeps_think


def test_passk_and_variance_difficulty_filter() -> None:
    assert unbiased_pass_at_k(8, 0, 1) == 0.0
    assert unbiased_pass_at_k(8, 8, 1) == 1.0
    assert abs(unbiased_pass_at_k(8, 4, 1) - 0.5) < 1e-9
    assert abs(unbiased_pass_at_k(8, 1, 8) - 1.0) < 1e-9
    assert bernoulli_variance(0.5) == 0.25
    assert bernoulli_variance(0.0) == 0.0
    assert bernoulli_variance(1.0) == 0.0

    # Multi-turn prompt with 6/8 passes exceeds multi-turn 4/8 cap, whereas 3/8 stays frontier
    mt_prompt = {"id": "mt-1", "group": "tool", "expect_tool": "Bash", "prompt_turns": [{"role": "user", "content": "hi"}]}
    above = score_prompt_difficulty(mt_prompt, [{"rule_ok": i < 6, "answer": "ok"} for i in range(8)])
    assert above.bucket == "above_cap" and not above.keep_for_onpolicy

    front = score_prompt_difficulty(mt_prompt, [{"rule_ok": i < 4, "answer": "ok"} for i in range(8)])
    assert front.bucket == "frontier" and front.keep_for_onpolicy and front.recommended_repeats == 3

    strag = score_prompt_difficulty(
        mt_prompt, [{"rule_ok": i < 2, "completion_tokens": 26000} for i in range(4)], max_median_tokens=24000
    )
    assert strag.bucket == "straggler" and not strag.keep_for_onpolicy


def test_verifier_hardening_and_guarded_persona_rewriting() -> None:
    # 1. Both real agentic eval suites must pass 100% oracle and leak 0% adversarial shortcuts
    for name in ("tasks_agentic_eval.jsonl", "tasks_agentic_70k.jsonl"):
        tasks = [json.loads(ln) for ln in (REPO_ROOT / "data" / "eval_suites" / name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep = audit_agentic_verifiers(tasks)
        assert rep["hardened"], f"Verifier audit failed for {name}: {rep}"
        assert rep["oracle_pass_rate"] == 1.0
        assert rep["shortcut_leaks"] == []

    # 2. Guarded persona rewrite rejects dropped identifiers / numbers / negations / formal cues, accepts faithful paraphrase
    orig = (
        "Bash 툴로 `projects/CHRONO SAGA -クロノ サーガ-_v1.2/data` 폴더의 JSON 파일 3개를 확인하고, "
        "경로를 절대 번역하지 말고 격식체(~합니다)로 보고해 주세요."
    )
    bad_drop_path = "Bash 툴로 크로노 사가 폴더의 JSON 파일 3개를 확인하고 절대 번역하지 말고 격식체(~합니다)로 보고하세요."
    bad_drop_neg = "Bash 툴로 `projects/CHRONO SAGA -クロノ サーガ-_v1.2/data` 폴더의 JSON 파일 3개를 확인하고 격식체(~합니다)로 보고하세요."
    good_paraphrase = (
        "로컬 리포지토리 점검 요청: `projects/CHRONO SAGA -クロノ サーガ-_v1.2/data` 내부에 있는 JSON 파일 3개를 "
        "Bash 도구로 검사한 뒤, 파일 경로 원형은 번역 금지 조건을 지켜 격식체(~합니다) 요약만 전달해 주십시오."
    )

    assert not validate_persona_rewrite(orig, bad_drop_path).accepted
    assert not validate_persona_rewrite(orig, bad_drop_neg).accepted
    text_out, val = guarded_rewrite(orig, good_paraphrase)
    assert val.accepted and text_out == good_paraphrase
    assert ngram_jaccard(orig, good_paraphrase) < 0.8

    fallback_out, bad_val = guarded_rewrite(orig, bad_drop_path)
    assert not bad_val.accepted and fallback_out == orig

    # 3. Contamination firewall catches exact & near-duplicate overlap
    cont = audit_contamination(
        [("tr-1", orig), ("tr-2", "Completely unrelated prompt about weather telemetry.")],
        [("ev-1", orig)],
    )
    assert not cont["clean"] and len(cont["exact_hits"]) == 1


def test_r2_agentic_shard_clean_and_disjoint() -> None:
    from refinedml.data.build_r2_agentic import audit_rows

    shard = REPO_ROOT / "data" / "tool_calling_batch" / "03_r2_agentic.jsonl"
    rows = [json.loads(ln) for ln in shard.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 56
    problems = audit_rows(rows, REPO_ROOT / "data" / "eval_suites", REPO_ROOT / "data" / "validation")
    assert problems == [], f"03_r2_agentic audit failed: {problems[:10]}"


def test_fla_conv1d_route_defaults_on_and_can_be_switched_off() -> None:
    from refinedml.train import triton_kernels
    from refinedml.train.triton_kernels import fla_causal_conv1d_available

    # CPU-only hosts (no Triton) must report the route honestly unavailable instead of patching anything.
    assert fla_causal_conv1d_available() is triton_kernels.HAS_TRITON
    if not triton_kernels.HAS_TRITON:
        counts = triton_kernels.enable_blackwell_fusions(torch.nn.Linear(2, 2), enabled=True)
        assert counts == {"rms_norm": 0, "rms_norm_gated": 0, "gated_residual": 0, "fla_causal_conv1d": 0}
    # An explicit opt-out never installs the route, whatever the host can do.
    off = triton_kernels.enable_blackwell_fusions(torch.nn.Linear(2, 2), enabled=True, use_fla_conv1d=False)
    assert off["fla_causal_conv1d"] == 0
