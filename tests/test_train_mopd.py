"""Unit tests for Stage 2 MOPD 3-teacher on-policy distillation (`train_mopd.py`)."""

from __future__ import annotations

import random

import pytest
import torch

from refinedml.train.train_mopd import (
    BASALT_BUDGET_CUTOFF_MARKER,
    build_domain_step_plan,
    build_shared_a_lora_init,
    compute_svd_teacher_lora_init,
    mopd_rollout_drop_reason,
    mopd_sequence_loss,
    parse_domain_ratios,
    parse_domain_weights,
    student_logp_k1_from_vocab,
    topk_hybrid_token_losses,
)


def test_mopd_loss_gradient_direction_clipping_and_length_invariance() -> None:
    ent = torch.tensor(0.5)

    # 1. Teacher higher than student -> grad w.r.t. student logp is NEGATIVE (descending loss pushes student UP)
    s1 = torch.tensor([-2.0, -2.0], requires_grad=True)
    t1 = torch.tensor([-1.0, -1.0])
    loss1, m1 = mopd_sequence_loss(s1, t1, ent, adv_clip=5.0, entropy_coef=0.0)
    loss1.backward()
    assert s1.grad is not None
    assert float(s1.grad[0]) == pytest.approx(-0.5, abs=1e-6)  # -(1/|y|) * (+1.0)
    assert m1["clip_frac"] == 0.0

    # 2. Teacher lower than student -> grad is POSITIVE (descending loss pulls student DOWN)
    s2 = torch.tensor([-1.0, -1.0], requires_grad=True)
    t2 = torch.tensor([-2.0, -2.0])
    loss2, _ = mopd_sequence_loss(s2, t2, ent, adv_clip=5.0, entropy_coef=0.0)
    loss2.backward()
    assert s2.grad is not None
    assert float(s2.grad[0]) == pytest.approx(+0.5, abs=1e-6)

    # 3. Advantage clipping at +-5.0 prevents exploding gradients on outlier tokens
    s3 = torch.tensor([-20.0], requires_grad=True)
    t3 = torch.tensor([-0.5])  # raw adv = +19.5 -> clipped to +5.0
    loss3, m3 = mopd_sequence_loss(s3, t3, ent, adv_clip=5.0, entropy_coef=0.0)
    loss3.backward()
    assert m3["clip_frac"] == 1.0
    assert float(s3.grad[0]) == pytest.approx(-5.0, abs=1e-6)

    # 4. 1/|y| per-sequence normalization: a 2-tok sequence and a 200-tok sequence with identical per-token gap
    #    produce IDENTICAL total gradient magnitude sum(|grad|) so short T1 sequences are never starved!
    s_short = torch.full((2,), -2.0, requires_grad=True)
    t_short = torch.full((2,), -1.0)
    loss_s, _ = mopd_sequence_loss(s_short, t_short, ent, entropy_coef=0.0)
    loss_s.backward()

    s_long = torch.full((200,), -2.0, requires_grad=True)
    t_long = torch.full((200,), -1.0)
    loss_l, _ = mopd_sequence_loss(s_long, t_long, ent, entropy_coef=0.0)
    loss_l.backward()

    assert float(s_short.grad.abs().sum()) == pytest.approx(float(s_long.grad.abs().sum()), rel=1e-5)


def test_mopd_domain_ratios_and_stratified_step_plan() -> None:
    ratios = parse_domain_ratios("t1:0.35,t2:0.35,t3:0.30")
    assert ratios["t1"] == pytest.approx(0.35)
    assert ratios["t2"] == pytest.approx(0.35)
    assert ratios["t3"] == pytest.approx(0.30)

    by_dom = {"t1": list(range(0, 20)), "t2": list(range(20, 40)), "t3": list(range(40, 60))}
    plan = build_domain_step_plan(by_dom, ratios, accum=10, total_steps=12, rng=random.Random(0))
    assert len(plan) == 12
    for step_batch in plan:
        assert len(step_batch) == 10
        n1 = sum(1 for i in step_batch if i < 20)
        n2 = sum(1 for i in step_batch if 20 <= i < 40)
        n3 = sum(1 for i in step_batch if i >= 40)
        assert n3 == 3
        assert {n1, n2} == {3, 4} or (n1 == 4 and n2 == 3)


def test_topk_hybrid_exact_zero_at_match_and_pushes_down_off_support_tail() -> None:
    torch.manual_seed(0)
    # 1. Exact zero loss & zero gradient when student == teacher (guarantees t3=stock starts at 0.0000)
    logits = torch.randn(4, 20)
    logp = torch.log_softmax(logits, dim=-1)
    top_lp, top_idx = torch.topk(logp, k=5, dim=-1)
    t_tail = torch.logsumexp(logp.scatter(-1, top_idx, float("-inf")), dim=-1, keepdim=True)
    t_k1 = torch.cat([top_lp, t_tail], dim=-1)

    s_logits = logits.clone().detach().requires_grad_(True)
    s_k1 = student_logp_k1_from_vocab(torch.log_softmax(s_logits, dim=-1), top_idx)
    tloss, fkl, jsd = topk_hybrid_token_losses(s_k1, t_k1, jsd_weight=0.5)
    tloss.mean().backward()
    assert float(tloss.detach().max()) < 1e-6
    assert float(fkl.detach().max()) < 1e-6
    assert float(jsd.detach().max()) < 1e-6
    assert s_logits.grad is not None and float(s_logits.grad.abs().max()) < 1e-6

    # 2. Student puts ~0.95 mass on an off-support banned token (outside teacher top-3) while teacher prefers token 0:
    #    gradient must push teacher token 0 UP (grad < 0) AND push banned tail token 10 DOWN (grad > 0), with zero NaN.
    t_logits = torch.full((1, 16), -12.0)
    t_logits[0, 0] = 3.0
    t_logits[0, 1] = 1.0
    t_logp = torch.log_softmax(t_logits, dim=-1)
    top_lp2, top_idx2 = torch.topk(t_logp, k=3, dim=-1)
    t_tail2 = torch.logsumexp(t_logp.scatter(-1, top_idx2, float("-inf")), dim=-1, keepdim=True)
    t_k1_2 = torch.cat([top_lp2, t_tail2], dim=-1).to(torch.float16)

    s_logits2 = torch.full((1, 16), -4.0)
    s_logits2[0, 10] = 3.0  # off-support leaked English/wrong-script token
    s_logits2[0, 0] = 0.0
    s_logits2.requires_grad_(True)
    s_k1_2 = student_logp_k1_from_vocab(torch.log_softmax(s_logits2, dim=-1), top_idx2)
    tloss2, fkl2, jsd2 = topk_hybrid_token_losses(s_k1_2, t_k1_2, jsd_weight=0.5)
    assert torch.isfinite(tloss2).all() and float(fkl2.detach()) > 0.5 and float(jsd2.detach()) > 0.1
    tloss2.mean().backward()
    assert s_logits2.grad is not None and torch.isfinite(s_logits2.grad).all()
    assert float(s_logits2.grad[0, 0]) < -0.4  # strongly boosts teacher's preferred token
    assert float(s_logits2.grad[0, 10]) > +0.4  # strongly suppresses off-support leaked token!


def test_topk_hybrid_matches_exact_full_vocab_when_k_equals_v_minus_1() -> None:
    torch.manual_seed(7)
    t_logp = torch.log_softmax(torch.randn(5, 8), dim=-1)
    s_logp = torch.log_softmax(torch.randn(5, 8), dim=-1)
    # Full-vocab exact FKL & JSD
    p_t, p_s = t_logp.exp(), s_logp.exp()
    exact_fkl = (p_t * (t_logp - s_logp)).sum(dim=-1)
    log_m = torch.logaddexp(t_logp, s_logp) - float(torch.log(torch.tensor(2.0)))
    exact_jsd = 0.5 * (p_t * (t_logp - log_m)).sum(dim=-1) + 0.5 * (p_s * (s_logp - log_m)).sum(dim=-1)

    # K = V-1 = 7 + 1 tail bucket must equal exact full-vocab FKL & JSD to float32 precision
    top_lp, top_idx = torch.topk(t_logp, k=7, dim=-1)
    t_tail = torch.logsumexp(t_logp.scatter(-1, top_idx, float("-inf")), dim=-1, keepdim=True)
    t_k1 = torch.cat([top_lp, t_tail], dim=-1)
    s_k1 = student_logp_k1_from_vocab(s_logp, top_idx)
    _, fkl, jsd = topk_hybrid_token_losses(s_k1, t_k1, jsd_weight=0.5)
    assert torch.allclose(fkl, exact_fkl, atol=1e-5)
    assert torch.allclose(jsd, exact_jsd, atol=1e-5)


def test_svd_teacher_lora_init_exact_stock_start_and_subspace_capture() -> None:
    """Verify QR+SVD teacher union init starts bit-exact at stock (B=0), matches teacher A RMS,
    and captures the exact union input subspace with zero output-channel cancellation."""
    torch.manual_seed(123)
    d_out, d_in, r = 48, 32, 4
    # Construct T1 and T2 whose deltas act on orthogonal rank-2 subspaces (total union rank = 4 == r)
    # and include an opposite-sign shared channel to prove stacking avoids cancellation.
    u1, _ = torch.linalg.qr(torch.randn(d_out, r, dtype=torch.float64))
    v_all, _ = torch.linalg.qr(torch.randn(d_in, r, dtype=torch.float64))
    a1 = torch.zeros(r, d_in, dtype=torch.float64)
    a1[:2] = v_all[:, :2].T * 0.05
    b1 = torch.zeros(d_out, r, dtype=torch.float64)
    b1[:, :2] = u1[:, :2] * 2.0

    a2 = torch.zeros(r, d_in, dtype=torch.float64)
    a2[0] = v_all[:, 0] * 0.05  # same input direction as T1[0] with opposite B sign!
    a2[1:3] = v_all[:, 2:4].T * 0.05
    b2 = torch.zeros(d_out, r, dtype=torch.float64)
    b2[:, 0] = -u1[:, 0] * 2.0  # opposite output sign would cancel under naive Delta1 + Delta2!
    b2[:, 1:3] = u1[:, 2:4] * 2.0

    t1 = {"m.lora_A.weight": a1.to(torch.bfloat16), "m.lora_B.weight": b1.to(torch.bfloat16)}
    t2 = {"m.lora_A.weight": a2.to(torch.bfloat16), "m.lora_B.weight": b2.to(torch.bfloat16)}

    init_t, stats = compute_svd_teacher_lora_init([t1, t2], [0.5, 0.5], rank=r)
    assert float(init_t["m.lora_B.weight"].abs().max()) == 0.0  # exact stock start!
    assert init_t["m.lora_A.weight"].dtype == torch.bfloat16
    assert stats["captured_energy_pct"] > 99.5

    # Verify all 4 union input basis vectors lie inside row-space(A_init)
    a_init = init_t["m.lora_A.weight"].to(torch.float64)
    q_init, _ = torch.linalg.qr(a_init.T, mode="reduced")  # [d_in, r]
    proj = q_init @ (q_init.T @ v_all)
    assert float((proj - v_all).abs().max()) < 0.02

    # Shared-A helper preserves A verbatim and zeros B
    shared = build_shared_a_lora_init(t1)
    assert torch.equal(shared["m.lora_A.weight"], t1["m.lora_A.weight"])
    assert float(shared["m.lora_B.weight"].abs().max()) == 0.0


def test_mopd_rollout_hygiene_filters_length_budget_protocol_and_loops() -> None:
    clean = {"finish": "stop", "think": "Translate naturally.", "answer": "안녕하세요.", "reward": 0.9}
    assert mopd_rollout_drop_reason(clean) is None
    assert mopd_rollout_drop_reason({**clean, "finish": "tool_calls", "answer": ""}) is None
    assert mopd_rollout_drop_reason({**clean, "finish": "length"}) == "length:length"
    assert mopd_rollout_drop_reason({**clean, "finish": "error:Timeout"}) == "error"
    assert mopd_rollout_drop_reason({**clean, "think": f"Step 1. {BASALT_BUDGET_CUTOFF_MARKER}"}) == "budget_cutoff"
    assert mopd_rollout_drop_reason({**clean, "think": "Plan <tool_call>\n<function=Write>"}) == "protocol"
    assert mopd_rollout_drop_reason({**clean, "answer": "bad </think> leak"}) == "protocol"
    assert mopd_rollout_drop_reason({**clean, "think": "Let me write the file.\n" * 9}) == "loop"
    assert mopd_rollout_drop_reason({**clean, "reward": -0.5}, min_reward=0.0) == "min_reward"
    assert parse_domain_weights("t1:1.5,t2:1.0,t3:0.8") == {"t1": 1.5, "t2": 1.0, "t3": 0.8}
