"""Unit tests for Stage 2 MOPD 3-teacher on-policy distillation (`train_mopd.py`)."""

from __future__ import annotations

import random

import pytest
import torch

from refinedml.train.train_mopd import build_domain_step_plan, mopd_sequence_loss, parse_domain_ratios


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
