"""Unit tests for Stage 2 DPO loss math and gradients."""

from __future__ import annotations

import math

import pytest


def test_dpo_loss_math_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    from refinedml.train import train_dpo as td

    # When policy == ref, DPO loss == log(2), margin == 0.0
    ref_c = torch.tensor(-0.4)
    ref_r = torch.tensor(-0.9)
    pol_c = ref_c.clone().requires_grad_(True)
    pol_r = ref_r.clone().requires_grad_(True)

    loss, m = td.dpo_loss_fn(pol_c, pol_r, ref_c, ref_r, beta=0.5, sft_weight=0.0)
    assert math.isclose(float(loss), math.log(2.0), rel_tol=1e-5)
    assert abs(m["margin"]) < 1e-6

    loss.backward()
    # Chosen gradient must be negative (increase chosen logp), rejected gradient positive (decrease rejected logp)
    assert pol_c.grad is not None and float(pol_c.grad) < 0.0
    assert pol_r.grad is not None and float(pol_r.grad) > 0.0

    # With positive margin and sft_weight > 0, chosen-NLL anchor adds cleanly
    pol_c2 = torch.tensor(-0.2, requires_grad=True)
    pol_r2 = torch.tensor(-1.5, requires_grad=True)
    loss2, m2 = td.dpo_loss_fn(pol_c2, pol_r2, ref_c, ref_r, beta=0.5, sft_weight=0.15, chosen_avg_logp=pol_c2)
    assert m2["margin"] > 0.0
    assert m2["acc"] == 1.0
    assert float(loss2) > m2["dpo"]
