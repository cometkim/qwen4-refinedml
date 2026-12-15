"""Unit tests for static weight edits baked into a GGUF trunk (`engines/strata/merge_peft_gguf.py --edit`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

LIN = "model.language_model.layers.33.linear_attn.out_proj"
GATE = "model.language_model.layers.33.mlp.gate"
FULL = "model.language_model.layers.15.self_attn.o_proj"


def _merger():
    spec = importlib.util.spec_from_file_location(
        "merge_peft_gguf", Path(__file__).resolve().parent.parent / "engines" / "strata" / "merge_peft_gguf.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_static_deltas_scale_head_columns_and_router_rows() -> None:
    m = _merger()
    rng = np.random.default_rng(0)
    lin = rng.standard_normal((8, 6 * 4)).astype(np.float32)  # a readout of 6 heads x 4
    gate = rng.standard_normal((5, 7)).astype(np.float32)  # a router of 5 experts
    full = rng.standard_normal((8, 2 * 6)).astype(np.float32)  # an output projection of 2 heads x 6

    def weight(module: str) -> np.ndarray:
        return {LIN: lin, GATE: gate, FULL: full}[module]

    edit = {
        "deltanet_heads": {"head_dim": 4, "factor": 0.3, "heads": [[33, 1], [33, 3, 0.0]]},
        "router_rows": {"factor": 0.0, "rows": [[33, 2]]},
        "attention_heads": {"head_dim": 6, "factor": 0.5, "heads": [[15, 0]]},
    }
    deltas = m.static_deltas(edit, weight)
    assert set(deltas) == {LIN, GATE, FULL}
    readout = lin + deltas[LIN]
    assert np.allclose(readout[:, 4:8], 0.3 * lin[:, 4:8]) and np.allclose(readout[:, 12:16], 0.0)
    untouched = [c for c in range(24) if c not in range(4, 8) and c not in range(12, 16)]
    assert np.allclose(readout[:, untouched], lin[:, untouched])
    routed = gate + deltas[GATE]
    assert np.allclose(routed[2], 0.0) and np.allclose(np.delete(routed, 2, axis=0), np.delete(gate, 2, axis=0))
    out = full + deltas[FULL]
    assert np.allclose(out[:, 0:6], 0.5 * full[:, 0:6]) and np.allclose(out[:, 6:12], full[:, 6:12])

    # The edit lands on the matrix it is given: with an adapter already added, on that merged one.
    merged = lin + 2.0
    edit_one = {"deltanet_heads": {"head_dim": 4, "factor": 0.3, "heads": [[33, 1]]}}
    assert np.allclose(merged + m.static_deltas(edit_one, lambda module: merged)[LIN], np.where((np.arange(24) // 4) == 1, 0.3, 1.0) * merged)


def test_a_head_outside_its_matrix_is_refused() -> None:
    m = _merger()
    lin = np.ones((8, 24), dtype=np.float32)
    edit = {"deltanet_heads": {"head_dim": 4, "factor": 0.3, "heads": [[33, 6]]}}
    with pytest.raises(SystemExit, match="outside"):
        m.static_deltas(edit, lambda module: lin)


def test_head_edit_follows_the_trunk_s_head_order() -> None:
    """The trunk keeps the DeltaNet value heads in a 16x2 order; a scaled head is re-ordered like an adapter's change."""
    m = _merger()
    rng = np.random.default_rng(1)
    w = rng.standard_normal((8, 4096)).astype(np.float32)  # 32 heads x 128 against 8 output features
    perm32 = np.arange(32, dtype=np.int64).reshape(16, 2).T.reshape(32)
    trunk_cols = (perm32[:, None] * 128 + np.arange(128, dtype=np.int64)[None, :]).reshape(-1)
    g = np.ascontiguousarray(w[:, trunk_cols])
    turned, rows, cols, err = m.read(g, w)
    assert not turned and err < 0.05 and (cols == trunk_cols).all()
    edit = {"deltanet_heads": {"head_dim": 128, "factor": 0.3, "heads": [[33, 5]]}}
    delta = m.static_deltas(edit, lambda module: w)[LIN]
    want = w * np.where((np.arange(4096) // 128) == 5, 0.3, 1.0)
    assert np.allclose(g + delta[rows][:, cols], want[:, trunk_cols], atol=1e-4)


def test_the_hf_model_takes_the_same_edit_as_the_trunk() -> None:
    """What the trainer and the probe load in place is what the merger bakes into the served trunk."""
    import torch

    from refinedml.train.static_edit import apply_static_edit

    m = _merger()
    rng = np.random.default_rng(2)
    lin, gate, full = (rng.standard_normal(s).astype(np.float32) for s in ((8, 6 * 4), (5, 7), (8, 2 * 6)))

    class Layer:
        def __init__(self):
            self.linear_attn = type("M", (), {})()
            self.linear_attn.out_proj = type("M", (), {})()
            self.linear_attn.out_proj.weight = torch.nn.Parameter(torch.from_numpy(lin.copy()))
            self.self_attn = type("M", (), {})()
            self.self_attn.o_proj = type("M", (), {})()
            self.self_attn.o_proj.weight = torch.nn.Parameter(torch.from_numpy(full.copy()))
            self.mlp = type("M", (), {})()
            self.mlp.gate = type("M", (), {})()
            self.mlp.gate.weight = torch.nn.Parameter(torch.from_numpy(gate.copy()))

    layers = [Layer() for _ in range(34)]
    model = type("M", (), {})()
    model.model = type("M", (), {})()
    model.model.layers = layers
    weights = {LIN: lin, GATE: gate, FULL: full}
    edit = {
        "deltanet_heads": {"head_dim": 4, "factor": 0.3, "heads": [[33, 1], [33, 3, 0.0]]},
        "router_rows": {"factor": 0.0, "rows": [[33, 2]]},
        "attention_heads": {"head_dim": 6, "factor": 0.5, "heads": [[15, 0]]},
    }
    assert apply_static_edit(model, edit) == 3
    where = {LIN: (33, "linear_attn.out_proj"), GATE: (33, "mlp.gate"), FULL: (15, "self_attn.o_proj")}
    for module, weight in weights.items():
        layer, rest = where[module]
        obj = layers[layer]
        for part in rest.split("."):
            obj = getattr(obj, part)
        assert np.allclose(obj.weight.detach().numpy(), weight + m.static_deltas(edit, lambda name: weights[name])[module], atol=1e-5)
    # An edit past the matrix is refused.
    with pytest.raises(SystemExit, match="outside"):
        apply_static_edit(model, {"router_rows": {"factor": 0.0, "rows": [[33, 9]]}})
