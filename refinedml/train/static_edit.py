"""Static weight edits against long-context loops, applied in place to the HF model.

The same JSON `engines/strata/merge_peft_gguf.py --edit` bakes into a served trunk, so a checkpoint is trained, probed
and served under one edit (the edit is taken against the base checkpoint's matrix there too, the adapter's change
added on top, as applying this to the loaded weights before the adapter is attached gives here):

    {"deltanet_heads":  {"head_dim": 128, "factor": 0.3, "heads": [[layer, head, factor?], ...]},
     "attention_heads": {"head_dim": 256, "factor": 0.5, "heads": [[layer, head, factor?], ...]},
     "router_rows":     {"factor": 0.0, "rows": [[layer, expert, factor?], ...]}}

A head is scaled by scaling the block of columns its readout reads it with (`linear_attn.out_proj` /
`self_attn.o_proj`), a routed expert by scaling its row of the router (`mlp.gate`). The Phase-3 probes of
EXPERIMENT_LOG section 3 measured these as run-time hooks; here they are weights.
"""

from __future__ import annotations

import json
from typing import Any

import torch

GROUPS = {  # a group of the edit -> (the module it scales, the list that names its units)
    "deltanet_heads": ("linear_attn.out_proj", "heads"),
    "attention_heads": ("self_attn.o_proj", "heads"),
    "router_rows": ("mlp.gate", "rows"),
}


def edit_units(edit: dict[str, Any]) -> list[tuple[int, str, int, float, int]]:
    """(layer, module under the layer, unit, factor, head_dim; head_dim 0 for a router row) for every edited unit."""
    units: list[tuple[int, str, int, float, int]] = []
    for key, (module, list_key) in GROUPS.items():
        group = edit.get(key) or {}
        items = group.get(list_key) or []
        if not items:
            continue
        head_dim = int(group.get("head_dim") or 0)
        for item in items:
            units.append((int(item[0]), module, int(item[1]), float(item[2]) if len(item) > 2 else float(group["factor"]), head_dim))
    return units


def apply_static_edit(model: Any, edit: dict[str, Any]) -> int:
    """Scale the edited heads' columns and router rows of the loaded model in place; returns the matrices touched."""
    layers = model.model.layers
    touched: set[tuple[int, str]] = set()
    with torch.no_grad():
        for layer, module, unit, factor, head_dim in edit_units(edit):
            obj = layers[layer]
            for part in module.split("."):
                obj = getattr(obj, part)
            weight = obj.weight
            if head_dim:
                lo, hi = unit * head_dim, (unit + 1) * head_dim
                if hi > weight.shape[1]:
                    raise SystemExit(f"static edit: head {unit} of layer {layer} is outside {module} ({weight.shape[0]} into {weight.shape[1]})")
                weight[:, lo:hi] *= factor
            else:
                if unit >= weight.shape[0]:
                    raise SystemExit(f"static edit: expert {unit} of layer {layer} is outside {module} ({weight.shape[0]} into {weight.shape[1]})")
                weight[unit, :] *= factor
            touched.add((layer, module))
    return len(touched)


def load_edit(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
