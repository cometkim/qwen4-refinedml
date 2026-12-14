"""Lightweight LoRA adapter for Qwen4's custom `Qwen4MoeTextTopKRouter` (`mlp.gate`) plus target-module helpers.

Why a dedicated helper?
  `Qwen4MoeTextTopKRouter` stores `self.weight = nn.Parameter(num_experts, hidden_dim)` directly rather than wrapping
  an `nn.Linear`, so `peft.LoraConfig` cannot target `mlp.gate` natively. This module attaches standard `lora_A` /
  `lora_B` parameters onto each selected `layer.mlp.gate`, respects a `disable_router_lora(inner)` context manager
  (so selective forward-KL anchoring against stock `disable_adapter()` disables router deltas cleanly), and persists
  tensors into `adapter_model.safetensors` with exact `rank_pattern` / `alpha_pattern` entries in `adapter_config.json`
  so `engines/strata/merge_peft_gguf.py` merges `mlp.gate` losslessly into GGUF `blk.{L}.ffn_gate_inp.weight` (F32).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# DeltaNet recurrence dynamics that MUST stay frozen to preserve Qwen4's native 1M memory stability.
FORBIDDEN_DELTANET_RECURRENCE = (
    "A_log",
    "dt_bias",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "conv1d",
)


def parse_target_list(raw: str | list[str] | None, default: list[str], *, no_lm_head: bool = False) -> list[str]:
    """Normalize CLI/TOML target list and guard against accidentally unlocking DeltaNet recurrence parameters."""
    if raw is None or raw == "" or raw == []:
        items = list(default)
    elif isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        items = [str(x).strip() for x in raw if str(x).strip()]
    if no_lm_head:
        items = [t for t in items if t != "lm_head"]
    for t in items:
        for bad in FORBIDDEN_DELTANET_RECURRENCE:
            if bad in t:
                raise ValueError(
                    f"Target '{t}' touches DeltaNet recurrence parameter '{bad}', which must stay frozen for 1M stability. "
                    "Use 'linear_attn.out_proj' (post-recurrence readout) instead."
                )
    if not items:
        raise ValueError("At least one PEFT LoRA target module is required.")
    return items


def build_target_regex(targets: list[str]) -> str:
    """Build a PEFT `target_modules` regex from module suffixes or explicit regex patterns."""
    parts = []
    for t in targets:
        if any(ch in t for ch in ("\\", "(", "[", "|", "^", "$")):
            parts.append(t)
        else:
            parts.append(re.escape(t))
    return ".*(" + "|".join(parts) + ")$"


def infer_peft_targets_from_adapter(adapter_dir: str) -> list[str]:
    """Infer exact non-router PEFT target module patterns from `adapter_model.safetensors` keys."""
    from safetensors import safe_open

    suffixes: list[str] = []
    seen: set[str] = set()
    layer_specific: dict[str, set[int]] = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt") as fh:
        for k in list(fh.keys()):
            if not k.endswith(".lora_A.weight"):
                continue
            mod = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            if mod.endswith(".mlp.gate"):
                continue  # Handled by router_lora
            if mod == "lm_head":
                if "lm_head" not in seen:
                    seen.add("lm_head")
                    suffixes.append("lm_head")
                continue
            m = re.match(r"^(?:model\.)?layers\.(\d+)\.(.+)$", mod)
            if m:
                layer_specific.setdefault(m.group(2), set()).add(int(m.group(1)))
            else:
                if mod not in seen:
                    seen.add(mod)
                    suffixes.append(mod)

    for rest, lids in sorted(layer_specific.items()):
        # Keep exact layer restriction if the adapter only targeted a layer subset (e.g. L16..L39 linear_attn.out_proj)
        # Note: full_attention has 10 layers and linear_attention has 30 layers, so if all layers of that type are
        # covered (or >= 10 for self_attn / >= 30 for linear_attn / 40 for mlp), suffix alone is exact; otherwise emit
        # explicit layer regex so resume matches 100% of tensors cleanly.
        is_full_set = (
            (rest.startswith("self_attn.") and len(lids) == 10)
            or (rest.startswith("linear_attn.") and len(lids) == 30)
            or (rest.startswith("mlp.") and len(lids) == 40)
        )
        if is_full_set:
            suffixes.append(rest)
        else:
            lpat = "|".join(str(i) for i in sorted(lids))
            suffixes.append(rf"layers\.({lpat})\.{re.escape(rest)}")
    return suffixes


def parse_layer_ids(raw: str | list[int] | None, total_layers: int) -> list[int]:
    """Parse layer selection like '16..39' or '16,17,33,37' or None (all layers)."""
    if raw is None or raw == "" or raw == []:
        return list(range(total_layers))
    if isinstance(raw, list):
        return sorted({int(x) for x in raw if 0 <= int(x) < total_layers})
    out: set[int] = set()
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            a, b = part.split("..", 1)
            out.update(range(max(0, int(a)), min(total_layers, int(b) + 1)))
        elif "-" in part:
            a, b = part.split("-", 1)
            out.update(range(max(0, int(a)), min(total_layers, int(b) + 1)))
        else:
            idx = int(part)
            if 0 <= idx < total_layers:
                out.add(idx)
    return sorted(out)


def attach_router_lora(
    inner_model: Any,
    *,
    rank: int,
    alpha: float,
    rslora: bool = True,
    layer_ids: list[int] | None = None,
    dtype: torch.dtype = torch.float32,
) -> list[nn.Parameter]:
    """Attach low-rank trainable LoRA deltas directly onto `layer.mlp.gate` (`Qwen4MoeTextTopKRouter`).

    Defaults to `float32` (`fp32_router`) because router LoRA uses tiny learning rates (e.g. `lr * 0.25 = 5e-6`),
    where plain BF16 round-to-nearest stalls >90% of updates to zero (~1 MB total for 28 layers in FP32).
    """
    if rank <= 0:
        return []
    layers = inner_model.model.layers
    selected = layer_ids if layer_ids is not None else list(range(len(layers)))
    scale = float(alpha) / (math.sqrt(float(rank)) if rslora else float(rank))
    inner_model._router_lora_disabled = False
    inner_model._router_lora_meta = {
        "r": int(rank),
        "lora_alpha": float(alpha),
        "use_rslora": bool(rslora),
        "layers": list(selected),
    }

    params: list[nn.Parameter] = []
    for idx in selected:
        gate = layers[idx].mlp.gate
        if hasattr(gate, "_router_lora_orig_forward"):
            params.extend([gate.lora_A, gate.lora_B])
            continue
        w = gate.weight
        lora_a = nn.Parameter(torch.empty((rank, gate.hidden_dim), device=w.device, dtype=dtype))
        lora_b = nn.Parameter(torch.zeros((gate.num_experts, rank), device=w.device, dtype=dtype))
        nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
        gate.lora_A = lora_a
        gate.lora_B = lora_b
        gate._router_lora_scale = scale
        gate._router_lora_orig_forward = gate.forward

        def _make_forward(g: Any, owner: Any):
            def _wrapped(hidden_states: torch.Tensor):
                hs = hidden_states.reshape(-1, g.hidden_dim)
                router_logits = F.linear(hs, g.weight)
                if not getattr(owner, "_router_lora_disabled", False):
                    delta = F.linear(F.linear(hs.to(g.lora_A.dtype), g.lora_A), g.lora_B)
                    router_logits = router_logits + (g._router_lora_scale * delta).to(router_logits.dtype)
                router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
                router_top_value, router_indices = torch.topk(router_probs, g.top_k, dim=-1)
                if g.norm_topk_prob:
                    router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
                router_top_value = router_top_value.to(router_logits.dtype)
                return router_logits, router_top_value, router_indices

            return _wrapped

        gate.forward = _make_forward(gate, inner_model)
        params.extend([lora_a, lora_b])
    return params


@contextlib.contextmanager
def disable_router_lora(inner_model: Any):
    """Temporarily disable `mlp.gate` Router LoRA deltas (paired with PEFT's `model.disable_adapter()`)."""
    prev = getattr(inner_model, "_router_lora_disabled", False)
    inner_model._router_lora_disabled = True
    try:
        yield
    finally:
        inner_model._router_lora_disabled = prev


def save_router_lora(inner_model: Any, out_dir: str) -> int:
    """Persist attached `mlp.gate` LoRA weights into `adapter_model.safetensors` & `adapter_config.json`."""
    meta = getattr(inner_model, "_router_lora_meta", None)
    if not meta:
        return 0
    from safetensors.torch import load_file, save_file

    st_path = os.path.join(out_dir, "adapter_model.safetensors")
    cfg_path = os.path.join(out_dir, "adapter_config.json")
    tensors = load_file(st_path) if os.path.isfile(st_path) else {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.loads(fh.read())
    else:
        cfg = {}

    rank_pat = dict(cfg.get("rank_pattern") or {})
    alpha_pat = dict(cfg.get("alpha_pattern") or {})
    saved_n = 0
    for idx in meta["layers"]:
        gate = inner_model.model.layers[idx].mlp.gate
        if not (hasattr(gate, "lora_A") and hasattr(gate, "lora_B")):
            continue
        mod = f"model.layers.{idx}.mlp.gate"
        tensors[f"base_model.model.{mod}.lora_A.weight"] = gate.lora_A.detach().cpu().contiguous()
        tensors[f"base_model.model.{mod}.lora_B.weight"] = gate.lora_B.detach().cpu().contiguous()
        rank_pat[mod] = int(meta["r"])
        alpha_pat[mod] = float(meta["lora_alpha"])
        saved_n += 2

    if saved_n:
        save_file(tensors, st_path)
        cfg["rank_pattern"] = rank_pat
        cfg["alpha_pattern"] = alpha_pat
        cfg["router_lora"] = meta
        with open(cfg_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(cfg, fh, indent=2)
    return saved_n


def load_router_lora(inner_model: Any, adapter_dir: str, device: str) -> tuple[list[nn.Parameter], dict[str, Any] | None]:
    """Attach & restore `mlp.gate` Router LoRA weights from a saved adapter directory (if present)."""
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    st_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not (os.path.isfile(cfg_path) and os.path.isfile(st_path)):
        return [], None
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.loads(fh.read())
    meta = cfg.get("router_lora")
    if not meta:
        return [], None

    params = attach_router_lora(
        inner_model,
        rank=int(meta["r"]),
        alpha=float(meta["lora_alpha"]),
        rslora=bool(meta.get("use_rslora", cfg.get("use_rslora", False))),
        layer_ids=[int(i) for i in meta["layers"]],
    )
    from safetensors.torch import load_file

    saved = load_file(st_path)
    with torch.no_grad():
        for idx in meta["layers"]:
            gate = inner_model.model.layers[idx].mlp.gate
            ka = f"base_model.model.model.layers.{idx}.mlp.gate.lora_A.weight"
            kb = f"base_model.model.model.layers.{idx}.mlp.gate.lora_B.weight"
            if ka in saved and kb in saved:
                gate.lora_A.copy_(saved[ka].to(device, gate.lora_A.dtype))
                gate.lora_B.copy_(saved[kb].to(device, gate.lora_B.dtype))
    return params, meta
