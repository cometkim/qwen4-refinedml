"""PEFT LoRA target-module parsing, DeltaNet recurrence safety guard, and checkpoint target inference."""

from __future__ import annotations

import os
import re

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
    """Infer exact PEFT target module patterns from `adapter_model.safetensors` keys."""
    from safetensors import safe_open

    suffixes: list[str] = []
    seen: set[str] = set()
    layer_specific: dict[str, set[int]] = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt") as fh:
        for k in list(fh.keys()):
            if not k.endswith(".lora_A.weight"):
                continue
            mod = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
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
