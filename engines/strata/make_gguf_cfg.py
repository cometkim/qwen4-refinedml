"""Portable Strata GGUF run-config generator powered by Typer + `RefinedMLSettings`."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from refinedml.models.settings import RefinedMLSettings


class DraftingMode(StrEnum):
    off = "off"
    auto = "auto"
    auto_best = "auto_best"


app = typer.Typer(add_completion=False, help="Generate a portable Strata JSON serve config for Qwen4-35B-A3B GGUF.")


@app.command()
def generate(
    out: Annotated[Path, typer.Option("--out", help="Output JSON config path.")],
    trunk: Annotated[Path, typer.Option("--trunk", help="Path to merged Q4_K_XL/Q8_0 trunk GGUF.")],
    pack: Annotated[Path, typer.Option("--pack", help="Path to Strata model pack directory.")],
    tokenizer: Annotated[
        Path | None, typer.Option("--tokenizer", help="Override tokenizer directory (default: <pack>/tokenizer).")
    ] = None,
    ple_gguf: Annotated[str | None, typer.Option("--ple-gguf", help="Path to shard-2 PLE GGUF.")] = None,
    model_name: Annotated[str | None, typer.Option("--model-name")] = None,
    ctx: Annotated[int, typer.Option("--ctx", min=1024)] = 32768,
    kv: Annotated[
        str,
        typer.Option("--kv", help="KV cache precision (default int8 = K8V8, matching Q8 1M production and avoiding k8v4 V4 degradation on GGUF)."),
    ] = "int8",
    prefill: Annotated[int, typer.Option("--prefill", min=256)] = 2048,
    reserve_mib: Annotated[int, typer.Option("--reserve-mib", min=0)] = 512,
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    gpu: Annotated[int | None, typer.Option("--gpu", min=0)] = None,
    no_vision: Annotated[bool, typer.Option("--no-vision", help="Disable vision encoder for text-only eval.")] = False,
    drafting: Annotated[DraftingMode, typer.Option("--drafting")] = DraftingMode.off,
    expert_profile: Annotated[Path | None, typer.Option("--expert-profile", help="Optional expert-profile bin.")] = None,
    conversation_cache_mib: Annotated[
        int, typer.Option("--conversation-cache-mib", min=0, help="Strata KV snapshot cache MiB (0 disables SSD spill for stateless eval).")
    ] = 0,
) -> None:
    """Write a machine-neutral Strata JSON server config."""
    s = RefinedMLSettings()
    out_path = out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trunk_str = str(trunk.resolve())
    pack_str = str(pack.resolve())
    ple = ple_gguf if ple_gguf is not None else s.strata_ple_gguf
    eff_host = host or s.strata_host
    eff_port = port if port is not None else s.strata_port
    eff_gpu = gpu if gpu is not None else s.strata_gpu

    engine_args = [
        "--pack",
        pack_str,
        "--native",
        trunk_str,
        "--native-dense-gguf",
        trunk_str,
        "--expert-cache",
        "auto",
        "--prefill",
        str(prefill),
        "--vram-reserve-mib",
        str(reserve_mib),
        "--kv",
        kv,
        "--spec",
        "2",
        "--max-context",
        str(ctx),
        "--conversation-cache-mib",
        str(conversation_cache_mib),
    ]
    if expert_profile is not None:
        engine_args += ["--expert-profile", str(expert_profile.resolve())]
    if ple:
        engine_args += ["--ple-gguf", str(Path(ple).resolve())]

    eff_model = model_name or ("qwen4-35b-a3b-ud-q4_k_xl" if "q4_k_xl" in trunk_str.lower() else s.student_model)
    cfg = {
        "exe": "component:strata-q4-lite",
        "args": engine_args,
        "tokenizer": str(tokenizer.resolve()) if tokenizer is not None else str(Path(pack_str) / "tokenizer"),
        "model_name": eff_model,
        "arch": "qwen4exp_q4_lite",
        "log": str(out_path.with_suffix(".engine.log")),
        "host": eff_host,
        "port": eff_port,
        "drafting": drafting.value,
        "effort": "high",
        "thinking": "on",
        "no_vision": bool(no_vision),
        "gpu": eff_gpu,
        "gpus_asked": True,
        "env": {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(eff_gpu),
        },
    }
    out_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    typer.echo(f"Wrote Strata config: {out_path} (host={eff_host}, port={eff_port}, ctx={ctx}, gpu={eff_gpu})")


if __name__ == "__main__":
    app()
