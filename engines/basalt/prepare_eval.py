"""Deterministic Basalt v0.7.3+ pack preparation & v2 JSON server config generator for Qwen4-35B-A3B.

Provides a unified single-engine bridge so both Student (Qwen4-35B-A3B-RefinedML) and Teacher (Gemma-4-31B-IT)
can run strictly on Basalt v2 across Windows x64 (RTX 5090 sm_120) and Linux ARM64 (DGX Spark GB10 sm_121):
  1. `gguf` mode (default when `--lora` is provided): merges PEFT + Router LoRA into a GGUF trunk via
     `engines/strata/merge_peft_gguf.py` (preserving 100% GGUF quantization continuity, incl. QUASAR-QAT trunks),
     then converts it via Basalt v0.7.3 `tools/convert/convert.py --gguf <merged> --compat-bf16 --sections-from <BASE.basalt>`
     into `$REFINEDML_DATA_DIR/runs/engines/qwen4-<tag>.basalt`.
  2. `config-only` mode (when `--pack <existing.basalt>` is provided): skips pack conversion and writes
     deterministic Basalt v2 JSON server configs (`basalt-<tag>.json`, optional `-96k.json`, and optional
     unified multi-model student+teacher router JSON when `--with-teacher` is set).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.dashboard import resolve_scp_bin
from refinedml.models.settings import RefinedMLSettings

app = typer.Typer(add_completion=False, help="Deterministic Basalt v2 pack build & config generator.")


class BasaltPrepMode(StrEnum):
    auto = "auto"
    gguf = "gguf"
    config_only = "config-only"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)


def write_basalt_config(
    out: Path,
    pack_path: Path,
    *,
    alias: str,
    ctx: int = 32768,
    kv: str = "int8",
    max_running: int = 4,
    gpu: int = 0,
    host: str = "127.0.0.1",
    port: int = 8095,
    vision: str = "off",
    ple_io: str = "direct",
    spec: int = 0,
    drafter: str = "mtp",
    vram_reserve_mib: int = 512,
    teacher_pack: Path | None = None,
    teacher_alias: str = "gemma-4-31b-it",
    teacher_ctx: int = 32768,
    teacher_kv: str = "fp8",
) -> Path:
    """Write a deterministic Basalt v2 JSON config (single student model or unified student+teacher router)."""
    s = RefinedMLSettings()
    out_path = s.resolve(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    student_entry: dict[str, Any] = {
        "alias": alias,
        "model": str(s.resolve(pack_path)),
        "gpu": str(gpu),
        "kv": kv,
        "max-context": int(ctx),
        "max-running": int(max_running),
        "vision": vision,
        "ple-io": ple_io,
        "spec": int(spec),
    }
    if spec > 0:
        student_entry["drafter"] = drafter

    models: list[dict[str, Any]] = [student_entry]
    if teacher_pack is not None:
        models.append(
            {
                "alias": teacher_alias,
                "model": str(s.resolve(teacher_pack)),
                "gpu": str(gpu),
                "kv": teacher_kv,
                "max-context": int(teacher_ctx),
                "max-running": 4,
                "vision": "off",
                "reasoning-effort": "none",
            }
        )

    cfg: dict[str, Any] = {
        "version": 2,
        "engine": {"vram-reserve-mib": int(vram_reserve_mib)},
        "models": models,
        "server": {"host": host, "port": int(port)},
    }
    out_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    typer.echo(
        f"Wrote Basalt v2 config: {out_path} (alias={alias}, ctx={ctx}, kv={kv}, max_running={max_running}, port={port})"
    )
    return out_path


@app.command()
def prepare(
    tag: Annotated[str, typer.Option("--tag", help="Evaluation tag (e.g. r2a0, r2b0).")],
    mode: Annotated[BasaltPrepMode, typer.Option("--mode")] = BasaltPrepMode.auto,
    lora: Annotated[Path | None, typer.Option("--lora", help="LoRA adapter dir (required in gguf mode).")] = None,
    pack: Annotated[Path | None, typer.Option("--pack", help="Prebuilt .basalt pack (for config-only mode).")] = None,
    base_pack: Annotated[Path | None, typer.Option("--base-pack", help="Base Qwen4 .basalt pack for --sections-from.")] = None,
    convert_py: Annotated[Path | None, typer.Option("--convert-py", help="Basalt v0.7.3 tools/convert/convert.py path.")] = None,
    weights: Annotated[Path | None, typer.Option("--weights", help="Base HF Qwen4 weights dir.")] = None,
    src_trunk: Annotated[Path | None, typer.Option("--src-trunk", help="Base stock GGUF trunk for gguf route.")] = None,
    suffix: Annotated[str, typer.Option("--suffix", help="Config suffix (e.g. '' or '-spark').")] = "",
    alias: Annotated[str | None, typer.Option("--alias", help="OpenAI model alias (default STUDENT_MODEL).")] = None,
    ctx: Annotated[int, typer.Option("--ctx", min=1024)] = 32768,
    extra_ctx: Annotated[list[int] | None, typer.Option("--extra-ctx", help="Additional context configs (e.g. 98304).")] = None,
    kv: Annotated[str, typer.Option("--kv", help="Basalt KV cache precision (default int8).")] = "int8",
    max_running: Annotated[int, typer.Option("--max-running", min=1, max=64)] = 6,
    extra_max_running: Annotated[int, typer.Option("--extra-max-running", min=1, max=64)] = 2,
    gpu: Annotated[int | None, typer.Option("--gpu", min=0)] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    spec: Annotated[int, typer.Option("--spec", min=0, help="Speculative draft tokens (0 disables for strict eval).")] = 0,
    with_teacher: Annotated[bool, typer.Option("--with-teacher", help="Include Gemma-4 teacher in same Basalt router config.")] = False,
    sync_lora_from_env: Annotated[str, typer.Option("--sync-lora-from-env")] = "",
    remote_workdir: Annotated[str, typer.Option("--remote-workdir")] = "~/Workspace/src/github.com/cometkim/qwen4-refinedml",
    force: Annotated[bool, typer.Option("--force")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Deterministically build a `.basalt` pack (if needed) and emit Basalt v2 server JSON config(s)."""
    s = RefinedMLSettings()
    eff_mode = mode
    if eff_mode == BasaltPrepMode.auto:
        eff_mode = BasaltPrepMode.config_only if pack is not None and lora is None else BasaltPrepMode.gguf

    eff_gpu = gpu if gpu is not None else s.basalt_gpu
    eff_port = port if port is not None else s.basalt_student_port
    eff_alias = alias or s.student_model
    engines_dir = s.resolve(Path("runs/engines"))
    out_pack = s.resolve(pack) if pack is not None else (engines_dir / f"qwen4-{tag}.basalt")
    cfg_primary = engines_dir / f"basalt-{tag}{suffix}.json"
    extra_cfgs = [(c, engines_dir / f"basalt-{tag}{suffix}-{_ctx_label(c)}.json") for c in (extra_ctx or [])]
    teacher_pack = s.resolve(s.basalt_teacher_pack) if (with_teacher and s.basalt_teacher_pack) else None

    if eff_mode == BasaltPrepMode.gguf:
        if lora is None:
            typer.echo("[prepare-basalt] --lora is required in gguf mode.", err=True)
            raise typer.Exit(code=1)
        lora_dir = s.resolve(lora)
        weights_dir = s.resolve(weights or s.base_model_dir)
        raw_trunk = src_trunk or (Path(s.strata_base_gguf) if s.strata_base_gguf else None)
        raw_base = base_pack or (Path(s.basalt_base_pack) if s.basalt_base_pack else None)
        raw_conv = convert_py or (Path(s.basalt_convert_py) if s.basalt_convert_py else None)
        trunk_src = s.resolve(raw_trunk) if raw_trunk else None
        base_pack_path = s.resolve(raw_base) if raw_base else None
        conv_path = s.resolve(raw_conv) if raw_conv else None
        out_trunk = engines_dir / f"trunk40-UD-Q4_K_XL.{tag}.gguf"

        if sync_lora_from_env and not (lora_dir / "adapter_model.safetensors").is_file():
            peer = os.environ.get(sync_lora_from_env, "").strip()
            if not peer:
                typer.echo(f"[prepare-basalt] Peer env {sync_lora_from_env!r} unset.", err=True)
                raise typer.Exit(code=1)
            rel_posix = str(lora).replace("\\", "/").lstrip("./")
            remote_spec = f"{peer}:{remote_workdir.rstrip('/')}/{rel_posix}"
            scp_bin = resolve_scp_bin()
            typer.echo(f"[prepare-basalt] Syncing LoRA via {scp_bin}: {remote_spec} -> {lora_dir}")
            if not dry_run:
                lora_dir.parent.mkdir(parents=True, exist_ok=True)
                rc = subprocess.run([scp_bin, "-r", remote_spec, str(lora_dir.parent)]).returncode
                if rc != 0:
                    raise typer.Exit(code=rc)

        typer.echo(f"[prepare-basalt] mode=gguf tag={tag} kv={kv}")
        typer.echo(f"  lora        : {lora_dir}")
        typer.echo(f"  src_trunk   : {trunk_src or 'MISSING'}")
        typer.echo(f"  base_pack   : {base_pack_path or 'MISSING'}")
        typer.echo(f"  convert.py  : {conv_path or 'MISSING'}")
        typer.echo(f"  out_pack    : {out_pack}")
        typer.echo(f"  configs     : {cfg_primary.name}" + ("" if not extra_cfgs else ", " + ", ".join(p.name for _, p in extra_cfgs)))

        if dry_run:
            missing = []
            if not weights_dir.is_dir():
                missing.append(f"weights={weights_dir}")
            if trunk_src is None or not trunk_src.is_file():
                missing.append(f"src_trunk={trunk_src}")
            if base_pack_path is None or not base_pack_path.is_file():
                missing.append(f"base_pack={base_pack_path}")
            if conv_path is None or not conv_path.is_file():
                missing.append(f"convert.py={conv_path}")
            if missing:
                typer.echo(f"[prepare-basalt] DRY-RUN WARNING — missing prerequisites: {', '.join(missing)}", err=True)
                raise typer.Exit(code=1)
            typer.echo("[prepare-basalt] DRY-RUN OK — all Basalt pack prerequisites resolved.")
            return

        if trunk_src is None or not trunk_src.is_file() or base_pack_path is None or not base_pack_path.is_file() or conv_path is None or not conv_path.is_file():
            typer.echo("[prepare-basalt] Missing src_trunk, BASALT_BASE_PACK, or BASALT_CONVERT_PY.", err=True)
            raise typer.Exit(code=1)

        adapter_sha = _sha256_file(lora_dir / "adapter_model.safetensors")
        stamp_path = out_pack.with_suffix(".stamp.json")
        want_stamp = {
            "tag": tag,
            "adapter_sha256": adapter_sha,
            "src_trunk_size": trunk_src.stat().st_size,
            "base_pack_name": base_pack_path.name,
        }
        cached = False
        if not force and stamp_path.is_file() and out_pack.is_file():
            try:
                cached = json.loads(stamp_path.read_text(encoding="utf-8")) == want_stamp
            except Exception:
                cached = False

        if cached:
            typer.echo(f"[prepare-basalt] Stamp match ({adapter_sha[:12]}): reusing {out_pack.name}.")
        else:
            merge_script = Path(__file__).resolve().parents[1] / "strata" / "merge_peft_gguf.py"
            typer.echo(f"[prepare-basalt] Step 1/3: Merging PEFT + Router LoRA -> {out_trunk.name}")
            rc = subprocess.run(
                [
                    sys.executable,
                    str(merge_script),
                    "--lora",
                    str(lora_dir),
                    "--weights",
                    str(weights_dir),
                    "--src-trunk",
                    str(trunk_src),
                    "--out-trunk",
                    str(out_trunk),
                ]
            ).returncode
            if rc != 0:
                raise typer.Exit(code=rc)

            typer.echo(f"[prepare-basalt] Step 2/3: Converting merged GGUF -> {out_pack.name}")
            rc = subprocess.run(
                [
                    sys.executable,
                    str(conv_path),
                    "--gguf",
                    str(out_trunk),
                    "--compat-bf16",
                    "--sections-from",
                    str(base_pack_path),
                    "--name",
                    f"Qwen4-35B-A3B-RefinedML {tag}",
                    "--out",
                    str(out_pack),
                    "--force",
                ]
            ).returncode
            if rc != 0:
                raise typer.Exit(code=rc)
            stamp_path.write_text(json.dumps(want_stamp, indent=2) + "\n", encoding="utf-8")
    else:
        typer.echo(f"[prepare-basalt] mode=config-only tag={tag} pack={out_pack}")
        if dry_run:
            if not out_pack.is_file():
                typer.echo(f"[prepare-basalt] DRY-RUN WARNING — missing pack: {out_pack}", err=True)
                raise typer.Exit(code=1)
            typer.echo("[prepare-basalt] DRY-RUN OK.")
            return

    typer.echo("[prepare-basalt] Writing deterministic Basalt v2 JSON config(s)...")
    write_basalt_config(
        out=cfg_primary,
        pack_path=out_pack,
        alias=eff_alias,
        ctx=ctx,
        kv=kv,
        max_running=max_running,
        gpu=eff_gpu,
        host=host,
        port=eff_port,
        spec=spec,
        teacher_pack=teacher_pack,
    )
    for c_val, c_path in extra_cfgs:
        write_basalt_config(
            out=c_path,
            pack_path=out_pack,
            alias=eff_alias,
            ctx=c_val,
            kv=kv,
            max_running=extra_max_running,
            gpu=eff_gpu,
            host=host,
            port=eff_port,
            spec=spec,
            teacher_pack=teacher_pack,
        )
    typer.echo(f"[prepare-basalt] Ready for `{tag}`.")


if __name__ == "__main__":
    app()
