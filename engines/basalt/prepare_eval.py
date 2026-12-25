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

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.dashboard import _read_dotenv_var, resolve_scp_bin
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


@contextlib.contextmanager
def _pack_lock(lock_path: Path, timeout_s: float = 900.0):
    """Cross-platform lockfile so two GPUs on one host safely share one `.basalt` pack build."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                typer.echo(f"[prepare-basalt] Timed out waiting for lock {lock_path}", err=True)
                raise typer.Exit(code=1) from None
            time.sleep(1.0)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock_path.unlink(missing_ok=True)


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
    reasoning_effort: str | None = None,
    ple_io: str | None = "direct",
    spec: int = 0,
    drafter: str | None = "mtp",
    vram_reserve_mib: int = 512,
    ram_reserve_mib: int | None = None,
    teacher_pack: Path | None = None,
    teacher_alias: str = "gemma-4-31b-it",
    teacher_ctx: int = 32768,
    teacher_kv: str = "fp8",
    fit_max_tokens: bool = True,
) -> Path:
    """Write a deterministic Basalt v2 JSON config (single student model or unified student+teacher router)."""
    s = RefinedMLSettings()
    out_path = s.resolve(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine: dict[str, Any] = {"vram-reserve-mib": int(vram_reserve_mib)}
    if ram_reserve_mib is not None:
        engine["ram-reserve-mib"] = int(ram_reserve_mib)
    if fit_max_tokens:
        # Basalt never truncates: a request whose prompt + max_tokens overruns the window is refused with HTTP 400.
        # Shorten max_tokens to the room left instead, so a long-reasoning turn on a near-window prompt still runs.
        engine["fit-max-tokens"] = True
    student_entry: dict[str, Any] = {
        "alias": alias,
        "model": str(s.resolve(pack_path)),
        "gpu": str(gpu),
        "kv": kv,
        "max-context": int(ctx),
        "max-running": int(max_running),
        "vision": vision,
    }
    if int(spec) > 0 or not reasoning_effort:
        student_entry["spec"] = int(spec)
    if reasoning_effort and reasoning_effort.strip():
        student_entry["reasoning-effort"] = reasoning_effort.strip()
    if ple_io and ple_io.strip().lower() not in ("none", "auto", "off"):
        student_entry["ple-io"] = ple_io.strip()
    if spec > 0 and drafter and drafter.strip().lower() not in ("none", "auto"):
        student_entry["drafter"] = drafter.strip()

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
        "engine": engine,
        "models": models,
        "server": {"host": host, "port": int(port)},
    }
    out_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    typer.echo(
        f"Wrote Basalt v2 config: {out_path} (alias={alias}, ctx={ctx}, kv={kv}, max_running={max_running}, port={port})"
    )
    return out_path


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a zero-copy hardlink (or symlink fallback) for unchanged GGUF shard-2 PLE files."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return
    except OSError:
        import shutil

        shutil.copyfile(src, dst)


def _find_shard2(shard1: Path, settings: RefinedMLSettings) -> Path | None:
    """Locate sibling `-00002-of-00002.gguf` PLE shard for a 2-shard Unsloth GGUF."""
    name = shard1.name
    if "-00001-of-" in name:
        cand = shard1.with_name(name.replace("-00001-of-", "-00002-of-"))
        if cand.is_file():
            return cand
    if settings.strata_ple_gguf:
        cand2 = settings.resolve(settings.strata_ple_gguf)
        if cand2.is_file():
            return cand2
    return None


@app.command()
def prepare(
    tag: Annotated[str, typer.Option("--tag", help="Evaluation tag (e.g. r2a0, r2b0).")],
    mode: Annotated[BasaltPrepMode, typer.Option("--mode")] = BasaltPrepMode.auto,
    lora: Annotated[Path | None, typer.Option("--lora", help="LoRA adapter dir (omit for unmodified stock GGUF).")] = None,
    pack: Annotated[Path | None, typer.Option("--pack", help="Prebuilt .basalt pack (for config-only mode).")] = None,
    base_pack: Annotated[Path | None, typer.Option("--base-pack", help="Optional base .basalt pack for --sections-from (drafter/vision).")] = None,
    dflash2_dir: Annotated[Path | None, typer.Option("--dflash2-dir", help="Optional DFlash 2 drafter dir to embed into .basalt pack.")] = None,
    convert_py: Annotated[Path | None, typer.Option("--convert-py", help="Basalt v0.7.3 tools/convert/convert.py path.")] = None,
    weights: Annotated[Path | None, typer.Option("--weights", help="Base HF Qwen4 weights dir.")] = None,
    src_trunk: Annotated[Path | None, typer.Option("--src-trunk", help="Base 2-shard GGUF (`*-00001-of-00002.gguf`).")] = None,
    static_edit: Annotated[Path | None, typer.Option("--static-edit", help="JSON of static weight edits (head scaling, router row scaling) baked into the pack with the LoRA (against the base checkpoint's matrix, the adapter's change on top); see merge_peft_gguf.py --edit.")] = None,
    suffix: Annotated[str, typer.Option("--suffix", help="Config suffix (e.g. '' or '-spark').")] = "",
    alias: Annotated[str | None, typer.Option("--alias", help="OpenAI model alias (default STUDENT_MODEL).")] = None,
    ctx: Annotated[int, typer.Option("--ctx", min=1024)] = 32768,
    extra_ctx: Annotated[list[int] | None, typer.Option("--extra-ctx", help="Additional context configs (e.g. 98304).")] = None,
    kv: Annotated[str, typer.Option("--kv", help="Basalt KV cache precision (default int8).")] = "int8",
    max_running: Annotated[int, typer.Option("--max-running", min=1, max=64)] = 12,
    extra_max_running: Annotated[int, typer.Option("--extra-max-running", min=1, max=64)] = 2,
    vram_reserve_mib: Annotated[int, typer.Option("--vram-reserve-mib", min=0, help="GPU memory reserve MiB (0-512 discrete/eGPU; 4096+ UMA/shared GPU).")] = 512,
    ram_reserve_mib: Annotated[int | None, typer.Option("--ram-reserve-mib", min=0, help="Optional host RAM reserve MiB for Basalt engine.")] = None,
    gpu: Annotated[int | None, typer.Option("--gpu", min=0)] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    ple_io: Annotated[str, typer.Option("--ple-io", help="PLE I/O mode (`direct`, or `none` to omit for non-PLE models).")] = "direct",
    vision: Annotated[str, typer.Option("--vision", help="Basalt vision mode (`off` or `dynamic`).")] = "off",
    reasoning_effort: Annotated[str | None, typer.Option("--reasoning-effort", help="Optional fixed model reasoning-effort (e.g. `none` for Gemma-4 judge).")] = None,
    spec: Annotated[int, typer.Option("--spec", min=0, help="Speculative draft window (0=off for max batch throughput; 8=DFlash 2; 16=native).")] = 0,
    drafter: Annotated[str, typer.Option("--drafter", help="Drafter type when --spec > 0 (`dflash2`, `mtp`, or `auto`/`none` to use pack default).")] = "dflash2",
    with_teacher: Annotated[bool, typer.Option("--with-teacher", help="Include Gemma-4 teacher in same Basalt router config.")] = False,
    keep_gguf: Annotated[bool, typer.Option("--keep-gguf", help="Keep intermediate merged shard-1 GGUF after .basalt conversion.")] = False,
    sync_lora_from_env: Annotated[str, typer.Option("--sync-lora-from-env")] = "",
    remote_workdir: Annotated[str, typer.Option("--remote-workdir")] = "~/Workspace/src/github.com/cometkim/qwen4-refinedml",
    serve: Annotated[bool, typer.Option("--serve", help="Ensure Basalt server is running with the primary generated config.")] = False,
    pid_file: Annotated[Path | None, typer.Option("--pid-file", help="Optional PID file path when --serve is set.")] = None,
    log_file: Annotated[Path | None, typer.Option("--log-file", help="Optional log file path when --serve is set.")] = None,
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
    if pack is not None:
        out_pack = s.resolve(pack)
        if not out_pack.is_file() and not pack.is_absolute():
            basalt_cand = Path(s.basalt_dir).expanduser().resolve() / pack
            if basalt_cand.is_file():
                out_pack = basalt_cand
    else:
        out_pack = engines_dir / f"qwen4-{tag}.basalt"
    cfg_primary = engines_dir / f"basalt-{tag}{suffix}.json"
    extra_cfgs = [(c, engines_dir / f"basalt-{tag}{suffix}-{_ctx_label(c)}.json") for c in (extra_ctx or [])]
    teacher_pack = s.resolve(s.basalt_teacher_pack) if (with_teacher and s.basalt_teacher_pack) else None

    if eff_mode == BasaltPrepMode.gguf:
        lora_dir = s.resolve(lora) if lora is not None else None
        edit_path = s.resolve(static_edit) if static_edit is not None else None
        weights_dir = s.resolve(weights or s.base_model_dir)
        raw_trunk = src_trunk or (Path(s.basalt_src_gguf) if s.basalt_src_gguf else (Path(s.strata_base_gguf) if s.strata_base_gguf else None))
        raw_base = base_pack or (Path(s.basalt_base_pack) if s.basalt_base_pack else None)
        raw_df2 = dflash2_dir or (Path(s.basalt_dflash2_dir) if s.basalt_dflash2_dir else None)
        raw_conv = convert_py or (Path(s.basalt_convert_py) if s.basalt_convert_py else None)
        trunk_src = s.resolve(raw_trunk) if raw_trunk else None
        base_pack_path = s.resolve(raw_base) if raw_base else None
        df2_path = s.resolve(raw_df2) if raw_df2 else None
        if df2_path is not None and not (df2_path / "config.json").is_file():
            df2_path = None
        conv_path = s.resolve(raw_conv) if raw_conv else None
        shard2_src = _find_shard2(trunk_src, s) if trunk_src else None
        tmp_shard1 = engines_dir / f"qwen4-{tag}-00001-of-00002.gguf"
        tmp_shard2 = engines_dir / f"qwen4-{tag}-00002-of-00002.gguf"

        if lora_dir is not None and sync_lora_from_env and not (lora_dir / "adapter_model.safetensors").is_file():
            # The scheduler may run with a bare Windows process environment (its own settings were read
            # from .env by pydantic, not exported to os.environ). Fall back to the .env entry so the
            # detached multi-node DAG can still scp the LoRA from the peer host.
            peer = (os.environ.get(sync_lora_from_env, "").strip() or _read_dotenv_var(sync_lora_from_env))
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
        typer.echo(f"  lora        : {lora_dir or '(none — stock GGUF)'}")
        typer.echo(f"  static_edit : {edit_path or '(none)'}")
        typer.echo(f"  src_trunk   : {trunk_src or 'MISSING'} ({'OK' if trunk_src and trunk_src.is_file() else 'MISSING'})")
        typer.echo(f"  shard2_ple  : {shard2_src or 'none'}")
        typer.echo(f"  base_pack   : {base_pack_path or '(standalone --no-vision)'}")
        typer.echo(f"  dflash2     : {df2_path or '(none)'}")
        typer.echo(f"  convert.py  : {conv_path or 'MISSING'} ({'OK' if conv_path and conv_path.is_file() else 'MISSING'})")
        typer.echo(f"  out_pack    : {out_pack}")
        typer.echo(f"  configs     : {cfg_primary.name}" + ("" if not extra_cfgs else ", " + ", ".join(p.name for _, p in extra_cfgs)))

        if dry_run:
            missing = []
            if (lora_dir is not None or edit_path is not None) and not weights_dir.is_dir():
                missing.append(f"weights={weights_dir}")
            if edit_path is not None and not edit_path.is_file():
                missing.append(f"static_edit={edit_path}")
            if trunk_src is None or not trunk_src.is_file():
                missing.append(f"src_trunk={trunk_src}")
            if conv_path is None or not conv_path.is_file():
                missing.append(f"convert.py={conv_path}")
            if base_pack_path is not None and not base_pack_path.is_file():
                missing.append(f"base_pack={base_pack_path}")
            if missing:
                typer.echo(f"[prepare-basalt] DRY-RUN WARNING — missing prerequisites: {', '.join(missing)}", err=True)
                raise typer.Exit(code=1)
            typer.echo("[prepare-basalt] DRY-RUN OK — all Basalt pack prerequisites resolved cleanly.")
            return

        if trunk_src is None or not trunk_src.is_file() or conv_path is None or not conv_path.is_file():
            typer.echo("[prepare-basalt] Missing BASALT_SRC_GGUF or BASALT_CONVERT_PY.", err=True)
            raise typer.Exit(code=1)
        if lora_dir is not None and not (lora_dir / "adapter_model.safetensors").is_file():
            typer.echo(f"[prepare-basalt] Missing adapter_model.safetensors in {lora_dir}", err=True)
            raise typer.Exit(code=1)
        if edit_path is not None and not edit_path.is_file():
            typer.echo(f"[prepare-basalt] Missing static edit file {edit_path}", err=True)
            raise typer.Exit(code=1)

        conv_supports_drafter = (
            conv_path is not None
            and conv_path.is_file()
            and "--drafter" in conv_path.read_text(encoding="utf-8", errors="ignore")
        )
        adapter_sha = _sha256_file(lora_dir / "adapter_model.safetensors") if lora_dir is not None else "stock"
        stamp_path = out_pack.with_suffix(".stamp.json")
        want_stamp = {
            "tag": tag,
            "adapter_sha256": adapter_sha,
            "static_edit_sha256": _sha256_file(edit_path) if edit_path is not None else "",
            "src_trunk_size": trunk_src.stat().st_size,
            "src_trunk_name": trunk_src.name,
            "base_pack_name": base_pack_path.name if base_pack_path else "",
            "dflash2": df2_path.name if (df2_path and conv_supports_drafter) else "",
            "merge_base_source": "auto",
        }
        with _pack_lock(out_pack.with_suffix(".basalt.lock")):
            cached = False
            if not force and stamp_path.is_file() and out_pack.is_file():
                try:
                    cached = json.loads(stamp_path.read_text(encoding="utf-8")) == want_stamp
                except Exception:
                    cached = False

            if cached:
                typer.echo(f"[prepare-basalt] Stamp match ({adapter_sha[:12]}): reusing {out_pack.name}.")
            else:
                engines_dir.mkdir(parents=True, exist_ok=True)
                gguf_for_convert = trunk_src
                created_tmp = False
                if lora_dir is not None or edit_path is not None:
                    merge_script = Path(__file__).resolve().parents[1] / "strata" / "merge_peft_gguf.py"
                    typer.echo(
                        f"[prepare-basalt] Step 1/2: Merging {'PEFT + Router LoRA' if lora_dir is not None else 'stock GGUF'}"
                        f"{'+ static edit' if edit_path is not None else ''} -> {tmp_shard1.name}"
                    )
                    merge_cmd = [sys.executable, str(merge_script)]
                    merge_cmd += ["--lora", str(lora_dir)] if lora_dir is not None else []
                    merge_cmd += ["--edit", str(edit_path)] if edit_path is not None else []
                    merge_cmd += [
                        "--weights",
                        str(weights_dir),
                        "--src-trunk",
                        str(trunk_src),
                        "--out-trunk",
                        str(tmp_shard1),
                        "--records",
                        str((lora_dir.parent if lora_dir is not None else engines_dir) / f"merge-basalt-{tag}.json"),
                    ]
                    rc = subprocess.run(merge_cmd).returncode
                    if rc != 0:
                        raise typer.Exit(code=rc)
                    if shard2_src is not None:
                        _link_or_copy(shard2_src, tmp_shard2)
                    gguf_for_convert = tmp_shard1
                    created_tmp = True

                conv_cmd = [
                    sys.executable,
                    str(conv_path),
                    "--gguf",
                    str(gguf_for_convert),
                    "--compat-bf16",
                    "--name",
                    f"Qwen4-35B-A3B-RefinedML {tag}",
                    "--out",
                    str(out_pack),
                    "--force",
                ]
                if base_pack_path is not None and base_pack_path.is_file():
                    conv_cmd += ["--sections-from", str(base_pack_path)]
                else:
                    conv_cmd += ["--no-vision"]

                typer.echo(f"[prepare-basalt] Step 2/2: Converting GGUF -> {out_pack.name}")
                rc = subprocess.run(conv_cmd).returncode
                if created_tmp and not keep_gguf:
                    tmp_shard1.unlink(missing_ok=True)
                    tmp_shard2.unlink(missing_ok=True)
                if rc != 0:
                    raise typer.Exit(code=rc)
                if df2_path is not None and base_pack_path is None:
                    if not conv_supports_drafter:
                        typer.echo(
                            f"[prepare-basalt] convert.py does not expose --drafter (Basalt v0.10+); "
                            f"keeping standalone v2 pack {out_pack.name}."
                        )
                    else:
                        import shutil

                        undo_dir = engines_dir / f"_undo-{tag}"
                        if undo_dir.exists():
                            shutil.rmtree(undo_dir, ignore_errors=True)
                        typer.echo(f"[prepare-basalt] Attaching DFlash 2 drafter -> {out_pack.name}")
                        rc = subprocess.run(
                            [
                                sys.executable,
                                str(conv_path),
                                "--drafter",
                                str(df2_path),
                                "--into",
                                str(out_pack),
                                "--undo-dir",
                                str(undo_dir),
                            ]
                        ).returncode
                        shutil.rmtree(undo_dir, ignore_errors=True)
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
        vision=vision,
        reasoning_effort=reasoning_effort,
        ple_io=ple_io,
        spec=spec,
        drafter=drafter,
        vram_reserve_mib=vram_reserve_mib,
        ram_reserve_mib=ram_reserve_mib,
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
            ple_io=ple_io,
            spec=spec,
            drafter=drafter,
            vram_reserve_mib=vram_reserve_mib,
            ram_reserve_mib=ram_reserve_mib,
            teacher_pack=teacher_pack,
        )
    typer.echo(f"[prepare-basalt] Ready for `{tag}`.")
    if serve:
        serve_script = Path(__file__).resolve().parent / "serve_basalt.py"
        serve_cmd = [sys.executable, str(serve_script), "ensure", "--config", str(cfg_primary)]
        if pid_file is not None:
            serve_cmd += ["--pid-file", str(pid_file)]
        if log_file is not None:
            serve_cmd += ["--log-file", str(log_file)]
        rc = subprocess.run(serve_cmd).returncode
        if rc != 0:
            raise typer.Exit(code=rc)


if __name__ == "__main__":
    app()
