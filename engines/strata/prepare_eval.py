"""Deterministic, idempotent Strata eval preparation: sync LoRA -> merge GGUF -> iq_pack -> write configs.

Solves all path-resolution and missing-pack/config gaps in unattended multi-node DAG runs:
  1. Resolves ALL paths (`runs/...`) through `RefinedMLSettings.resolve()` (`$REFINEDML_DATA_DIR`-consistent).
  2. Optionally pulls a missing ~25 MB LoRA adapter directory from a training peer via native OpenSSH `scp`
     (`--sync-lora-from-env SPARK_SSH_HOST`) instead of copying a 24 GB merged GGUF over LAN.
  3. Runs `merge_peft_gguf.py` (exact 16x2 DeltaNet `ssm_out` permutation + lossless F32 `ffn_gate_inp`).
  4. Runs Strata's `iq_pack.py --compat-bf16` into `runs/engines/pack-<tag>` so `r2`'s `mlp.gate` Router LoRA
     (`ffn_gate_inp.weight`) is freshly materialized inside `dense.bin` (required for Router LoRA to take effect!).
  5. Writes deterministic `--kv int8` Strata server JSON config(s) (`strata-<tag><suffix>.json` and optional
     `strata-<tag><suffix>-96k.json` via `--extra-ctx 98304`) with SHA-256 stamp caching.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_gguf_cfg import DraftingMode, write_strata_config

from refinedml.dashboard import resolve_scp_bin
from refinedml.models.settings import RefinedMLSettings

app = typer.Typer(add_completion=False, help="Deterministic Strata merge + pack + config preparation for eval tags.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_iq_pack(settings: RefinedMLSettings) -> Path | None:
    """Locate Strata's `tools/iq_pack.py` on Windows or Linux automatically."""
    if settings.strata_iq_pack:
        p = settings.resolve(settings.strata_iq_pack)
        if p.is_file():
            return p

    roots: list[Path] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            roots.append(Path(local_app) / "Strata")
    else:
        roots.append(Path.home() / ".local" / "share" / "strata")
    if settings.strata_bin:
        bin_path = Path(settings.strata_bin)
        if bin_path.is_absolute():
            roots.extend(list(bin_path.parents)[:4])

    candidates: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for pat in ("components/control/*/tools/iq_pack.py", "terminal/*/tools/iq_pack.py"):
            candidates.extend(p for p in root.glob(pat) if p.is_file())
    if not candidates:
        return None
    # Prefer newest control component version (lexicographic sort on versioned path)
    candidates.sort(key=lambda p: ("components" in p.parts, str(p)), reverse=True)
    return candidates[0]


def discover_expert_profile(settings: RefinedMLSettings, src_trunk: Path) -> Path | None:
    """Locate `expert-profile-40x256.bin` from settings, trunk dir, or Strata data dir."""
    if settings.strata_expert_profile:
        p = settings.resolve(settings.strata_expert_profile)
        if p.is_file():
            return p
    cands = [
        src_trunk.parent / "expert-profile-40x256.bin",
        Path.home() / ".local" / "share" / "strata" / "Strata-data" / "models" / "qwen4-35b-a3b" / "expert-profile-40x256.bin",
    ]
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            cands.append(Path(local_app) / "Strata" / "Strata-data" / "models" / "qwen4-35b-a3b" / "expert-profile-40x256.bin")
    for c in cands:
        if c.is_file():
            return c
    return None


def sync_lora_from_peer(
    lora_dir: Path,
    lora_rel: str,
    ssh_host_env: str,
    remote_workdir: str,
    *,
    dry_run: bool = False,
) -> bool:
    """Pull missing LoRA adapter directory (~25 MB) from peer node via native OpenSSH scp."""
    adapter_file = lora_dir / "adapter_model.safetensors"
    if adapter_file.is_file():
        return False
    host = os.environ.get(ssh_host_env, "").strip()
    if not host:
        raise FileNotFoundError(
            f"Adapter missing locally at {lora_dir} and peer env var {ssh_host_env!r} is not set."
        )
    rel_posix = lora_rel.replace("\\", "/").lstrip("./")
    remote_spec = f"{host}:{remote_workdir.rstrip('/')}/{rel_posix}"
    scp_bin = resolve_scp_bin()
    typer.echo(f"[prepare-strata] Syncing missing LoRA adapter via {scp_bin}: {remote_spec} -> {lora_dir}")
    if dry_run:
        return True
    lora_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([scp_bin, "-r", remote_spec, str(lora_dir.parent)])
    if proc.returncode != 0 or not adapter_file.is_file():
        raise RuntimeError(f"Failed to pull LoRA adapter from {remote_spec} (exit={proc.returncode}).")
    return True


def _ctx_label(ctx: int) -> str:
    if ctx % 1024 == 0:
        return f"{ctx // 1024}k"
    return str(ctx)


@app.command()
def prepare(
    tag: Annotated[str, typer.Option("--tag", help="Evaluation tag (e.g. r2a0, r2b0).")],
    lora: Annotated[Path, typer.Option("--lora", help="LoRA adapter directory (runs/train/<run>/final).")],
    weights: Annotated[Path | None, typer.Option("--weights", help="Base HF Qwen4 weights dir.")] = None,
    src_trunk: Annotated[Path | None, typer.Option("--src-trunk", help="Base stock GGUF trunk path.")] = None,
    suffix: Annotated[str, typer.Option("--suffix", help="Config suffix (e.g. '' on 5090, '-q4' on Spark).")] = "",
    ctx: Annotated[int, typer.Option("--ctx", min=1024, help="Primary evaluation context size.")] = 32768,
    extra_ctx: Annotated[
        list[int] | None,
        typer.Option("--extra-ctx", help="Additional context configs to generate (e.g. --extra-ctx 98304 -> -96k.json)."),
    ] = None,
    kv: Annotated[str, typer.Option("--kv", help="KV cache format (default int8 = K8V8).")] = "int8",
    host: Annotated[str | None, typer.Option("--host", help="Server bind host override.")] = None,
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    gpu: Annotated[int | None, typer.Option("--gpu", min=0)] = None,
    no_vision: Annotated[bool, typer.Option("--no-vision/--vision")] = True,
    sync_lora_from_env: Annotated[
        str, typer.Option("--sync-lora-from-env", help="Env var naming peer SSH host if LoRA is not local.")
    ] = "",
    remote_workdir: Annotated[
        str, typer.Option("--remote-workdir", help="Peer repo path used with --sync-lora-from-env.")
    ] = "~/Workspace/src/github.com/cometkim/qwen4-refinedml",
    records: Annotated[Path | None, typer.Option("--records", help="Optional merge records JSON path.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Force re-merge and re-pack even if stamp matches.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Verify paths and print actions without writing.")] = False,
) -> None:
    """Merge PEFT/Router LoRA -> build Strata pack (`dense.bin`) -> write deterministic `--kv int8` configs."""
    s = RefinedMLSettings()
    lora_dir = s.resolve(lora)
    weights_dir = s.resolve(weights or s.base_model_dir)
    raw_trunk = src_trunk or (Path(s.strata_base_gguf) if s.strata_base_gguf else None)
    if raw_trunk is None:
        typer.echo("[prepare-strata] Missing --src-trunk and STRATA_BASE_GGUF is empty in .env.", err=True)
        raise typer.Exit(code=1)
    trunk_src = s.resolve(raw_trunk)

    if sync_lora_from_env:
        sync_lora_from_peer(lora_dir, str(lora), sync_lora_from_env, remote_workdir, dry_run=dry_run)

    iq_pack = discover_iq_pack(s)
    expert_profile = discover_expert_profile(s, trunk_src)
    engines_dir = s.resolve(Path("runs/engines"))
    out_trunk = engines_dir / f"trunk40-UD-Q4_K_XL.{tag}.gguf"
    pack_dir = engines_dir / f"pack-{tag}{suffix}"
    cfg_primary = engines_dir / f"strata-{tag}{suffix}.json"
    rec_path = s.resolve(records) if records else (lora_dir.parent / f"merge-q4-{tag}.json")

    extra_list = list(extra_ctx or [])
    extra_cfgs = [(c, engines_dir / f"strata-{tag}{suffix}-{_ctx_label(c)}.json") for c in extra_list]

    typer.echo(f"[prepare-strata] tag={tag} suffix={suffix!r} kv={kv}")
    typer.echo(f"  lora           : {lora_dir} ({'OK' if (lora_dir / 'adapter_model.safetensors').is_file() else 'PENDING/MISSING'})")
    typer.echo(f"  weights        : {weights_dir} ({'OK' if weights_dir.is_dir() else 'MISSING'})")
    typer.echo(f"  src_trunk      : {trunk_src} ({'OK' if trunk_src.is_file() else 'MISSING'})")
    typer.echo(f"  out_trunk      : {out_trunk}")
    typer.echo(f"  iq_pack.py     : {iq_pack or 'MISSING'}")
    typer.echo(f"  expert_profile : {expert_profile or 'none'}")
    typer.echo(f"  pack_dir       : {pack_dir}")
    typer.echo(f"  configs        : {cfg_primary.name}" + ("" if not extra_cfgs else ", " + ", ".join(p.name for _, p in extra_cfgs)))

    if dry_run:
        missing = []
        if not weights_dir.is_dir():
            missing.append(f"weights={weights_dir}")
        if not trunk_src.is_file():
            missing.append(f"src_trunk={trunk_src}")
        if iq_pack is None:
            missing.append("iq_pack.py")
        if missing:
            typer.echo(f"[prepare-strata] DRY-RUN WARNING — missing prerequisites: {', '.join(missing)}", err=True)
            raise typer.Exit(code=1)
        typer.echo("[prepare-strata] DRY-RUN OK — all prerequisites resolved cleanly.")
        return

    if not (lora_dir / "adapter_model.safetensors").is_file():
        typer.echo(f"[prepare-strata] Missing adapter_model.safetensors in {lora_dir}", err=True)
        raise typer.Exit(code=1)
    if not weights_dir.is_dir() or not trunk_src.is_file():
        typer.echo("[prepare-strata] Missing base weights dir or src_trunk GGUF.", err=True)
        raise typer.Exit(code=1)
    if iq_pack is None:
        typer.echo("[prepare-strata] Could not locate Strata iq_pack.py (set STRATA_IQ_PACK in .env).", err=True)
        raise typer.Exit(code=1)

    adapter_sha = _sha256_file(lora_dir / "adapter_model.safetensors")
    stamp_path = pack_dir / ".prepare_stamp.json"
    want_stamp = {
        "tag": tag,
        "adapter_sha256": adapter_sha,
        "src_trunk_size": trunk_src.stat().st_size,
        "src_trunk_name": trunk_src.name,
    }
    cached = False
    if not force and stamp_path.is_file() and out_trunk.is_file() and (pack_dir / "native_experts.txt").is_file():
        try:
            cached = json.loads(stamp_path.read_text(encoding="utf-8")) == want_stamp
        except Exception:
            cached = False

    if cached:
        typer.echo(f"[prepare-strata] Stamp match ({adapter_sha[:12]}): reusing merged trunk & pack.")
    else:
        merge_script = Path(__file__).resolve().parent / "merge_peft_gguf.py"
        typer.echo(f"[prepare-strata] Step 1/3: Merging PEFT + Router LoRA -> {out_trunk.name}")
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
                "--records",
                str(rec_path),
            ]
        ).returncode
        if rc != 0:
            raise typer.Exit(code=rc)

        typer.echo(f"[prepare-strata] Step 2/3: Building Strata pack (dense.bin + Router BF16) -> {pack_dir}")
        pack_dir.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(
            [
                sys.executable,
                str(iq_pack),
                "--gguf",
                str(out_trunk),
                "--out",
                str(pack_dir),
                "--compat-bf16",
            ]
        ).returncode
        if rc != 0:
            raise typer.Exit(code=rc)
        stamp_path.write_text(json.dumps(want_stamp, indent=2) + "\n", encoding="utf-8")

    typer.echo("[prepare-strata] Step 3/3: Writing deterministic Strata JSON config(s)...")
    write_strata_config(
        out=cfg_primary,
        trunk=out_trunk,
        pack=pack_dir,
        ctx=ctx,
        kv=kv,
        host=host,
        port=port,
        gpu=gpu,
        no_vision=no_vision,
        drafting=DraftingMode.off,
        expert_profile=expert_profile,
        conversation_cache_mib=0,
    )
    for c_val, c_path in extra_cfgs:
        write_strata_config(
            out=c_path,
            trunk=out_trunk,
            pack=pack_dir,
            ctx=c_val,
            kv=kv,
            host=host,
            port=port,
            gpu=gpu,
            no_vision=no_vision,
            drafting=DraftingMode.off,
            expert_profile=expert_profile,
            conversation_cache_mib=0,
        )
    typer.echo(f"[prepare-strata] Ready for `{tag}`.")


if __name__ == "__main__":
    app()
