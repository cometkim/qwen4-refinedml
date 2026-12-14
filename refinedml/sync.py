"""`refinedml-sync`: Typer + Pydantic checkpoint promotion, external-drive binary staging, SHA-256 verification, and dry-run HF sync."""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import typer

from refinedml.config import REPO_ROOT, RefinedMLSettings, load_typed_toml, resolve_path
from refinedml.models.config import SyncManifestConfig
from refinedml.models.manifest import (
    BaseCheckpointManifest,
    CheckpointEntry,
    FileDigest,
    GgufFileEntry,
    GgufLatestManifest,
    MergedBf16Record,
)

FORBIDDEN_NAMES = {".env", ".env.local", "id_rsa", "credentials.json"}
BINARY_WEIGHT_EXTS = {".safetensors", ".gguf", ".bin", ".pt", ".pth"}
CANONICAL_LORA_FILES = ("adapter_model.safetensors", "adapter_config.json", "trained_manifest.json")

_QUANT_RX = re.compile(r"(IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|BF16|F16)", re.IGNORECASE)

_QUANT_ORDER = (
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "Q2_K",
    "Q2_K_L",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_S",
    "IQ3_M",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "IQ4_XS",
    "IQ4_NL",
    "Q4_0",
    "Q4_K_S",
    "Q4_K_M",
    "Q4_K_L",
    "Q5_K_S",
    "Q5_K_M",
    "Q5_K_L",
    "Q6_K",
    "Q6_K_L",
    "Q8_0",
    "BF16",
    "F16",
)


class SyncTarget(StrEnum):
    base = "base"
    gguf = "gguf"
    model = "model"
    space = "space"
    all = "all"


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Promote versioned checkpoints (supporting external-drive weight staging) and sync `model/` & `space/` to HF Hub.",
)


def _display_path(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mirror_meta_to_weights(meta_root: Path, weights_root: Path) -> None:
    """Copy lightweight Git-tracked metadata (`README.md`, `*.md`, `*.json`, `*.sha256`) into external weights staging root."""
    if meta_root.resolve() == weights_root.resolve():
        return
    weights_root.mkdir(parents=True, exist_ok=True)
    for src in sorted(meta_root.rglob("*")):
        if not src.is_file() or src.name in FORBIDDEN_NAMES or ".git" in src.parts:
            continue
        if src.suffix.lower() in BINARY_WEIGHT_EXTS:
            continue
        rel = src.relative_to(meta_root)
        dst = weights_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_base_ledger(meta_root: Path, weights_root: Path, manifest: BaseCheckpointManifest) -> None:
    latest = manifest.latest
    md = [
        "# Experimental Checkpoint Archive (`checkpoints/`)",
        "",
        "- **Repository root**: latest merged **full BF16 `safetensors`** release (canonical filenames).",
        "- **`lora/`**: latest promoted **PEFT LoRA adapter** (`adapter_model.safetensors`, `adapter_config.json`).",
        "- **`checkpoints/<exp_name>/`**: permanent immutable archive of every promoted experimental LoRA checkpoint with verified SHA-256 checksums.",
        "",
        f"**Current Canonical Latest**: `{latest or 'none'}`",
        "",
        "| Status | Checkpoint | Promoted (UTC) | Adapter SHA-256 (prefix) | Size (MB) | Notes |",
        "|---|---|---|---|---:|---|",
    ]
    chk_lines: list[str] = []

    if manifest.merged_bf16:
        for fname, info in sorted(manifest.merged_bf16.files.items()):
            chk_lines.append(f"{info.sha256}  {fname}")

    if latest:
        for entry in manifest.checkpoints:
            if entry.name == latest:
                for fname, info in sorted(entry.files.items()):
                    if fname in CANONICAL_LORA_FILES:
                        chk_lines.append(f"{info.sha256}  lora/{fname}")

    for entry in reversed(manifest.checkpoints):
        status = "**LATEST**" if entry.name == latest else "archived"
        ad = entry.files.get("adapter_model.safetensors") or next(iter(entry.files.values()))
        md.append(
            f"| {status} | [`{entry.name}`](checkpoints/{entry.name}/) | {entry.promoted_at} | `{ad.sha256[:16]}` | {ad.bytes / (1024 * 1024):.2f} | {entry.notes} |"
        )
        for fname, info in sorted(entry.files.items()):
            chk_lines.append(f"{info.sha256}  checkpoints/{entry.name}/{fname}")

    md_text = "\n".join(md) + "\n"
    chk_text = "\n".join(chk_lines) + ("\n" if chk_lines else "")
    for root in dict.fromkeys((meta_root.resolve(), weights_root.resolve())):
        root.mkdir(parents=True, exist_ok=True)
        (root / "CHECKPOINTS.md").write_text(md_text, encoding="utf-8", newline="\n")
        (root / "checksums.sha256").write_text(chk_text, encoding="utf-8", newline="\n")


def promote_lora(
    meta_root: Path,
    adapter_dir: Path,
    name: str,
    notes: str = "",
    *,
    weights_root: Path | None = None,
) -> int:
    """Archive experimental LoRA into `weights_root/checkpoints/<name>/`, promote latest to `weights_root/lora/`, and update Git manifests in `meta_root`."""
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        typer.echo(f"[promote-lora] Missing adapter_model.safetensors in {adapter_dir}", err=True)
        return 1

    w_root = (weights_root or meta_root).resolve()
    m_root = meta_root.resolve()
    dest_dir = w_root / "checkpoints" / name
    lora_canonical = w_root / "lora"
    dest_dir.mkdir(parents=True, exist_ok=True)
    lora_canonical.mkdir(parents=True, exist_ok=True)

    files_info: dict[str, FileDigest] = {}
    local_chk: list[str] = []
    for src_file in sorted(adapter_dir.iterdir()):
        if not src_file.is_file() or src_file.name in FORBIDDEN_NAMES:
            continue
        dst_file = dest_dir / src_file.name
        if src_file.resolve() != dst_file.resolve():
            shutil.copy2(src_file, dst_file)
        digest = _sha256(dst_file)
        files_info[src_file.name] = FileDigest(sha256=digest, bytes=dst_file.stat().st_size)
        local_chk.append(f"{digest}  {src_file.name}")
        if src_file.name in CANONICAL_LORA_FILES:
            shutil.copy2(dst_file, lora_canonical / src_file.name)

    chk_text = "\n".join(local_chk) + "\n"
    (dest_dir / "CHECKSUMS.sha256").write_text(chk_text, encoding="utf-8", newline="\n")

    mf_path = m_root / "checkpoints" / "manifest.json"
    mf_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = (
        BaseCheckpointManifest.model_validate_json(mf_path.read_text(encoding="utf-8"))
        if mf_path.is_file()
        else BaseCheckpointManifest()
    )
    manifest.checkpoints = [c for c in manifest.checkpoints if c.name != name]
    manifest.checkpoints.append(
        CheckpointEntry(
            name=name,
            promoted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            notes=notes,
            files=files_info,
        )
    )
    manifest.latest = name
    mf_json = manifest.model_dump_json(indent=2) + "\n"
    mf_path.write_text(mf_json, encoding="utf-8", newline="\n")
    if w_root != m_root:
        (w_root / "checkpoints" / "manifest.json").write_text(mf_json, encoding="utf-8", newline="\n")
    _write_base_ledger(m_root, w_root, manifest)

    ad_sha = files_info["adapter_model.safetensors"].sha256
    typer.echo(
        f"[promote-lora] Weights -> {_display_path(dest_dir)} + {_display_path(lora_canonical)}/ | Meta -> {_display_path(m_root)} (sha256={ad_sha[:16]}...)"
    )
    return 0


def promote_base(
    meta_root: Path,
    merged_dir: Path,
    from_ckpt: str,
    *,
    weights_root: Path | None = None,
) -> int:
    """Stage canonical latest merged full BF16 weights at `weights_root` and update checksums/manifests in `meta_root`."""
    if not merged_dir.is_dir():
        typer.echo(f"[promote-base] Missing merged directory: {merged_dir}", err=True)
        return 1

    w_root = (weights_root or meta_root).resolve()
    m_root = meta_root.resolve()
    w_root.mkdir(parents=True, exist_ok=True)

    files_info: dict[str, FileDigest] = {}
    for src in sorted(merged_dir.iterdir()):
        if not src.is_file() or src.name in FORBIDDEN_NAMES or src.name == "README.md":
            continue
        dst = w_root / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        files_info[src.name] = FileDigest(sha256=_sha256(dst), bytes=dst.stat().st_size)

    mf_path = m_root / "checkpoints" / "manifest.json"
    mf_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = (
        BaseCheckpointManifest.model_validate_json(mf_path.read_text(encoding="utf-8"))
        if mf_path.is_file()
        else BaseCheckpointManifest(latest=from_ckpt)
    )
    manifest.merged_bf16 = MergedBf16Record(
        source_checkpoint=from_ckpt,
        updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        files=files_info,
    )
    mf_json = manifest.model_dump_json(indent=2) + "\n"
    mf_path.write_text(mf_json, encoding="utf-8", newline="\n")
    if w_root != m_root:
        (w_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (w_root / "checkpoints" / "manifest.json").write_text(mf_json, encoding="utf-8", newline="\n")
    _write_base_ledger(m_root, w_root, manifest)
    typer.echo(
        f"[promote-base] Registered {len(files_info)} merged BF16 file(s) in {_display_path(w_root)}/ (from={from_ckpt})"
    )
    return 0


def _infer_gguf_meta(filename: str) -> tuple[str, Literal["model", "mmproj", "mtp", "imatrix"]]:
    low = filename.lower()
    role: Literal["model", "mmproj", "mtp", "imatrix"] = "model"
    if "mmproj" in low:
        role = "mmproj"
    elif "mtp" in low:
        role = "mtp"
    elif "imatrix" in low:
        role = "imatrix"
    m = _QUANT_RX.search(filename)
    quant = m.group(1).upper() if m else ("IMATRIX" if role == "imatrix" else "UNKNOWN")
    return quant, role


def _quant_family(entry: GgufFileEntry) -> str:
    if entry.role != "model":
        return entry.role
    if entry.quant.startswith("IQ"):
        return "IQn"
    if entry.quant.startswith("Q"):
        return "Qn"
    if entry.quant in ("BF16", "F16"):
        return "Full"
    return "other"


def _quant_sort_key(item: tuple[str, GgufFileEntry]) -> tuple[int, int, str]:
    fname, entry = item
    role_rank = {"model": 0, "mmproj": 1, "mtp": 2, "imatrix": 3}[entry.role]
    q_rank = _QUANT_ORDER.index(entry.quant) if entry.quant in _QUANT_ORDER else len(_QUANT_ORDER)
    return (role_rank, q_rank, fname)


def _write_gguf_ledger(meta_root: Path, weights_root: Path, meta: GgufLatestManifest) -> None:
    ordered = sorted(meta.files.items(), key=_quant_sort_key)
    chk_text = "\n".join(f"{info.sha256}  {fname}" for fname, info in ordered) + ("\n" if ordered else "")

    md = [
        "# Latest GGUF Quantizations (Curated `2-bit` to `BF16`, `IQn`, `Qn` & Full)",
        "",
        f"- **Policy**: `{meta.policy}` (no historical `checkpoints/` archive)",
        f"- **Source Checkpoint**: `{meta.source_checkpoint or 'none'}`",
        f"- **Updated (UTC)**: `{meta.updated_at or 'n/a'}`",
        "",
        "| Family | Quant | Role | File | Size (GiB) | SHA-256 (prefix) |",
        "|---|---|---|---|---:|---|",
    ]
    for fname, info in ordered:
        md.append(
            f"| `{_quant_family(info)}` | `{info.quant}` | `{info.role}` | `{fname}` | {info.bytes / (1024**3):.2f} | `{info.sha256[:16]}` |"
        )
    md_text = "\n".join(md) + "\n"
    latest_text = meta.model_dump_json(indent=2) + "\n"

    for root in dict.fromkeys((meta_root.resolve(), weights_root.resolve())):
        root.mkdir(parents=True, exist_ok=True)
        (root / "latest.json").write_text(latest_text, encoding="utf-8", newline="\n")
        (root / "checksums.sha256").write_text(chk_text, encoding="utf-8", newline="\n")
        (root / "QUANTS.md").write_text(md_text, encoding="utf-8", newline="\n")


def promote_gguf(
    meta_root: Path,
    *,
    weights_root: Path | None = None,
    src_file: Path | None = None,
    src_dir: Path | None = None,
    canonical_name: str = "",
    from_ckpt: str,
    replace_all: bool = False,
    notes: str = "",
) -> int:
    """Promote one GGUF or a curated 2-bit..BF16 directory into `weights_root` (latest-only) and update Git manifests in `meta_root`."""
    if (src_file is None) == (src_dir is None):
        typer.echo("[promote-gguf] Provide exactly one of --file or --dir.", err=True)
        return 1

    m_root = meta_root.resolve()
    w_root = (weights_root or meta_root).resolve()
    m_root.mkdir(parents=True, exist_ok=True)
    w_root.mkdir(parents=True, exist_ok=True)

    latest_path = m_root / "latest.json"
    meta = (
        GgufLatestManifest.model_validate_json(latest_path.read_text(encoding="utf-8"))
        if latest_path.is_file()
        else GgufLatestManifest()
    )

    if replace_all or (meta.source_checkpoint and meta.source_checkpoint != from_ckpt and src_dir is not None):
        for old in list(w_root.glob("*.gguf")):
            old.unlink(missing_ok=True)
        meta.files = {}

    sources: list[tuple[Path, str]] = []
    if src_dir is not None:
        if not src_dir.is_dir():
            typer.echo(f"[promote-gguf] Missing source directory: {src_dir}", err=True)
            return 1
        sources = [(p, p.name) for p in sorted(src_dir.glob("*.gguf")) if p.is_file()]
        if not sources:
            typer.echo(f"[promote-gguf] No *.gguf files found in {src_dir}", err=True)
            return 1
    else:
        assert src_file is not None
        if not src_file.is_file():
            typer.echo(f"[promote-gguf] Missing source file: {src_file}", err=True)
            return 1
        sources = [(src_file, canonical_name or src_file.name)]

    meta.source_checkpoint = from_ckpt
    meta.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if notes:
        meta.notes = notes

    for src, target_name in sources:
        dst = w_root / target_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        digest = _sha256(dst)
        quant, role = _infer_gguf_meta(target_name)
        meta.files[target_name] = GgufFileEntry(sha256=digest, bytes=dst.stat().st_size, quant=quant, role=role)
        typer.echo(f"[promote-gguf] [{quant:8s}] -> {_display_path(dst)} (sha256={digest[:16]}...)")

    _write_gguf_ledger(m_root, w_root, meta)
    typer.echo(
        f"[promote-gguf] Updated latest.json + QUANTS.md + checksums.sha256 ({len(meta.files)} file(s), weights={_display_path(w_root)})"
    )
    return 0


def verify_checksums(meta_root: Path, *, weights_root: Path | None = None) -> int:
    chk_file = meta_root / "checksums.sha256"
    if not chk_file.is_file():
        typer.echo(f"[verify] No checksums.sha256 in {_display_path(meta_root)} (nothing promoted yet).")
        return 0
    w_root = (weights_root or meta_root).resolve()
    lines = [line.strip() for line in chk_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked = missing = failed = 0
    for line in lines:
        expected, rel = line.split(None, 1)
        rel_clean = rel.strip()
        target = w_root / rel_clean
        if not target.is_file():
            target = meta_root / rel_clean
        if not target.is_file():
            missing += 1
            typer.echo(f"  [SKIP-NOT-LOCAL] {rel_clean}")
            continue
        actual = _sha256(target)
        checked += 1
        if actual != expected:
            failed += 1
            typer.echo(f"  [MISMATCH] {rel_clean}: expected {expected[:16]}, got {actual[:16]}")
        else:
            typer.echo(f"  [OK] {rel_clean} ({actual[:16]}...)")
    typer.echo(
        f"[verify] {meta_root.name} (weights={_display_path(w_root)}): {checked} verified, {missing} not-local, {failed} mismatches"
    )
    return 0 if failed == 0 else 1


def _list_files(root: Path, include_weights: bool) -> list[Path]:
    if not root.is_dir():
        return []
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name not in FORBIDDEN_NAMES
        and ".git" not in p.parts
        and (include_weights or p.suffix.lower() not in BINARY_WEIGHT_EXTS)
    ]


def _sync_folder(
    meta_dir: Path,
    weights_dir: Path | None,
    repo_id: str,
    repo_type: str,
    include_weights: bool,
    push: bool,
    message: str,
    hf_token: str | None,
    delete_patterns: list[str] | None = None,
) -> int:
    # When weights live on an external drive (e.g. D:) and --include-weights is enabled,
    # mirror lightweight Git cards/manifests into weights_dir and upload directly from there.
    upload_dir = meta_dir
    if include_weights and weights_dir is not None and weights_dir.resolve() != meta_dir.resolve():
        _mirror_meta_to_weights(meta_dir, weights_dir)
        upload_dir = weights_dir

    files = _list_files(upload_dir, include_weights=include_weights)
    typer.echo(f"\n=== Sync target: {_display_path(upload_dir)} -> hf://{repo_type}/{repo_id} ===")
    if weights_dir is not None and weights_dir.resolve() != meta_dir.resolve():
        typer.echo(f"  [STAGING] Metadata in {_display_path(meta_dir)} | External binaries in {weights_dir}")
    if not files:
        typer.echo("  (no files found)")
        return 1
    for f in files:
        typer.echo(f"  - {f.relative_to(upload_dir).as_posix():52s} ({f.stat().st_size / 1024.0:8.1f} KB)")
    if delete_patterns:
        typer.echo(f"  [POLICY] Remote delete_patterns={delete_patterns} (latest-only)")
    elif meta_dir.name == "base":
        typer.echo(
            "  [POLICY] Preserves all historical `checkpoints/<name>/` directories on HF; updates root BF16 & `lora/` latest."
        )
    if not push:
        typer.echo("  [DRY-RUN] No files uploaded. Pass `--push` to upload to Hugging Face Hub.")
        return 0
    try:
        from huggingface_hub import HfApi
    except ImportError:
        typer.echo("  [ERROR] huggingface-hub not installed. Run `uv sync --extra sync`.", err=True)
        return 1
    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(upload_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=message,
        ignore_patterns=["*.safetensors", "*.gguf", "*.bin", "*.pt"] if not include_weights else None,
        delete_patterns=delete_patterns,
    )
    typer.echo(f"  [PUSHED] Uploaded {len(files)} file(s) to {repo_id}.")
    return 0


def _resolve_weights_root(cli_val: Path | None, env_val: Path | None, fallback: Path) -> Path:
    if cli_val is not None:
        return resolve_path(cli_val)
    if env_val is not None:
        return resolve_path(env_val)
    return fallback


@app.command("sync")
def sync_cmd(
    target: Annotated[SyncTarget, typer.Argument(help="Target group to preview or push.")] = SyncTarget.all,
    manifest: Annotated[Path, typer.Option("--manifest", help="Sync manifest TOML.")] = Path("model/sync.toml"),
    include_weights: Annotated[
        bool, typer.Option("--include-weights", help="Include local weight binaries (from MODEL_WEIGHTS_*_DIR if set).")
    ] = False,
    prune_old_gguf: Annotated[
        bool, typer.Option("--prune-old-gguf", help="Remove stale *.gguf files on HF GGUF repo when pushing latest.")
    ] = False,
    push: Annotated[bool, typer.Option("--push", help="Actually upload to HF Hub (default is dry-run).")] = False,
    message: Annotated[
        str, typer.Option("--message", help="Commit message for HF upload.")
    ] = "Sync from qwen4-refinedml repository",
) -> None:
    """Preview (dry-run) or push `model/` and `space/` to Hugging Face Hub."""
    settings = RefinedMLSettings()
    cfg: SyncManifestConfig = load_typed_toml(manifest, SyncManifestConfig)

    base_meta = resolve_path(cfg.base.local_dir)
    gguf_meta = resolve_path(cfg.gguf.local_dir)
    base_weights = _resolve_weights_root(None, settings.model_weights_base_dir, base_meta)
    gguf_weights = _resolve_weights_root(None, settings.model_weights_gguf_dir, gguf_meta)

    targets = {
        SyncTarget.base: [
            (base_meta, base_weights, settings.hf_model_repo or cfg.base.repo_id, cfg.base.repo_type, None)
        ],
        SyncTarget.gguf: [
            (
                gguf_meta,
                gguf_weights,
                settings.hf_gguf_repo or cfg.gguf.repo_id,
                cfg.gguf.repo_type,
                ["*.gguf"] if (prune_old_gguf and include_weights) else None,
            )
        ],
        SyncTarget.space: [
            (
                resolve_path(cfg.space.local_dir),
                None,
                settings.hf_space_repo or cfg.space.repo_id,
                cfg.space.repo_type,
                None,
            )
        ],
    }
    if target == SyncTarget.model:
        plan_list = targets[SyncTarget.base] + targets[SyncTarget.gguf]
    elif target == SyncTarget.all:
        plan_list = targets[SyncTarget.base] + targets[SyncTarget.gguf] + targets[SyncTarget.space]
    else:
        plan_list = targets[target]

    rc = 0
    for meta_dir, w_dir, repo_id, repo_type, del_pat in plan_list:
        rc |= _sync_folder(
            meta_dir,
            w_dir,
            repo_id,
            repo_type,
            include_weights,
            push,
            message,
            settings.hf_token,
            delete_patterns=del_pat,
        )
    raise typer.Exit(code=rc)


@app.command("promote-lora")
def promote_lora_cmd(
    adapter: Annotated[Path, typer.Option("--adapter", help="Source trained LoRA directory (e.g. runs/p4zg/final).")],
    name: Annotated[str, typer.Option("--name", help="Immutable experimental checkpoint name (e.g. p4zg-20261212).")],
    notes: Annotated[str, typer.Option("--notes", help="Short release/metric note for CHECKPOINTS.md.")] = "",
    base_root: Annotated[Path, typer.Option("--base-root", help="Git metadata root (`model/base`).")] = Path(
        "model/base"
    ),
    weights_root: Annotated[
        Path | None,
        typer.Option("--weights-root", help="External drive binary staging root (defaults to MODEL_WEIGHTS_BASE_DIR)."),
    ] = None,
) -> None:
    """Archive experimental LoRA in checkpoints/<name>/ and promote canonical latest to lora/."""
    s = RefinedMLSettings()
    m_root = resolve_path(base_root)
    w_root = _resolve_weights_root(weights_root, s.model_weights_base_dir, m_root)
    raise typer.Exit(code=promote_lora(m_root, resolve_path(adapter), name, notes, weights_root=w_root))


@app.command("promote-base")
def promote_base_cmd(
    merged_dir: Annotated[
        Path, typer.Option("--merged-dir", help="Directory holding merged BF16 safetensors & configs.")
    ],
    from_ckpt: Annotated[
        str, typer.Option("--from-ckpt", help="Experimental LoRA checkpoint name that produced this build.")
    ],
    base_root: Annotated[Path, typer.Option("--base-root")] = Path("model/base"),
    weights_root: Annotated[
        Path | None,
        typer.Option("--weights-root", help="External drive binary staging root (defaults to MODEL_WEIGHTS_BASE_DIR)."),
    ] = None,
) -> None:
    """Register canonical latest merged full BF16 weights (kept on external weights root if configured)."""
    s = RefinedMLSettings()
    m_root = resolve_path(base_root)
    w_root = _resolve_weights_root(weights_root, s.model_weights_base_dir, m_root)
    raise typer.Exit(code=promote_base(m_root, resolve_path(merged_dir), from_ckpt, weights_root=w_root))


@app.command("promote-gguf")
def promote_gguf_cmd(
    from_ckpt: Annotated[
        str, typer.Option("--from-ckpt", help="Experimental LoRA checkpoint name that produced these GGUFs.")
    ],
    file: Annotated[Path | None, typer.Option("--file", help="Single source GGUF file to promote.")] = None,
    dir_path: Annotated[
        Path | None, typer.Option("--dir", help="Directory containing curated 2-bit..BF16 IQn/Qn *.gguf builds.")
    ] = None,
    canonical_name: Annotated[
        str, typer.Option("--canonical-name", help="Canonical filename at gguf root (with --file).")
    ] = "",
    replace_all: Annotated[
        bool, typer.Option("--replace-all", help="Clear previous GGUF entries before promoting.")
    ] = False,
    notes: Annotated[str, typer.Option("--notes")] = "",
    gguf_root: Annotated[Path, typer.Option("--gguf-root", help="Git metadata root (`model/gguf`).")] = Path(
        "model/gguf"
    ),
    weights_root: Annotated[
        Path | None,
        typer.Option("--weights-root", help="External drive binary staging root (defaults to MODEL_WEIGHTS_GGUF_DIR)."),
    ] = None,
) -> None:
    """Promote latest 2-bit..BF16 IQn/Qn GGUF builds (latest-only policy; binaries go to external drive if set)."""
    s = RefinedMLSettings()
    m_root = resolve_path(gguf_root)
    w_root = _resolve_weights_root(weights_root, s.model_weights_gguf_dir, m_root)
    raise typer.Exit(
        code=promote_gguf(
            m_root,
            weights_root=w_root,
            src_file=resolve_path(file) if file else None,
            src_dir=resolve_path(dir_path) if dir_path else None,
            canonical_name=canonical_name,
            from_ckpt=from_ckpt,
            replace_all=replace_all or (dir_path is not None),
            notes=notes,
        )
    )


@app.command("verify")
def verify_cmd(
    base_root: Annotated[Path, typer.Option("--base-root")] = Path("model/base"),
    gguf_root: Annotated[Path, typer.Option("--gguf-root")] = Path("model/gguf"),
) -> None:
    """Verify local SHA-256 checksums for model/base and model/gguf (reading binaries from MODEL_WEIGHTS_*_DIR if set)."""
    s = RefinedMLSettings()
    bm = resolve_path(base_root)
    gm = resolve_path(gguf_root)
    bw = _resolve_weights_root(None, s.model_weights_base_dir, bm)
    gw = _resolve_weights_root(None, s.model_weights_gguf_dir, gm)
    raise typer.Exit(code=verify_checksums(bm, weights_root=bw) | verify_checksums(gm, weights_root=gw))


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] in {t.value for t in SyncTarget}:
        sys.argv.insert(1, "sync")
    app()


if __name__ == "__main__":
    main()
