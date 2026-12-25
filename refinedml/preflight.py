"""Preflight hardware verification, memory/bandwidth probing, provenance checks, and ETA planner.

All configuration, dataset, manifest, and report structures are validated declaratively
through Pydantic v2 models in `refinedml.models`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any

import psutil
import typer
from pydantic import ValidationError

from refinedml.config import RefinedMLSettings, load_typed_toml, resolve_path
from refinedml.models.config import TrainHyperparams, TrainRecipeConfig
from refinedml.models.dataset import parse_training_row
from refinedml.models.manifest import DatasetManifest, TrainedManifest
from refinedml.models.preflight import CheckResult, DatasetSummary, HardwareProfile, MemoryEstimate, TrainingPlan

# Empirical calibration anchor measured on DGX Spark GB10 (128 GB unified LPDDR5X,
# ~273 GB/s theoretical / ~215 GB/s measured memcpy, Qwen4-35B-A3B bf16 experts,
# ngram=file, checkpoint=True, rank=32, batch=12, accum=8, token_cap=4096):
#   -> 197.0 LEARNED tok/s across 606 steps (~219 min / 3.65 h).
REF_GPU_BW_GBS = 215.0
REF_LEARNED_TOKS_BF16 = 197.0
REF_LEARNED_TOKS_INT8 = 165.0
REF_DIAG_S_PER_LINE = 1.6


def _query_nvidia_smi() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue

        def _mib(s: str) -> float:
            try:
                return float(s) / 1024.0
            except ValueError:
                return 0.0

        gpus.append(
            {
                "index": parts[0],
                "name": parts[1],
                "total_gib": _mib(parts[2]),
                "free_gib": _mib(parts[3]),
                "uma_reported": "N/A" in parts[2] or "Not Supported" in parts[2],
            }
        )
    return gpus


def _probe_cuda_bandwidth(device_idx: int, mb: int = 256, iters: int = 8) -> float | None:
    try:
        import torch  # type: ignore

        n_elems = (mb * 1024 * 1024) // 2
        dev = torch.device(f"cuda:{device_idx}")
        src = torch.empty(n_elems, dtype=torch.bfloat16, device=dev)
        dst = torch.empty_like(src)
        dst.copy_(src)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            dst.copy_(src)
        torch.cuda.synchronize(dev)
        dt = max(time.perf_counter() - t0, 1e-6)
        del src, dst
        torch.cuda.empty_cache()
        return (2.0 * mb * iters) / (dt * 1024.0)
    except Exception:
        return None


def _probe_external_train_python(train_python: str, gpu_index: int, probe_bw: bool) -> dict[str, Any] | None:
    if not train_python:
        return None
    py = Path(os.path.expandvars(train_python)).expanduser()
    if not py.is_file():
        return None
    snippet = (
        "import json, time, torch\n"
        f"idx = {gpu_index}\n"
        "info = {'torch': str(torch.__version__), 'cuda': str(torch.version.cuda or 'none'), 'avail': False}\n"
        "if torch.cuda.is_available():\n"
        "    idx = min(idx, torch.cuda.device_count() - 1)\n"
        "    props = torch.cuda.get_device_properties(idx)\n"
        "    fb, tb = torch.cuda.mem_get_info(idx)\n"
        "    info.update(avail=True, name=props.name, free_gib=fb/(1024**3), total_gib=tb/(1024**3))\n"
        f"    if {bool(probe_bw)}:\n"
        "        mb, iters = 256, 8\n"
        "        dev = torch.device(f'cuda:{idx}')\n"
        "        src = torch.empty((mb * 1024 * 1024) // 2, dtype=torch.bfloat16, device=dev)\n"
        "        dst = torch.empty_like(src)\n"
        "        dst.copy_(src); torch.cuda.synchronize(dev)\n"
        "        t0 = time.perf_counter()\n"
        "        for _ in range(iters): dst.copy_(src)\n"
        "        torch.cuda.synchronize(dev)\n"
        "        dt = max(time.perf_counter() - t0, 1e-6)\n"
        "        info['gpu_bw'] = (2.0 * mb * iters) / (dt * 1024.0)\n"
        "print(json.dumps(info))\n"
    )
    try:
        out = subprocess.check_output([str(py), "-c", snippet], text=True, stderr=subprocess.DEVNULL, timeout=30)
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return None


def _probe_ram_bandwidth(mb: int = 64, iters: int = 6) -> float | None:
    try:
        src = bytearray(mb * 1024 * 1024)
        dst = bytearray(len(src))
        dst[:] = src
        t0 = time.perf_counter()
        for _ in range(iters):
            dst[:] = src
        dt = max(time.perf_counter() - t0, 1e-6)
        return (2.0 * mb * iters) / (dt * 1024.0)
    except Exception:
        return None


def _probe_disk_bandwidth(directory: Path, mb: int = 32) -> tuple[float | None, float | None]:
    buf = b"\x5a" * (1024 * 1024)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".refinedml-bw-", delete=False) as fh:
            tmp_path = Path(fh.name)
            t0 = time.perf_counter()
            for _ in range(mb):
                fh.write(buf)
            fh.flush()
            os.fsync(fh.fileno())
            w_dt = max(time.perf_counter() - t0, 1e-6)
        t1 = time.perf_counter()
        with tmp_path.open("rb") as fh:
            while fh.read(1024 * 1024):
                pass
        r_dt = max(time.perf_counter() - t1, 1e-6)
        return mb / w_dt, mb / r_dt
    except OSError:
        return None, None
    finally:
        if tmp_path and tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def detect_hardware(disk_target: Path, gpu_index: int = 0, probe_bw: bool = True) -> HardwareProfile:
    vm = psutil.virtual_memory()
    ram_total = vm.total / (1024**3)
    ram_avail = vm.available / (1024**3)

    disk_probe_dir = disk_target if disk_target.exists() else disk_target.parent
    while not disk_probe_dir.exists() and disk_probe_dir != disk_probe_dir.parent:
        disk_probe_dir = disk_probe_dir.parent
    du = shutil.disk_usage(disk_probe_dir)
    disk_free = du.free / (1024**3)

    torch_ver = "not-installed"
    cuda_ver = "none"
    gpu_avail = False
    gpu_name = "none"
    vram_total = 0.0
    vram_free = 0.0
    uma = False
    gpu_bw: float | None = None
    bw_method = "analytical"

    try:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda or "none")
        if torch.cuda.is_available():
            idx = min(gpu_index, torch.cuda.device_count() - 1)
            gpu_avail = True
            props = torch.cuda.get_device_properties(idx)
            gpu_name = props.name
            free_b, total_b = torch.cuda.mem_get_info(idx)
            vram_total = total_b / (1024**3)
            vram_free = free_b / (1024**3)
            if any(k in gpu_name.upper() for k in ("GB10", "GRACE", "ORIN", "THOR")) or (
                abs(vram_total - ram_total) < 8.0 and ram_total >= 64.0
            ):
                uma = True
            if probe_bw:
                gpu_bw = _probe_cuda_bandwidth(idx)
                if gpu_bw is not None:
                    bw_method = "cuda-d2d-copy"
    except Exception:
        ext = _probe_external_train_python(RefinedMLSettings().train_python, gpu_index, probe_bw)
        if ext:
            torch_ver = str(ext.get("torch", "not-installed"))
            cuda_ver = str(ext.get("cuda", "none"))
            if ext.get("avail"):
                gpu_avail = True
                gpu_name = str(ext.get("name", "none"))
                vram_total = float(ext.get("total_gib", 0.0))
                vram_free = float(ext.get("free_gib", 0.0))
                if any(k in gpu_name.upper() for k in ("GB10", "GRACE", "ORIN", "THOR")) or (
                    abs(vram_total - ram_total) < 8.0 and ram_total >= 64.0
                ):
                    uma = True
                if ext.get("gpu_bw") is not None:
                    gpu_bw = float(ext["gpu_bw"])
                    bw_method = "cuda-d2d-copy"

    if not gpu_avail:
        gpus = _query_nvidia_smi()
        if gpus:
            g = gpus[min(gpu_index, len(gpus) - 1)]
            gpu_avail = True
            gpu_name = g["name"]
            vram_total = g["total_gib"]
            vram_free = g["free_gib"]
            if g["uma_reported"] or any(k in gpu_name.upper() for k in ("GB10", "GRACE", "ORIN", "THOR")):
                uma = True
                if vram_total < 1.0:
                    vram_total = ram_total
                    vram_free = ram_avail

    # On Linux Unified Memory (GB10/Grace/Orin), cudaMemGetInfo reports MemFree excluding
    # reclaimable page cache; psutil MemAvailable reflects true allocatable unified memory.
    effective_mem = max(vram_free, ram_avail) if uma else vram_free

    ram_bw: float | None = None
    disk_r: float | None = None
    disk_w: float | None = None
    if probe_bw:
        ram_bw = _probe_ram_bandwidth()
        disk_w, disk_r = _probe_disk_bandwidth(disk_probe_dir)
        if gpu_bw is None and uma and ram_bw is not None:
            gpu_bw = ram_bw
            bw_method = "host-ram-proxy"

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        arch=platform.machine(),
        cpu_cores=os.cpu_count() or 1,
        ram_total_gib=round(ram_total, 2),
        ram_avail_gib=round(ram_avail, 2),
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        gpu_vram_total_gib=round(vram_total, 2),
        gpu_vram_free_gib=round(vram_free, 2),
        unified_memory=uma,
        effective_mem_gib=round(effective_mem, 2),
        disk_path=str(disk_probe_dir),
        disk_free_gib=round(disk_free, 2),
        torch_version=torch_ver,
        cuda_version=cuda_ver,
        gpu_bw_gbs=round(gpu_bw, 1) if gpu_bw is not None else None,
        ram_bw_gbs=round(ram_bw, 1) if ram_bw is not None else None,
        disk_read_mbs=round(disk_r, 1) if disk_r is not None else None,
        disk_write_mbs=round(disk_w, 1) if disk_w is not None else None,
        bw_method=bw_method,
    )


def inspect_dataset(train_path: Path, val_paths: list[Path], max_len: int = 12288) -> DatasetSummary:
    if not train_path.is_file():
        return DatasetSummary(train_path=str(train_path), exists=False, val_files=[str(p) for p in val_paths])

    lengths: list[int] = []
    learned_total = 0
    groups: set[str] = set()
    invalid = 0
    invalid_samples: list[str] = []

    with train_path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = parse_training_row(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                invalid += 1
                if len(invalid_samples) < 3:
                    invalid_samples.append(f"line {lineno}: {str(exc).splitlines()[0][:120]}")
                continue
            groups.add(row.group)
            chars, l_chars = row.char_counts()
            toks = min(max_len, max(32, int(chars / 3.1) + 48))
            l_toks = min(toks, max(16, int(l_chars / 3.1) + 12))
            lengths.append(toks)
            learned_total += l_toks

    lengths.sort()
    n = len(lengths)
    val_total = 0
    for vp in val_paths:
        if vp.is_file():
            with vp.open("r", encoding="utf-8", errors="replace") as fh:
                val_total += sum(1 for line in fh if line.strip())

    return DatasetSummary(
        train_path=str(train_path),
        exists=True,
        rows=n,
        invalid_rows=invalid,
        invalid_samples=invalid_samples,
        est_tokens_total=sum(lengths),
        est_learned_tokens_total=learned_total,
        est_tokens_p50=lengths[n // 2] if n else 0,
        est_tokens_p90=lengths[int(0.9 * (n - 1))] if n else 0,
        est_tokens_max=lengths[-1] if n else 0,
        val_files=[str(p) for p in val_paths if p.is_file()],
        val_rows_total=val_total,
        groups=len(groups),
    )


def estimate_memory_gib(hp: TrainHyperparams) -> MemoryEstimate:
    base_weights = 68.5 if hp.experts == "bf16" else 37.5
    ngram_mem = 20.5 if hp.ngram == "cuda" else (2.5 if hp.ngram == "file" else 0.0)
    head_factor = 0.22 if hp.no_lm_head else 1.0
    lora_and_opt = round(1.8 * (hp.rank / 32.0) * head_factor, 2)
    act_scale = hp.token_cap / 4096.0
    kl_head = 1.5 if hp.kl_anchor > 0.0 else 0.0
    activations = round((7.5 if hp.checkpoint else 22.0) * act_scale + kl_head, 2)
    cuda_overhead = 3.5
    return MemoryEstimate(
        base_weights_gib=base_weights,
        ngram_table_gib=ngram_mem,
        lora_and_optim_gib=lora_and_opt,
        activations_gib=activations,
        runtime_overhead_gib=cuda_overhead,
        estimated_peak_gib=round(base_weights + ngram_mem + lora_and_opt + activations + cuda_overhead, 2),
    )


def _check_provenance(resume_dir: Path, train_path: Path, hp: TrainHyperparams) -> CheckResult:
    trained_mf = resume_dir / "trained_manifest.json"
    if not trained_mf.is_file():
        return CheckResult(
            name="Dataset Provenance",
            status="PASS",
            detail=f"No trained_manifest.json in {resume_dir.name} (treated as clean base/anchor).",
        )
    try:
        prev = TrainedManifest.model_validate_json(trained_mf.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        return CheckResult(name="Dataset Provenance", status="WARN", detail=f"Invalid {trained_mf.name}: {exc}")

    prev_fps = set(prev.row_fingerprints)
    if not prev_fps:
        return CheckResult(
            name="Dataset Provenance", status="PASS", detail="Prior manifest has no recorded row fingerprints."
        )

    from refinedml.data.assemble import row_fingerprint

    cur_fps = {
        row_fingerprint(json.loads(line))
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    overlap = len(cur_fps & prev_fps)
    cur_overlap_pct = 100.0 * overlap / max(1, len(cur_fps))
    prev_reexposure_pct = 100.0 * overlap / max(1, len(prev_fps))

    ds_mode = ""
    sidecar = train_path.with_suffix(train_path.suffix + ".manifest.json")
    if sidecar.is_file():
        try:
            ds_mode = DatasetManifest.model_validate_json(sidecar.read_text(encoding="utf-8")).mode
        except ValidationError:
            ds_mode = ""

    if overlap == 0:
        return CheckResult(
            name="Dataset Provenance",
            status="PASS",
            detail=f"0% row overlap with `{resume_dir.name}` (clean base/anchor or pure delta).",
        )
    if prev_reexposure_pct > 50.0 or (ds_mode != "replay" and cur_overlap_pct > 50.0):
        return CheckResult(
            name="Dataset Provenance",
            status="FAIL",
            detail=f"Double-exposure: {overlap:,}/{len(cur_fps):,} rows ({cur_overlap_pct:.1f}% of current, {prev_reexposure_pct:.1f}% of prior `{prev.run_name}`) were ALREADY trained in `{resume_dir.name}`.",
            remediation="Resume from a fixed base anchor/stock with `--mode full`, OR assemble with `--mode replay --since <new_shard> --replay-ratio 0.20` and lower LR (3e-6..5e-6), OR pass `--force`.",
        )
    status_rep = "PASS" if hp.lr <= 8e-6 else "WARN"
    rem = (
        "" if status_rep == "PASS" else f"Current lr={hp.lr:g} is high for incremental replay; consider lr=3e-6..5e-6."
    )
    return CheckResult(
        name="Dataset Provenance",
        status=status_rep,
        detail=f"Intentional replay ({ds_mode or 'subset'}): {overlap:,} replay rows ({prev_reexposure_pct:.1f}% of prior `{prev.run_name}`) + {len(cur_fps) - overlap:,} new rows.",
        remediation=rem,
    )


def build_training_plan(
    recipe: TrainHyperparams | dict[str, Any],
    *,
    weights_dir: Path,
    train_path: Path,
    val_paths: list[Path],
    out_dir: Path,
    resume_dir: Path | None = None,
    gpu_index: int = 0,
    probe_bw: bool = True,
) -> TrainingPlan:
    hp = recipe if isinstance(recipe, TrainHyperparams) else TrainHyperparams.model_validate(recipe)
    hw = detect_hardware(out_dir, gpu_index=gpu_index, probe_bw=probe_bw)
    ds = inspect_dataset(train_path, val_paths, max_len=hp.max_len)
    mem = estimate_memory_gib(hp)

    total_steps = max(1, math.ceil((ds.rows * hp.epochs) / hp.accum)) if ds.rows else 0
    ckpts = (total_steps // hp.save_every) + 1 if total_steps else 1
    est_disk_gib = round(0.42 * ckpts + 0.5, 2)

    checks: list[CheckResult] = []

    if not hw.gpu_available:
        checks.append(
            CheckResult(
                name="GPU / CUDA",
                status="FAIL",
                detail="No NVIDIA CUDA GPU detected.",
                remediation="Run on a CUDA GPU node (e.g., DGX Spark 128 GB, H100/A100 80 GB).",
            )
        )
    else:
        mem_kind = "Unified Memory" if hw.unified_memory else "Dedicated VRAM"
        checks.append(
            CheckResult(
                name="GPU / CUDA",
                status="PASS",
                detail=f"{hw.gpu_name} ({mem_kind}: {hw.effective_mem_gib:.1f} GiB free / {hw.gpu_vram_total_gib:.1f} GiB total)",
            )
        )

    peak = mem.estimated_peak_gib
    allowed = hw.effective_mem_gib * hp.mem_cap if hw.effective_mem_gib > 0 else 0.0
    if not hw.gpu_available:
        checks.append(
            CheckResult(
                name="Memory Budget",
                status="FAIL",
                detail=f"Need ~{peak:.1f} GiB device memory (experts={hp.experts}, ngram={hp.ngram}); no GPU available.",
                remediation="Use a GPU node with >=96 GiB (bf16) or >=56 GiB (int8 + ngram=file + checkpoint).",
            )
        )
    elif peak > hw.effective_mem_gib:
        rems = []
        if hp.experts == "bf16":
            rems.append("--experts int8 (saves ~31 GiB)")
        if hp.ngram == "cuda":
            rems.append("--ngram file (saves ~18 GiB)")
        if not hp.checkpoint:
            rems.append("--checkpoint (saves ~14 GiB)")
        checks.append(
            CheckResult(
                name="Memory Budget",
                status="FAIL",
                detail=f"Estimated peak {peak:.1f} GiB exceeds free device memory {hw.effective_mem_gib:.1f} GiB.",
                remediation="Try: "
                + (", ".join(rems) if rems else "use a larger-memory GPU node (>=96 GiB for bf16)."),
            )
        )
    elif peak > allowed:
        checks.append(
            CheckResult(
                name="Memory Budget",
                status="WARN",
                detail=f"Estimated peak {peak:.1f} GiB fits in {hw.effective_mem_gib:.1f} GiB free, above mem_cap={hp.mem_cap:.2f} ({allowed:.1f} GiB).",
                remediation="Raise mem_cap to 0.85 or lower token_cap from 4096 to 3072.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Memory Budget",
                status="PASS",
                detail=f"Estimated peak {peak:.1f} GiB <= budget {allowed:.1f} GiB (free {hw.effective_mem_gib:.1f} GiB, cap {hp.mem_cap:.0%}).",
            )
        )

    if hp.ngram == "cpu" and hw.ram_avail_gib < 28.0:
        checks.append(
            CheckResult(
                name="Host RAM (n-gram)",
                status="FAIL",
                detail=f"ngram=cpu needs ~24 GiB host RAM, only {hw.ram_avail_gib:.1f} GiB available.",
                remediation="Switch to ngram='file' so the OS page cache can reclaim pages under pressure.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Host RAM",
                status="PASS",
                detail=f"{hw.ram_avail_gib:.1f} GiB available / {hw.ram_total_gib:.1f} GiB total (ngram={hp.ngram}).",
            )
        )

    need_disk = max(5.0, est_disk_gib * 2.0)
    if hw.disk_free_gib < need_disk:
        checks.append(
            CheckResult(
                name="Disk Space",
                status="FAIL",
                detail=f"Only {hw.disk_free_gib:.1f} GiB free at {hw.disk_path}; need >= {need_disk:.1f} GiB.",
                remediation="Free disk space or point RUNS_DIR to a larger volume.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Disk Space",
                status="PASS",
                detail=f"{hw.disk_free_gib:.1f} GiB free at {hw.disk_path} (estimated run output ~{est_disk_gib:.1f} GiB).",
            )
        )

    cfg_ok = (weights_dir / "config.json").is_file()
    tok_ok = (weights_dir / "token-texts.json").is_file() or (weights_dir / "tokenizer.json").is_file()
    if cfg_ok and tok_ok:
        checks.append(
            CheckResult(
                name="Base Model Weights", status="PASS", detail=f"Found model config & tokenizer in {weights_dir}"
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Base Model Weights",
                status="FAIL",
                detail=f"Missing Qwen4-35B-A3B checkpoint files in {weights_dir}",
                remediation="Download Qwen/Qwen4-35B-A3B and set BASE_MODEL_DIR in `.env` or pass `--weights`.",
            )
        )

    if resume_dir is not None:
        if (resume_dir / "adapter_model.safetensors").is_file():
            checks.append(
                CheckResult(
                    name="Resume Adapter", status="PASS", detail=f"Found {resume_dir / 'adapter_model.safetensors'}"
                )
            )
            if ds.exists:
                checks.append(_check_provenance(resume_dir, train_path, hp))
        else:
            checks.append(
                CheckResult(
                    name="Resume Adapter",
                    status="FAIL",
                    detail=f"Missing adapter_model.safetensors in {resume_dir}",
                    remediation="Check `resume_adapter` in config or omit `--resume` to train from base weights.",
                )
            )

    if not ds.exists or ds.rows == 0:
        checks.append(
            CheckResult(
                name="Training Dataset",
                status="FAIL",
                detail=f"Training JSONL not found or empty: {train_path}",
                remediation="Run `uv run refinedml-data assemble` to build train.jsonl from `data/*/`.",
            )
        )
    elif ds.invalid_rows > 0:
        checks.append(
            CheckResult(
                name="Training Dataset",
                status="FAIL",
                detail=f"{ds.invalid_rows} row(s) failed Pydantic schema validation in {train_path} ({'; '.join(ds.invalid_samples)})",
                remediation="Run `uv run refinedml-data verify` to inspect schema validation errors.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Training Dataset",
                status="PASS",
                detail=f"{ds.rows:,} validated rows ({ds.groups} groups, ~{ds.est_tokens_total / 1e6:.2f}M total / ~{ds.est_learned_tokens_total / 1e6:.2f}M learned tok); {len(ds.val_files)} val splits ({ds.val_rows_total} rows).",
            )
        )

    simp_asset = Path(__file__).resolve().parent / "train" / "assets" / "zh_simplified_only.json"
    if simp_asset.is_file():
        checks.append(CheckResult(name="Script-Hinge Assets", status="PASS", detail=f"Found {simp_asset.name}"))
    else:
        checks.append(
            CheckResult(
                name="Script-Hinge Assets",
                status="WARN",
                detail=f"Missing {simp_asset}; simplified-Chinese guard disabled.",
            )
        )

    base_toks = REF_LEARNED_TOKS_BF16 if hp.experts == "bf16" else REF_LEARNED_TOKS_INT8
    if hp.kl_anchor > 0.0:
        # Extra no_grad reference forward pass via disable_adapter() adds ~22% wall time.
        base_toks *= 0.78
    if hp.blackwell_fuse:
        # Zero-sync live_rows + Triton grouped GEMM + selective Inductor fusion (empirically +31% over live_rows baseline).
        base_toks *= 1.31
    if hp.lora_dtype == "bf16":
        # Eliminates 158x per-pass fp32 LoRA casts/matmuls paired with AdamWBF16 SR (+18% measured on GB10).
        base_toks *= 1.18
    if hw.gpu_bw_gbs and hw.gpu_bw_gbs > 10.0:
        ratio = hw.gpu_bw_gbs / REF_GPU_BW_GBS
        est_tps = round(base_toks * min(4.5, max(0.25, ratio**0.72)), 1)
    else:
        est_tps = base_toks

    learned_tokens = (ds.est_learned_tokens_total or int(ds.est_tokens_total * 0.35)) * hp.epochs
    est_train_min = round((learned_tokens / max(est_tps, 1.0)) / 60.0 + 4.0, 1) if learned_tokens else 0.0
    est_eval_min = round((ds.val_rows_total * REF_DIAG_S_PER_LINE) / 60.0 + (2.5 if ds.val_rows_total else 0.0), 1)

    return TrainingPlan(
        hardware=hw,
        dataset=ds,
        checks=checks,
        memory_estimate=mem,
        total_steps=total_steps,
        effective_batch_size=hp.accum,
        checkpoints_planned=ckpts,
        est_disk_gib=est_disk_gib,
        est_tok_per_s=est_tps,
        est_train_minutes=est_train_min,
        est_eval_minutes=est_eval_min,
        est_total_minutes=round(est_train_min + est_eval_min, 1),
        ready=all(c.status != "FAIL" for c in checks),
    )


def format_plan(plan: TrainingPlan) -> str:
    hw, ds, mem = plan.hardware, plan.dataset, plan.memory_estimate
    lines = [
        "========================================================================",
        " Qwen4-RefinedML Preflight Check & Execution Plan",
        "========================================================================",
        f" Host        : {hw.os_name} ({hw.arch}, {hw.cpu_cores} CPUs)",
        f" GPU         : {hw.gpu_name} ({'Unified' if hw.unified_memory else 'Discrete'}, free {hw.effective_mem_gib:.1f} / {hw.gpu_vram_total_gib:.1f} GiB)",
        f" System RAM  : {hw.ram_avail_gib:.1f} GiB available / {hw.ram_total_gib:.1f} GiB total",
        f" Disk        : {hw.disk_free_gib:.1f} GiB free ({hw.disk_path})",
        f" PyTorch/CUDA: {hw.torch_version} / CUDA {hw.cuda_version}",
        f" Bandwidth   : GPU={hw.gpu_bw_gbs or 'n/a'} GB/s ({hw.bw_method}) | RAM={hw.ram_bw_gbs or 'n/a'} GB/s | Disk R/W={hw.disk_read_mbs or 'n/a'}/{hw.disk_write_mbs or 'n/a'} MB/s",
        "------------------------------------------------------------------------",
        " Requirements Verification:",
    ]
    for c in plan.checks:
        lines.append(f"  [{c.status:4s}] {c.name:20s}: {c.detail}")
        if c.remediation:
            lines.append(f"         -> Fix: {c.remediation}")
    lines += [
        "------------------------------------------------------------------------",
        " Memory Footprint Estimate:",
        f"  Base weights : {mem.base_weights_gib:5.1f} GiB   N-gram table : {mem.ngram_table_gib:5.1f} GiB",
        f"  LoRA + Optim : {mem.lora_and_optim_gib:5.1f} GiB   Activations  : {mem.activations_gib:5.1f} GiB",
        f"  Runtime      : {mem.runtime_overhead_gib:5.1f} GiB   EST. PEAK    : {mem.estimated_peak_gib:5.1f} GiB",
        "------------------------------------------------------------------------",
        " Execution Plan & Calibrated ETA:",
        f"  Dataset      : {ds.rows:,} rows (~{ds.est_tokens_total / 1e6:.2f}M total / ~{ds.est_learned_tokens_total / 1e6:.2f}M learned tok, p50={ds.est_tokens_p50}, p90={ds.est_tokens_p90})",
        f"  Schedule     : {plan.total_steps:,} optimizer steps (accum={plan.effective_batch_size}), {plan.checkpoints_planned} checkpoints (~{plan.est_disk_gib:.1f} GiB disk)",
        f"  Throughput   : ~{plan.est_tok_per_s:.1f} learned tok/s (calibrated from GPU memory bandwidth)",
        f"  Est. ETA     : Train ~{plan.est_train_minutes:.0f} min ({plan.est_train_minutes / 60:.2f} h) + Eval/Diag ~{plan.est_eval_minutes:.0f} min = TOTAL ~{plan.est_total_minutes:.0f} min ({plan.est_total_minutes / 60:.2f} h)",
        "------------------------------------------------------------------------",
        f" VERDICT      : {'READY TO LAUNCH' if plan.ready else 'BLOCKED — fix FAIL items above before training'}",
        "========================================================================",
    ]
    return "\n".join(lines)


app = typer.Typer(
    add_completion=False, help="Verify requirements, probe bandwidth, and print a training execution plan."
)


@app.command()
def preflight(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to TOML training recipe (or set REFINEDML_TRAIN_CONFIG).")
    ] = None,
    weights: Annotated[Path | None, typer.Option("--weights", help="Override base model directory.")] = None,
    train: Annotated[Path | None, typer.Option("--train", help="Override training JSONL path.")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Override output directory.")] = None,
    resume: Annotated[Path | None, typer.Option("--resume", help="Override resume adapter directory.")] = None,
    gpu: Annotated[int, typer.Option("--gpu", min=0, help="CUDA GPU index to probe.")] = 0,
    no_bandwidth_probe: Annotated[
        bool, typer.Option("--no-bandwidth-probe", help="Skip memory/disk bandwidth micro-benchmark.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON plan.")] = False,
) -> None:
    """Verify hardware/dataset requirements, probe bandwidth, and emit an ETA plan."""
    settings = RefinedMLSettings()
    cfg_path = config or settings.train_config
    if cfg_path is None:
        raise typer.BadParameter("Pass --config <path> (or set REFINEDML_TRAIN_CONFIG).", param_hint="--config")
    cfg: TrainRecipeConfig = load_typed_toml(cfg_path, TrainRecipeConfig)

    weights_dir = resolve_path(weights or settings.base_model_dir or cfg.paths.weights)
    train_path = resolve_path(train or cfg.paths.train_jsonl)
    out_dir = resolve_path(out or settings.runs_dir or cfg.paths.runs_dir)
    resume_raw = resume or (Path(cfg.paths.resume_adapter) if cfg.paths.resume_adapter else None)
    resume_dir = resolve_path(resume_raw) if resume_raw else None
    val_paths = [resolve_path(p) for p in cfg.paths.eval_vals]

    plan = build_training_plan(
        cfg.train,
        weights_dir=weights_dir,
        train_path=train_path,
        val_paths=val_paths,
        out_dir=out_dir,
        resume_dir=resume_dir,
        gpu_index=gpu,
        probe_bw=not no_bandwidth_probe,
    )
    if json_out:
        typer.echo(plan.model_dump_json(indent=2))
    else:
        typer.echo(format_plan(plan))
    raise typer.Exit(code=0 if plan.ready else 1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
