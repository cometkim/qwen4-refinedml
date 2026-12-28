"""Real-time attachable dashboard (TUI + Web) and persistent cumulative energy meter for multi-node training & eval.

Attach anytime without interrupting running training/eval jobs:
  - Terminal live attach : `uv run refinedml-schedule dashboard` (or `uv run refinedml-dashboard`)
  - Single snapshot      : `uv run refinedml-schedule dashboard --once`
  - Web UI live attach   : `uv run refinedml-schedule dashboard --web --port 8765`
  - Continuous meter     : `uv run refinedml-schedule meter start` / `status` / `stop`
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated, Any

import psutil
import typer

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

from refinedml.config import REPO_ROOT, get_settings, resolve_path
from refinedml.models.scheduler import (
    EnergySample,
    EnergySummary,
    HistoryRecord,
    MultiNodeTopologyConfig,
    NodeProfile,
    NodeTelemetry,
    ScheduleRunState,
)
from refinedml.proctree import run_capture

# ---------------------------------------------------------------------------
# Paths & safe parsing helpers
# ---------------------------------------------------------------------------


def schedule_dir() -> Path:
    return resolve_path("runs/schedule")


def resolve_ssh_bin() -> str:
    """Prefer native Windows OpenSSH (`%SystemRoot%\\System32\\OpenSSH\\ssh.exe`) over Git Bash MSYS2 ssh.exe.

    MSYS2/Git-Bash ssh cannot parse Windows-path `Include` / `IdentityFile` directives (such as NVIDIA Sync's
    `ssh_config`), causing silent config misses and `Permission denied (publickey,password)` when agents run
    with Git/usr/bin ahead of System32/OpenSSH in PATH.
    """
    override = os.environ.get("REFINEDML_SSH_BIN")
    if override:
        return override
    if os.name == "nt":
        win_ssh = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh.exe"
        if win_ssh.is_file():
            return str(win_ssh)
    return shutil.which("ssh") or "ssh"


def resolve_scp_bin() -> str:
    """Prefer native Windows OpenSSH `scp.exe` over Git Bash MSYS2 `scp.exe`."""
    override = os.environ.get("REFINEDML_SCP_BIN")
    if override:
        return override
    if os.name == "nt":
        win_scp = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "OpenSSH" / "scp.exe"
        if win_scp.is_file():
            return str(win_scp)
    return shutil.which("scp") or "scp"


def energy_log_path() -> Path:
    return schedule_dir() / "energy.jsonl"


def meter_pid_path() -> Path:
    return schedule_dir() / "meter.pid"


def peer_state_path() -> Path:
    return schedule_dir() / "peer_state.json"


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _read_dotenv_var(key: str) -> str:
    """Read an arbitrary custom variable (e.g. any node's `ssh_host_env`) from `.env` if not in `os.environ`."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return ""
    for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


def _resolve_ssh_host(node: NodeProfile) -> str:
    if not node.ssh_host_env:
        return ""
    val = os.environ.get(node.ssh_host_env, "").strip()
    return val if val else _read_dotenv_var(node.ssh_host_env)


_LOCAL_GPU_CACHE: tuple[float, list[tuple[int, str]]] | None = None
_LAST_GOOD_NODE_TEL: dict[str, tuple[float, NodeTelemetry]] = {}


def detect_local_gpus(cache_ttl_s: float = 30.0) -> list[tuple[int, str]]:
    """Return `(index, name)` pairs for locally attached NVIDIA GPUs (cached briefly)."""
    global _LOCAL_GPU_CACHE
    now = time.time()
    if _LOCAL_GPU_CACHE is not None and now - _LOCAL_GPU_CACHE[0] <= cache_ttl_s:
        return list(_LOCAL_GPU_CACHE[1])
    smi = shutil.which("nvidia-smi")
    gpus: list[tuple[int, str]] = []
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,name", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                timeout=4.0,
            )
            for ln in out.strip().splitlines():
                parts = [p.strip() for p in ln.split(",", 1)]
                if len(parts) == 2 and parts[0].isdigit():
                    gpus.append((int(parts[0]), parts[1]))
        except Exception:
            gpus = []
    _LOCAL_GPU_CACHE = (now, gpus)
    return list(gpus)


def resolve_node_transport(
    node: NodeProfile,
    *,
    local_node_override: str | None = None,
    local_gpus: list[tuple[int, str]] | None = None,
) -> tuple[str, str, int]:
    """Resolve effective transport for `node` on the current controller host.

    Returns `(mode, detail, gpu_index)` where `mode` is `"local"`, `"ssh"`, or `"offline"`.
    Allows the exact same topology file to run regardless of whether the controller is
    DGX Spark, the RTX 5090 host, or a 3rd host, and cleanly marks detached nodes offline.
    """
    if not node.enabled:
        return ("offline", "disabled in topology", node.gpu_index)

    local_id = (local_node_override or os.environ.get("REFINEDML_LOCAL_NODE") or get_settings().local_node_id).strip()
    if local_id and local_id == node.id:
        return ("local", "pinned via local_node", node.gpu_index)

    if node.transport == "local":
        return ("local", "configured local", node.gpu_index)

    if node.transport == "ssh":
        host = _resolve_ssh_host(node)
        if host:
            return ("ssh", host, node.gpu_index)
        return ("offline", f"env `{node.ssh_host_env}` not set", node.gpu_index)

    # transport == "auto": match local GPU first (preferring configured gpu_index), else SSH, else offline
    gpus = detect_local_gpus() if local_gpus is None else local_gpus
    needle = node.match_gpu.strip().lower()
    if needle and gpus:
        # 1) Check configured gpu_index first (distinguishes RTX 5090 eGPU gpu 1 vs Laptop gpu 0)
        for idx, name in gpus:
            if idx == node.gpu_index and needle in name.lower():
                return ("local", f"auto-matched local GPU {idx} ({name})", idx)
        # 2) Fallback: match any local GPU whose name matches (ignoring Laptop if exact non-laptop not requested)
        for idx, name in gpus:
            if needle in name.lower():
                return ("local", f"auto-matched local GPU {idx} ({name})", idx)

    host = _resolve_ssh_host(node)
    if host:
        return ("ssh", host, node.gpu_index)
    return (
        "offline",
        f"no local GPU matching {node.match_gpu!r} and `{node.ssh_host_env or 'SSH_HOST'}` unset",
        node.gpu_index,
    )


# ---------------------------------------------------------------------------
# Active training log parser (local or remote JSON line)
# ---------------------------------------------------------------------------


_PLAN_RX = re.compile(r"the plan:\s*\d+\s+optimizer steps.*?(\d+)\s+passes;\s*(\d+)\s+real tokens")


def parse_train_log_line(
    run_name: str,
    line: str,
    *,
    plan_line: str = "",
) -> dict[str, Any]:
    """Parse the latest JSON metrics line emitted by `train_lora.py`, `train_mopd.py`, or `train_rl.py`.

    Uses exact `total_tokens / tok_per_s` (or `passes / total_passes`) when `plan_line`
    is available so length-bucketed steps do not cause noisy ETA swings.
    """
    try:
        rec = json.loads(line)
    except Exception:
        return {"active_train_run": run_name}
    step = rec.get("step")
    total = rec.get("of")
    passes = rec.get("passes")
    raw_tps = rec.get("tok_per_s") if rec.get("tok_per_s") is not None else rec.get("tok_s")
    tok_s = _parse_float(str(raw_tps)) if raw_tps is not None else None
    elapsed_min = _parse_float(str(rec.get("min"))) if rec.get("min") is not None else None

    total_passes: int | None = None
    total_tokens: int | None = None
    if plan_line:
        m = _PLAN_RX.search(plan_line)
        if m:
            total_passes = int(m.group(1))
            total_tokens = int(m.group(2))

    eta_min: float | None = None
    if total_tokens and tok_s and tok_s > 1.0 and elapsed_min is not None:
        total_est_min = (total_tokens / tok_s) / 60.0
        eta_min = round(max(0.0, total_est_min - elapsed_min), 1)
    elif isinstance(passes, int) and total_passes and passes > 0 and total_passes >= passes and elapsed_min is not None:
        eta_min = round(max(0.0, elapsed_min * (total_passes - passes) / passes), 1)
    elif isinstance(step, int) and isinstance(total, int) and step > 0 and total >= step and elapsed_min is not None:
        eta_min = round(max(0.0, elapsed_min * (total - step) / step), 1)
    raw_kl = rec.get("kl") if rec.get("kl") is not None else rec.get("abs_gap")
    return {
        "active_train_run": run_name,
        "active_train_step": int(step) if isinstance(step, int) else None,
        "active_train_total": int(total) if isinstance(total, int) else None,
        "active_train_loss": _parse_float(str(rec.get("loss"))) if rec.get("loss") is not None else None,
        "active_train_kl": _parse_float(str(raw_kl)) if raw_kl is not None else None,
        "active_train_tok_s": tok_s,
        "active_train_elapsed_min": round(elapsed_min, 1) if elapsed_min is not None else None,
        "active_train_eta_min": eta_min,
    }


def _extract_plan_line(run_dir: Path) -> str:
    for fname in ("train.log", "dry.log"):
        p = run_dir / fname
        if not p.is_file():
            continue
        try:
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()[:160]:
                if "the plan:" in ln and "real tokens" in ln:
                    return ln.strip()
        except OSError:
            continue
    return ""


def _find_local_train_pid_and_out() -> tuple[int | None, str]:
    """Detect any live local Python `train_lora.py` / `train_mopd.py` / `train_rl.py` process and its `--out` run name."""
    train_markers = (
        "train_lora.py",
        "train_mopd.py",
        "train_rl.py",
        "refinedml.train.train_lora",
        "refinedml.train.train_mopd",
        "refinedml.train.train_rl",
    )
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = proc.info.get("cmdline") or []
            if not cmd:
                continue
            exe = Path(cmd[0]).name.lower()
            if not exe.startswith("python"):
                continue
            joined = " ".join(cmd)
            if not any(tok in joined for tok in train_markers):
                continue
            rname = ""
            for i, tok in enumerate(cmd):
                if tok == "--out" and i + 1 < len(cmd):
                    rname = Path(cmd[i + 1]).name
                    break
            return int(proc.info["pid"]), rname
        except Exception:
            continue
    return None, ""


def _find_local_active_train(max_paused_age_s: float = 21600.0) -> dict[str, Any]:
    tdir = resolve_path("runs/train")
    live_pid, live_run = _find_local_train_pid_and_out()
    if live_pid is not None:
        rdir = (tdir / live_run) if live_run else None
        if rdir and (rdir / "log.jsonl").is_file():
            lines = [
                ln
                for ln in (rdir / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if lines:
                info = parse_train_log_line(live_run, lines[-1], plan_line=_extract_plan_line(rdir))
                info.update(
                    {"active_train_state": "running", "active_train_pid": live_pid, "active_train_age_min": 0.0}
                )
                return info
        return {
            "active_train_run": live_run or "training",
            "active_train_state": "running",
            "active_train_pid": live_pid,
            "active_train_age_min": 0.0,
        }

    # No active trainer process -> inspect most recent non-scratch run to detect PAUSED vs COMPLETED
    if not tdir.is_dir():
        return {}
    now = time.time()
    best_path: Path | None = None
    best_mtime = 0.0
    for cand in tdir.glob("*/log.jsonl"):
        if cand.parent.name.startswith("_"):
            continue
        try:
            mt = cand.stat().st_mtime
            if now - mt <= max_paused_age_s and mt > best_mtime:
                best_mtime = mt
                best_path = cand
        except OSError:
            continue
    if best_path is None:
        return {}
    lines = [ln for ln in best_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return {}
    rdir = best_path.parent
    info = parse_train_log_line(rdir.name, lines[-1], plan_line=_extract_plan_line(rdir))
    has_final = (rdir / "final" / "adapter_model.safetensors").is_file()
    step = info.get("active_train_step")
    tot = info.get("active_train_total")
    is_done = has_final or (step is not None and tot is not None and step >= tot)
    info.update(
        {
            "active_train_state": "completed" if is_done else "paused",
            "active_train_step": tot if (is_done and tot is not None) else step,
            "active_train_pid": None,
            "active_train_age_min": round(max(0.0, (now - best_mtime) / 60.0), 1),
            "active_train_eta_min": 0.0 if is_done else info.get("active_train_eta_min"),
        }
    )
    return info


def _find_local_active_service() -> str | None:
    """Detect any live inference/rollout/eval service (`basalt`, `rollout_rl`, `refinedml-eval`, `refinedml-teacher`)."""
    basalt_tags: list[str] = []
    others: list[str] = []
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            cmd = proc.info.get("cmdline") or []
            if not cmd:
                continue
            joined = " ".join(cmd)
            low = joined.lower()
            name = (proc.info.get("name") or "").lower()
            if name in ("ssh.exe", "ssh", "powershell.exe", "pwsh.exe", "cmd.exe", "bash", "sh"):
                continue
            if "basalt" in name or (name.startswith("python") and "basalt" in low and " serve" in low):
                m_cfg = re.search(r"--config\s+([^\s]+)", joined)
                tag = Path(m_cfg.group(1)).stem if m_cfg else ""
                if tag and tag not in basalt_tags:
                    basalt_tags.append(tag)
                elif not basalt_tags:
                    basalt_tags.append("serve")
            elif name.startswith("python") and "rollout_rl.py" in low:
                m_out = re.search(r"--out\s+([^\s]+)", joined)
                lbl = f"rollout ({Path(m_out.group(1)).stem[:24]})" if m_out else "rollout"
                if lbl not in others:
                    others.append(lbl)
            elif ("refinedml-eval" in name or (name.startswith("python") and "refinedml-eval" in low)) and "--suites" in low:
                m_api = re.search(r"--student-api\s+([^\s]+)", low)
                if m_api and not any(h in m_api.group(1) for h in ("127.0.0.1", "localhost", "::1")):
                    continue
                m_s = re.search(r"--suites\s+([^\s]+)", joined)
                lbl = f"eval ({m_s.group(1)[:28]})" if m_s else "eval"
                if lbl not in others:
                    others.append(lbl)
            elif name.startswith("python") and ("p4_teacher_spans.py" in low or "p4_judge.py" in low):
                lbl = "teacher-spans" if "spans" in low else "teacher-judge"
                if lbl not in others:
                    others.append(lbl)
        except Exception:
            continue
    if len(basalt_tags) > 1 and "serve" in basalt_tags:
        basalt_tags = [t for t in basalt_tags if t != "serve"]
    found = [f"basalt ({t})" for t in basalt_tags[:1]] + others
    return " + ".join(found[:2]) if found else None


def detect_live_eval_nodes(cfg: MultiNodeTopologyConfig) -> dict[str, tuple[str, float]]:
    """Map currently executing eval `task_id`s to `(node_id, proc_create_ts)` from running CLI commands."""
    suite_to_tasks: dict[str, list[str]] = {
        "agentic": ["gate-agentic"],
        "s0": ["eval-core-s0"],
        "core": ["eval-core-s0"],
        "euro6": ["eval-extra-stress"],
        "toolbatch": ["eval-extra-stress"],
        "translit": ["eval-extra-stress"],
        "rpgbatch": ["eval-extra-stress"],
        "cotstress": ["eval-extra-stress"],
        "mmlu": ["eval-code-mmlu"],
        "humaneval": ["eval-code-mmlu"],
        "pfgen": ["eval-pfgen-a", "eval-pfgen-b"],
        "pfgen-a": ["eval-pfgen-a"],
        "pfgen-b": ["eval-pfgen-b"],
        "jaclean": ["eval-jaclean-pp15", "eval-jaclean-pp0"],
        "jaclean-pp15": ["eval-jaclean-pp15"],
        "jaclean-pp0": ["eval-jaclean-pp0"],
        "ibench": ["eval-ibench", "eval-meme", "eval-sandglass", "eval-insttrans-a", "eval-insttrans-b"],
        "insttrans": ["eval-insttrans-a", "eval-insttrans-b", "eval-ibench"],
        "meme": ["eval-meme", "eval-ibench"],
        "sandglass": ["eval-sandglass", "eval-ibench"],
        "qe": ["eval-qe"],
        "metricx": ["eval-qe"],
    }
    local_gpu_id = next(
        (n.id for n in cfg.nodes if n.enabled and resolve_node_transport(n)[0] == "local"),
        None,
    )
    out: dict[str, tuple[str, float]] = {}
    for proc in psutil.process_iter(["name", "cmdline", "create_time"]):
        try:
            cmd = proc.info.get("cmdline") or []
            if not cmd:
                continue
            joined = " ".join(cmd)
            low = joined.lower()
            name = (proc.info.get("name") or "").lower()
            if name in ("ssh.exe", "ssh", "powershell.exe", "pwsh.exe", "cmd.exe", "bash", "sh"):
                continue
            if ("refinedml-eval" in name or "refinedml-eval" in low) and "--suites" in low:
                m_s = re.search(r"--suites\s+([^\s]+)", joined)
                m_api = re.search(r"--student-api\s+([^\s]+)", joined)
                if not m_s:
                    continue
                api = (m_api.group(1) if m_api else "http://127.0.0.1:8095/v1").lower()
                target_node: str | None = None
                if "127.0.0.1" in api or "localhost" in api:
                    target_node = local_gpu_id
                else:
                    for n in cfg.nodes:
                        m_tr, d_tr, _ = resolve_node_transport(n)
                        if m_tr == "ssh" and d_tr and d_tr.lower() in api:
                            target_node = n.id
                            break
                if not target_node:
                    continue
                cts = float(proc.info.get("create_time") or time.time())
                for sname in m_s.group(1).split(","):
                    for tid in suite_to_tasks.get(sname.strip().lower(), ()):
                        if tid not in out or cts < out[tid][1]:
                            out[tid] = (target_node, cts)
        except Exception:
            continue
    return out


def migrations_path() -> Path:
    return schedule_dir() / "migrations.json"


def load_task_migrations(run_name: str) -> dict[str, dict[str, Any]]:
    """Load persisted mid-task node migrations (`task_id -> migration_rec`) for `run_name`."""
    p = migrations_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(data, dict):
            return {}
        prefix = f"{run_name}:"
        out: dict[str, dict[str, Any]] = {}
        for k, v in data.items():
            if isinstance(k, str) and k.startswith(prefix) and isinstance(v, dict):
                out[k[len(prefix) :]] = v
        return out
    except Exception:
        return {}


def save_task_migration(run_name: str, task_id: str, rec: dict[str, Any]) -> None:
    """Persist a mid-task node handoff so the multi-segment timeline survives restarts and completion."""
    p = migrations_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    key = f"{run_name}:{task_id}"
    if data.get(key) == rec:
        return
    data[key] = rec
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------------------
# Cross-node GPU, UMA memory, power & training probe
# ---------------------------------------------------------------------------


def probe_node(node: NodeProfile, timeout_s: float = 5.0, local_node_override: str | None = None) -> NodeTelemetry:
    """Probe live GPU utilization, VRAM/UMA memory, power draw, temperature, and active training on one node."""
    ts_utc = _utc_now()
    mode, detail, eff_gpu_idx = resolve_node_transport(node, local_node_override=local_node_override)
    if mode == "offline":
        return NodeTelemetry(
            at_utc=ts_utc,
            node_id=node.id,
            label=node.label,
            online=False,
            error=detail,
        )
    if mode == "local":
        smi = shutil.which("nvidia-smi")
        if not smi:
            return NodeTelemetry(
                at_utc=ts_utc,
                node_id=node.id,
                label=node.label,
                online=False,
                error="nvidia-smi not found",
            )
        try:
            out = subprocess.check_output(
                [
                    smi,
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                timeout=timeout_s,
            )
        except Exception as exc:
            return NodeTelemetry(at_utc=ts_utc, node_id=node.id, label=node.label, online=False, error=str(exc))
        chosen: list[str] | None = None
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 8 and parts[0] == str(eff_gpu_idx):
                chosen = parts
                break
        if chosen is None:
            return NodeTelemetry(
                at_utc=ts_utc,
                node_id=node.id,
                label=node.label,
                online=False,
                error=f"GPU index {eff_gpu_idx} not found",
            )
        mem_used = _parse_float(chosen[3])
        mem_total = _parse_float(chosen[4])
        if mem_used is None or mem_total is None:
            vm = psutil.virtual_memory()
            mem_used = round(vm.used / (1024 * 1024), 1)
            mem_total = round(vm.total / (1024 * 1024), 1)
        train_info = _find_local_active_train()
        if train_info.get("active_train_state") in ("completed", "paused") and not any(
            c.startswith("train") for c in node.capabilities
        ):
            train_info = {}
        svc = _find_local_active_service()
        return NodeTelemetry(
            at_utc=ts_utc,
            node_id=node.id,
            label=node.label,
            online=True,
            gpu_name=chosen[1],
            gpu_util_pct=_parse_float(chosen[2]),
            mem_used_mib=mem_used,
            mem_total_mib=mem_total,
            power_w=_parse_float(chosen[5]),
            power_limit_w=_parse_float(chosen[6]) or node.tdp_w,
            temp_c=_parse_float(chosen[7]),
            active_service=svc,
            **train_info,
        )

    # SSH remote probe (single fast round-trip: nvidia-smi + UMA memory + live trainer PID + active service)
    host = detail
    workdir = node.remote_workdir or "."
    remote_script = (
        f"nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu "
        f"--format=csv,noheader,nounits 2>/dev/null | awk -F',' '$1+0=={eff_gpu_idx}{{print \"GPU|\"$0; exit}}'; "
        f'free -m 2>/dev/null | awk \'NR==2{{print "MEM|"$3"|"$2}}\'; '
        f'svc=$(pgrep -af "basalt.*serve|rollout_rl\\.py" 2>/dev/null | grep -v pgrep | head -n 1 || true); '
        f'if [ -n "$svc" ]; then '
        f'if echo "$svc" | grep -qi rollout_rl; then '
        f'outf=$(echo "$svc" | sed -n "s/.*--out \\([^ ]*\\).*/\\1/p"); '
        f'if [ -n "$outf" ]; then echo "SVC|rollout ($(basename "$outf" .jsonl))"; else echo "SVC|rollout"; fi; '
        f'else cfg=$(echo "$svc" | sed -n "s/.*--config \\([^ ]*\\).*/\\1/p"); '
        f'if [ -n "$cfg" ]; then echo "SVC|basalt ($(basename "$cfg" .json))"; else echo "SVC|basalt serve"; fi; fi; '
        f"fi; "
        f"cd {workdir} 2>/dev/null && "
        f'proc=$(pgrep -af "python.*train_(lora|mopd|rl)" 2>/dev/null | grep -v pgrep | head -n 1 || true); '
        f'if [ -n "$proc" ]; then '
        f"pid=$(echo \"$proc\" | awk '{{print $1}}'); "
        f'outarg=$(echo "$proc" | sed -n "s/.*--out \\([^ ]*\\).*/\\1/p"); '
        f'rdir="${{outarg:-}}"; '
        f'if [ -n "$rdir" ] && [ -f "$rdir/log.jsonl" ]; then '
        f'rname=$(basename "$rdir"); last=$(tail -n 1 "$rdir/log.jsonl" 2>/dev/null); '
        f'plan=$(grep -m 1 -h "the plan:" "$rdir/train.log" "$rdir/dry.log" 2>/dev/null | head -n 1 || true); '
        f'echo "STATE|running|$pid|0"; echo "PLAN|$plan"; echo "TRAIN|$rname|$last"; '
        f"else "
        f'rname=$(basename "${{rdir:-training}}"); '
        f'echo "STATE|running|$pid|0"; echo "TRAIN|$rname|"; '
        f"fi; "
        f"else "
        f'latest=$(ls -t runs/train/*/log.jsonl 2>/dev/null | grep -v "/_" | head -n 1 || true); '
        f'if [ -n "$latest" ]; then '
        f'age=$(( $(date +%s) - $(stat -c %Y "$latest" 2>/dev/null || echo 0) )); '
        f'if [ "$age" -le 21600 ]; then '
        f'rdir=$(dirname "$latest"); rname=$(basename "$rdir"); '
        f'last=$(tail -n 1 "$latest" 2>/dev/null); '
        f'plan=$(grep -m 1 -h "the plan:" "$rdir/train.log" "$rdir/dry.log" 2>/dev/null | head -n 1 || true); '
        f'st="paused"; [ -f "$rdir/final/adapter_model.safetensors" ] && st="completed"; '
        f'echo "STATE|$st||$age"; echo "PLAN|$plan"; echo "TRAIN|$rname|$last"; '
        f"fi; fi; fi"
    )
    out = ""
    last_err = ""
    for attempt in range(2):
        try:
            out = run_capture(
                [
                    resolve_ssh_bin(),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(max(2, timeout_s - 1))}",
                    host,
                    remote_script,
                ],
                timeout_s=timeout_s + 2.0,
                text=True,
                check=True,
            ).stdout
            last_err = ""
            break
        except subprocess.TimeoutExpired:
            last_err = f"SSH probe timed out ({timeout_s:.0f}s) on `{host}`"
        except subprocess.CalledProcessError as exc:
            last_err = f"SSH probe failed (exit {exc.returncode}) on `{host}`"
        except Exception as exc:
            last_err = f"SSH probe failed on `{host}`: {type(exc).__name__}"
        if attempt == 0:
            time.sleep(0.3)
    if last_err:
        cached = _LAST_GOOD_NODE_TEL.get(node.id)
        if cached is not None and (time.time() - cached[0]) <= 30.0:
            return cached[1].model_copy(update={"at_utc": ts_utc})
        return NodeTelemetry(at_utc=ts_utc, node_id=node.id, label=node.label, online=False, error=last_err)

    gpu_parts: list[str] | None = None
    mem_used: float | None = None
    mem_total: float | None = None
    plan_line = ""
    train_state = "idle"
    train_pid: int | None = None
    train_age_min: float | None = None
    train_info: dict[str, Any] = {}
    active_svc: str | None = None
    for ln in out.splitlines():
        if ln.startswith("GPU|"):
            gpu_parts = [p.strip() for p in ln[4:].split(",")]
        elif ln.startswith("SVC|"):
            active_svc = ln[4:].strip() or None
        elif ln.startswith("MEM|"):
            mp = ln.split("|")
            if len(mp) >= 3:
                mem_used = _parse_float(mp[1])
                mem_total = _parse_float(mp[2])
        elif ln.startswith("STATE|"):
            sp = ln.split("|")
            if len(sp) >= 4:
                if sp[1] in ("running", "paused", "completed", "idle"):
                    train_state = sp[1]
                train_pid = int(sp[2]) if sp[2].isdigit() else None
                age_s = _parse_float(sp[3])
                train_age_min = round(age_s / 60.0, 1) if age_s is not None else None
        elif ln.startswith("PLAN|"):
            plan_line = ln[5:].strip()
        elif ln.startswith("TRAIN|"):
            tp = ln.split("|", 2)
            if len(tp) >= 2 and tp[1]:
                train_info = parse_train_log_line(tp[1], tp[2] if len(tp) > 2 else "", plan_line=plan_line)
                step = train_info.get("active_train_step")
                tot = train_info.get("active_train_total")
                if train_state == "paused" and step is not None and tot is not None and step >= tot:
                    train_state = "completed"
                if train_state == "completed" and tot is not None:
                    train_info["active_train_step"] = tot
                    train_info["active_train_eta_min"] = 0.0
                train_info["active_train_state"] = train_state
                train_info["active_train_pid"] = train_pid
                train_info["active_train_age_min"] = train_age_min

    if gpu_parts is None or len(gpu_parts) < 8:
        return NodeTelemetry(
            at_utc=ts_utc,
            node_id=node.id,
            label=node.label,
            online=False,
            error="Remote nvidia-smi returned no matching GPU row",
        )
    g_used = _parse_float(gpu_parts[3])
    g_total = _parse_float(gpu_parts[4])
    tel = NodeTelemetry(
        at_utc=ts_utc,
        node_id=node.id,
        label=node.label,
        online=True,
        gpu_name=gpu_parts[1],
        gpu_util_pct=_parse_float(gpu_parts[2]),
        mem_used_mib=g_used if g_used is not None else mem_used,
        mem_total_mib=g_total if g_total is not None else mem_total,
        power_w=_parse_float(gpu_parts[5]),
        power_limit_w=_parse_float(gpu_parts[6]) or node.tdp_w,
        temp_c=_parse_float(gpu_parts[7]),
        active_service=active_svc,
        **train_info,
    )
    _LAST_GOOD_NODE_TEL[node.id] = (time.time(), tel)
    return tel


def probe_all_nodes(cfg: MultiNodeTopologyConfig, timeout_s: float = 5.0) -> list[NodeTelemetry]:
    """Probe all topology nodes concurrently in deterministic config order."""
    if len(cfg.nodes) == 1:
        return [probe_node(cfg.nodes[0], timeout_s=timeout_s)]
    with ThreadPoolExecutor(max_workers=len(cfg.nodes)) as pool:
        futs = [pool.submit(probe_node, n, timeout_s) for n in cfg.nodes]
        return [f.result() for f in futs]


# ---------------------------------------------------------------------------
# Persistent Cumulative Energy Ledger (trapezoidal Wh / kWh integration)
# ---------------------------------------------------------------------------


class EnergyMeter:
    """Thread-safe persistent power sampler & trapezoidal Wh/kWh integrator backed by `runs/schedule/energy.jsonl`."""

    def __init__(self, log_path: Path | None = None, max_gap_s: float = 180.0) -> None:
        self.log_path = log_path or energy_log_path()
        self.max_gap_s = max_gap_s
        self._lock = threading.Lock()
        self._last_by_node: dict[str, tuple[float, float]] = {}
        self._bootstrap_last()

    def _bootstrap_last(self) -> None:
        if not self.log_path.is_file():
            return
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        for ln in lines[-200:]:
            if not ln.strip():
                continue
            try:
                s = EnergySample.model_validate_json(ln)
                self._last_by_node[s.node_id] = (s.ts, s.power_w)
            except Exception:
                continue

    def record(
        self,
        telemetries: list[NodeTelemetry],
        *,
        run_name: str = "",
        task_id: str = "",
        now_ts: float | None = None,
    ) -> list[EnergySample]:
        ts = time.time() if now_ts is None else now_ts
        at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
        emitted: list[EnergySample] = []
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                for t in telemetries:
                    if not t.online or t.power_w is None:
                        continue
                    cur_w = max(0.0, float(t.power_w))
                    prev = self._last_by_node.get(t.node_id)
                    dt_s = 0.0
                    energy_wh = 0.0
                    if prev is not None:
                        delta = ts - prev[0]
                        if 0.0 < delta <= self.max_gap_s:
                            dt_s = round(delta, 3)
                            energy_wh = round(((prev[1] + cur_w) * 0.5) * (delta / 3600.0), 6)
                    self._last_by_node[t.node_id] = (ts, cur_w)
                    eff_run = run_name or (t.active_train_run or "")
                    sample = EnergySample(
                        at_utc=at_utc,
                        ts=round(ts, 3),
                        node_id=t.node_id,
                        power_w=round(cur_w, 2),
                        gpu_util_pct=t.gpu_util_pct,
                        mem_used_mib=t.mem_used_mib,
                        temp_c=t.temp_c,
                        dt_s=dt_s,
                        energy_wh=energy_wh,
                        source="nvidia-smi",
                        run_name=eff_run,
                        task_id=task_id,
                    )
                    fh.write(sample.model_dump_json() + "\n")
                    emitted.append(sample)
        return emitted

    def load_samples(self) -> list[EnergySample]:
        if not self.log_path.is_file():
            return []
        out: list[EnergySample] = []
        for ln in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                out.append(EnergySample.model_validate_json(ln))
            except Exception:
                continue
        return out

    def summarize(
        self,
        telemetries: list[NodeTelemetry] | None = None,
        *,
        session_start_ts: float | None = None,
        kwh_rate: float = 0.0,
        currency: str = "KRW",
    ) -> EnergySummary:
        samples = self.load_samples()
        today_prefix = datetime.now().strftime("%Y-%m-%d")
        total_wh = 0.0
        today_wh = 0.0
        session_wh = 0.0
        by_node: dict[str, float] = defaultdict(float)
        by_run: dict[str, float] = defaultdict(float)
        dt_by_node: dict[str, float] = defaultdict(float)
        bucket_nodes: dict[int, dict[str, float]] = defaultdict(dict)

        for s in samples:
            total_wh += s.energy_wh
            by_node[s.node_id] += s.energy_wh
            dt_by_node[s.node_id] += s.dt_s
            if s.run_name:
                by_run[s.run_name] += s.energy_wh
            local_day = datetime.fromtimestamp(s.ts).strftime("%Y-%m-%d")
            if local_day == today_prefix:
                today_wh += s.energy_wh
            if session_start_ts is not None and s.ts >= session_start_ts:
                session_wh += s.energy_wh
            # Deduplicate per-node within each 5s bucket so overlapping samplers never double-count peak W
            bucket = int(s.ts // 5)
            bucket_nodes[bucket][s.node_id] = s.power_w

        metered_s = max(dt_by_node.values(), default=0.0)
        avg_w = (total_wh / (metered_s / 3600.0)) if metered_s > 0 else 0.0
        peak_w = max((sum(d.values()) for d in bucket_nodes.values()), default=0.0)

        by_node_live_w: dict[str, float] = {}
        live_cluster_w = 0.0
        inferred_active_wh = 0.0
        for t in telemetries or []:
            if t.online and t.power_w is not None:
                by_node_live_w[t.node_id] = round(t.power_w, 1)
                live_cluster_w += t.power_w
                if (
                    t.active_train_run
                    and t.active_train_state == "running"
                    and t.active_train_elapsed_min
                    and t.active_train_elapsed_min > 0
                ):
                    metered_run = by_run.get(t.active_train_run, 0.0)
                    est_total_run = (t.active_train_elapsed_min / 60.0) * t.power_w
                    inferred_active_wh += max(0.0, est_total_run - metered_run)

        pid = meter_status()
        return EnergySummary(
            total_wh=round(total_wh, 2),
            total_kwh=round(total_wh / 1000.0, 4),
            today_wh=round(today_wh, 2),
            session_wh=round(session_wh, 2),
            live_cluster_w=round(live_cluster_w, 1),
            avg_power_w=round(avg_w, 1),
            peak_power_w=round(peak_w, 1),
            sample_count=len(samples),
            metered_hours=round(metered_s / 3600.0, 3),
            by_node_wh={k: round(v, 2) for k, v in sorted(by_node.items())},
            by_node_live_w=by_node_live_w,
            by_run_wh={k: round(v, 2) for k, v in sorted(by_run.items())},
            inferred_active_wh=round(inferred_active_wh, 1),
            kwh_rate=max(0.0, kwh_rate),
            currency=currency,
            meter_pid=pid,
            meter_active=pid is not None,
        )

    def recent_power_series(self, limit: int = 40) -> list[dict[str, Any]]:
        samples = self.load_samples()
        if not samples:
            return []
        buckets: dict[int, dict[str, Any]] = {}
        for s in samples[-limit * 4 :]:
            b = int(s.ts // 5)
            row = buckets.setdefault(b, {"ts": s.ts, "at_utc": s.at_utc, "total_w": 0.0, "nodes": {}})
            row["nodes"][s.node_id] = s.power_w
            row["total_w"] = round(sum(row["nodes"].values()), 1)
        ordered = [buckets[k] for k in sorted(buckets.keys())]
        return ordered[-limit:]


# ---------------------------------------------------------------------------
# Background Continuous Energy Meter (in-process thread + detached CLI daemon)
# ---------------------------------------------------------------------------


class EnergyMeterThread(threading.Thread):
    """Lightweight background power logger automatically attached during `refinedml-schedule run`."""

    def __init__(
        self,
        cfg: MultiNodeTopologyConfig,
        *,
        run_name: str = "",
        interval_s: float = 10.0,
        meter: EnergyMeter | None = None,
    ) -> None:
        super().__init__(daemon=True, name="refinedml-energy-meter")
        self.cfg = cfg
        self.run_name = run_name
        self.interval_s = max(2.0, interval_s)
        self.meter = meter or EnergyMeter()
        self.current_task_id: str = ""
        self._stop_ev = threading.Event()

    def stop(self) -> None:
        self._stop_ev.set()

    def run(self) -> None:
        while not self._stop_ev.is_set():
            try:
                tels = probe_all_nodes(self.cfg, timeout_s=min(5.0, self.interval_s))
                self.meter.record(tels, run_name=self.run_name, task_id=self.current_task_id)
            except Exception:
                pass
            self._stop_ev.wait(self.interval_s)


def meter_status() -> int | None:
    """Return active background energy meter PID if alive, else None."""
    pp = meter_pid_path()
    if not pp.is_file():
        return None
    try:
        pid = int(pp.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    if not psutil.pid_exists(pid):
        return None
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        cmd = " ".join(proc.cmdline()).lower()
        if "dashboard" in cmd or "meter-worker" in cmd or "refinedml" in cmd:
            return pid
    except Exception:
        return None
    return None


def start_meter_daemon(topology: Path, interval_s: float = 10.0) -> int:
    """Launch a detached background energy meter process that keeps logging even when dashboard detaches."""
    existing = meter_status()
    if existing is not None:
        return existing
    pp = meter_pid_path()
    pp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "refinedml.dashboard",
        "meter-worker",
        "--topology",
        str(resolve_path(topology)),
        "--interval",
        str(max(2.0, interval_s)),
    ]
    kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008
        )
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    pp.write_text(f"{proc.pid}\n", encoding="utf-8")
    return proc.pid


def stop_meter_daemon() -> bool:
    """Stop detached background energy meter if running."""
    pid = meter_status()
    pp = meter_pid_path()
    if pid is None:
        if pp.is_file():
            pp.unlink(missing_ok=True)
        return False
    try:
        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except psutil.TimeoutExpired:
            proc.kill()
    except Exception:
        pass
    pp.unlink(missing_ok=True)
    return True


# ---------------------------------------------------------------------------
# Snapshot collector (shared by TUI and Web UI)
# ---------------------------------------------------------------------------


def _load_active_schedule_state(
    cfg: MultiNodeTopologyConfig,
    run_name: str | None,
) -> tuple[ScheduleRunState | None, bool]:
    """Load saved schedule state (explicit `run_name`, active running state, or matching topology state)."""
    sdir = schedule_dir()
    if run_name:
        for cand_name in dict.fromkeys((run_name, _base_pipeline_run_name(run_name))):
            if not cand_name:
                continue
            sp = sdir / f"{cand_name}.state.json"
            if sp.is_file():
                return ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8")), True
        return None, False
    if sdir.is_dir():
        cands = sorted(sdir.glob("*.state.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        parsed: list[ScheduleRunState] = []
        for sp in cands:
            try:
                parsed.append(ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8")))
            except Exception:
                continue
        # 1. Prefer any actively running schedule regardless of topology
        for st in parsed:
            if st.status == "running":
                return st, True
        # 2. Prefer the most recent state belonging to the currently loaded topology
        for st in parsed:
            if st.topology_name == cfg.topology.name:
                return st, True
    return None, False


def _load_recent_history(limit: int = 8) -> list[HistoryRecord]:
    hp = schedule_dir() / "history.jsonl"
    if not hp.is_file():
        return []
    recs: list[HistoryRecord] = []
    for ln in hp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            recs.append(HistoryRecord.model_validate_json(ln))
        except Exception:
            continue
    return recs[-limit:]


def eval_tag_for_run(run_name: str) -> str:
    """Resolve the eval tag for a training run name (`r1a -> r1a0`, `p4zg -> p4zgh0`, etc.)."""
    if not run_name:
        return ""
    if run_name[-1].isdigit():
        return run_name
    ev_dir = resolve_path("runs/eval")
    # Check existing scorecard markers or runs_agentic/runs.jsonl for `<run>0` vs `<run>h0`
    for cand in (f"{run_name}0", f"{run_name}h0"):
        if (ev_dir / f"scorecard-{cand}.done").is_file():
            return cand
        if resolve_path(f"runs/ext/pfgen-bench/result/p4-{cand}").is_dir():
            return cand
        if _count_jsonl_tag(ev_dir / "runs.jsonl", cand) > 0:
            return cand
    return f"{run_name}0"


_MT_RUN_RE = re.compile(
    r"^([A-Za-z0-9-]+?)_(t1|t2|mopd|oapl|rl_oapl)(?:_([A-Za-z0-9-]+))?$",
    re.IGNORECASE,
)


def _base_pipeline_run_name(run_name: str) -> str:
    """Strip multi-teacher stage suffixes (`_t1*`, `_t2*`, `_mopd*`, `_oapl*`, `_rl_oapl*`) to get pipeline base."""
    raw = (run_name or "").strip()
    m = _MT_RUN_RE.match(raw)
    if m:
        return m.group(1)
    return re.sub(r"_(?:t1|t2|mopd_r\d+|mopd|oapl)$", "", raw)


def detect_mopd_pipeline(run_name: str = "") -> dict[str, Any]:
    """Inspect 3-Stage MOPD + OAPL pipeline artifacts (`runs/pipeline/<base>/` and specialist/fused checkpoints)."""
    pipe_root = resolve_path("runs/pipeline")
    train_root = resolve_path("runs/train")
    base = _base_pipeline_run_name(run_name)
    pipe_dir = (pipe_root / base) if base else None
    if (pipe_dir is None or not pipe_dir.is_dir()) and pipe_root.is_dir():
        cands = sorted(
            (d for d in pipe_root.iterdir() if d.is_dir() and not d.name.startswith("_")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if cands:
            pipe_dir = cands[0]
            base = pipe_dir.name
    if pipe_dir is None or not pipe_dir.is_dir():
        return {}

    def _cnt(p: Path) -> int:
        if not p.is_file():
            return 0
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                return sum(1 for ln in fh if ln.strip())
        except OSError:
            return 0

    def _has_final(sub: str) -> bool:
        return (train_root / f"{base}_{sub}" / "final" / "adapter_model.safetensors").is_file()

    p_mopd = _cnt(pipe_dir / "prompts_mopd.jsonl")
    r_m1 = _cnt(pipe_dir / "rollouts_mopd_r1.jsonl")
    r_m2 = _cnt(pipe_dir / "rollouts_mopd_r2.jsonl")
    p_oapl = _cnt(pipe_dir / "prompts_oapl.jsonl")
    r_oapl = _cnt(pipe_dir / "rollouts_oapl.jsonl")
    oapl_contrast = 0
    oapl_file = pipe_dir / "rollouts_oapl.jsonl"
    if oapl_file.is_file():
        try:
            for ln in oapl_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                g = json.loads(ln)
                rews = [float(x.get("reward", 0.0)) for x in (g.get("rollouts") or [])]
                if len(rews) >= 2 and (max(rews) - min(rews)) > 1e-4:
                    oapl_contrast += 1
        except Exception:
            pass
    if p_mopd == 0 and p_oapl == 0 and r_m1 == 0 and r_oapl == 0:
        return {}
    return {
        "pipeline_run": base,
        "t1_done": _has_final("t1"),
        "t2_done": _has_final("t2"),
        "mopd_r1_done": _has_final("mopd_r1"),
        "mopd_r2_done": _has_final("mopd_r2"),
        "oapl_done": _has_final("oapl"),
        "prompts_mopd": p_mopd,
        "rollouts_mopd_r1": r_m1,
        "rollouts_mopd_r2": r_m2,
        "prompts_oapl": p_oapl,
        "rollouts_oapl": r_oapl,
        "oapl_contrast": oapl_contrast,
    }


def _infer_train_mode(run_name: str, last_rec: dict[str, Any] | None = None) -> str:
    if isinstance(last_rec, dict):
        algo = str(last_rec.get("algo") or "").lower()
        if algo == "mopd" or "dom_gap" in last_rec or "abs_gap" in last_rec:
            return "MOPD"
        if algo == "oapl" or "delta_abs" in last_rec:
            return "OAPL"
    low = (run_name or "").lower()
    if "mopd" in low:
        return "MOPD"
    if "oapl" in low or "_rl" in low:
        return "OAPL"
    return "SFT"


def list_available_runs(
    tels: list[NodeTelemetry] | None = None,
    catalog: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """List live + historical non-scratch training rounds (local + remote catalog) newest-first."""
    skip_prefixes = ("_", "bench", "smoke", "profile")
    runs_by_name: dict[str, dict[str, Any]] = {}

    # 1. Include any live/paused/completed run detected on remote or local nodes
    for t in tels or []:
        rname = t.active_train_run or ""
        if not rname or any(rname.startswith(p) for p in skip_prefixes):
            continue
        runs_by_name[rname] = {
            "run_name": rname,
            "state": t.active_train_state or "running",
            "mode": _infer_train_mode(rname),
            "eval_tag": eval_tag_for_run(rname),
            "steps": t.active_train_step,
            "total_steps": t.active_train_total,
            "mtime": time.time() + (1000.0 if t.active_train_state == "running" else 0.0),
        }

    # 2. Merge discovered local + remote training catalog (gives full visibility of Spark T1/T2/MOPD/OAPL runs)
    for rname, ent in (catalog or {}).items():
        if not rname or any(rname.startswith(p) for p in skip_prefixes):
            continue
        if rname in runs_by_name and runs_by_name[rname]["state"] == "running":
            continue
        algo = str(ent.get("algo") or "sft").upper()
        runs_by_name[rname] = {
            "run_name": rname,
            "state": str(ent.get("state") or "completed"),
            "mode": algo,
            "eval_tag": eval_tag_for_run(rname),
            "steps": ent.get("step"),
            "total_steps": ent.get("of"),
            "mtime": float(ent.get("mtime") or 0.0),
        }

    # 3. Scan local `$REFINEDML_DATA_DIR/runs/train/*/log.jsonl` for any runs not already in catalog
    tdir = resolve_path("runs/train")
    if tdir.is_dir():
        for lp in tdir.glob("*/log.jsonl"):
            rname = lp.parent.name
            if any(rname.startswith(p) for p in skip_prefixes):
                continue
            if rname in runs_by_name:
                continue
            try:
                mt = lp.stat().st_mtime
                lines = [ln for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                last_rec = json.loads(lines[-1]) if lines else {}
            except Exception:
                continue
            has_final = (lp.parent / "final" / "adapter_model.safetensors").is_file()
            step = last_rec.get("step") if isinstance(last_rec, dict) else None
            tot = last_rec.get("of") if isinstance(last_rec, dict) else None
            st = "completed" if (has_final or (step and tot and step >= tot)) else "paused"
            runs_by_name[rname] = {
                "run_name": rname,
                "state": st,
                "mode": _infer_train_mode(rname, last_rec if isinstance(last_rec, dict) else None),
                "eval_tag": eval_tag_for_run(rname),
                "steps": step,
                "total_steps": tot,
                "mtime": mt,
            }

    ordered = sorted(runs_by_name.values(), key=lambda x: float(x.get("mtime") or 0.0), reverse=True)
    for row in ordered:
        row.pop("mtime", None)
    return ordered


def _historical_train_telemetry(cfg: MultiNodeTopologyConfig, run_name: str) -> list[NodeTelemetry]:
    """Synthesize completed/paused training telemetry for a historical round so its Gantt renders truthfully."""
    rdir = resolve_path(f"runs/train/{run_name}")
    lp = rdir / "log.jsonl"
    if not lp.is_file():
        return []
    try:
        lines = [ln for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return []
    if not lines:
        return []
    info = parse_train_log_line(run_name, lines[-1], plan_line=_extract_plan_line(rdir))
    has_final = (rdir / "final" / "adapter_model.safetensors").is_file()
    step = info.get("active_train_step")
    tot = info.get("active_train_total")
    is_done = has_final or (step is not None and tot is not None and step >= tot)
    train_node = next((n.id for n in cfg.nodes if "train" in n.capabilities), cfg.nodes[0].id if cfg.nodes else "local")
    return [
        NodeTelemetry(
            at_utc=_utc_now(),
            node_id=train_node,
            label=train_node,
            online=True,
            active_train_run=run_name,
            active_train_state="completed" if is_done else "paused",
            active_train_step=tot if (is_done and tot is not None) else step,
            active_train_total=tot,
            active_train_loss=info.get("active_train_loss"),
            active_train_kl=info.get("active_train_kl"),
            active_train_tok_s=info.get("active_train_tok_s"),
            active_train_elapsed_min=info.get("active_train_elapsed_min"),
            active_train_eta_min=0.0 if is_done else info.get("active_train_eta_min"),
        )
    ]


_JSONL_TAG_CACHE: dict[str, tuple[float, int, dict[str, tuple[int, float]]]] = {}


def _count_jsonl_tag_stats(path: Path, tag: str) -> tuple[int, float]:
    """Fast mtime+size-cached `(count, sum_seconds)` for rows belonging to `tag` in an eval JSONL file."""
    if not path.is_file() or not tag:
        return 0, 0.0
    try:
        st = path.stat()
    except OSError:
        return 0, 0.0
    key = str(path)
    cached = _JSONL_TAG_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime and cached[1] == st.st_size:
        return cached[2].get(tag, (0, 0.0))
    counts: dict[str, int] = defaultdict(int)
    secs: dict[str, float] = defaultdict(float)
    rx_tag = re.compile(r'"tag"\s*:\s*"([^"]+)"')
    rx_sec = re.compile(r'"seconds"\s*:\s*([0-9.]+)')
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                m = rx_tag.search(ln)
                if m:
                    t = m.group(1)
                    counts[t] += 1
                    ms = rx_sec.search(ln)
                    if ms:
                        secs[t] += float(ms.group(1))
    except OSError:
        return 0, 0.0
    merged = {t: (counts[t], secs[t]) for t in counts}
    _JSONL_TAG_CACHE[key] = (st.st_mtime, st.st_size, merged)
    return merged.get(tag, (0, 0.0))


def _count_jsonl_tag(path: Path, tag: str) -> int:
    return _count_jsonl_tag_stats(path, tag)[0]


def _agentic_suite_total(filename: str, default: int) -> int:
    """Return actual task count of an agentic eval suite JSONL (cached in-process via lightweight line count)."""
    p = Path("data/eval_suites") / filename
    if not p.is_file():
        p = Path(__file__).resolve().parent.parent / "data" / "eval_suites" / filename
    try:
        if p.is_file():
            cnt = sum(1 for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            if cnt > 0:
                return cnt
    except OSError:
        pass
    return default


def detect_eval_progress(run_name: str, eval_tag: str | None = None) -> dict[str, dict[str, Any]]:
    """Inspect local eval/merge/teacher artifacts for `eval_tag` with real per-step elapsed & projected duration."""
    if not run_name or run_name.startswith("_"):
        return {}
    tag = eval_tag or eval_tag_for_run(run_name)
    ev_dir = resolve_path("runs/eval")
    rec_dir = resolve_path("runs/records")
    ext_pf = resolve_path(f"runs/ext/pfgen-bench/result/p4-{tag}")
    out: dict[str, dict[str, Any]] = {}
    now = time.time()

    def _entry(
        done: int,
        total: int,
        detail: str,
        *,
        active_hint: bool = False,
        elapsed_min: float | None = None,
        projected_min: float | None = None,
    ) -> dict[str, Any]:
        pct = round(100.0 * min(done, total) / max(1, total), 1)
        if done >= total and total > 0:
            st = "done"
            if elapsed_min is not None and projected_min is None:
                projected_min = elapsed_min
        elif done > 0 or active_hint:
            st = "running"
            if elapsed_min is not None and projected_min is None and done > 0 and total > 0:
                projected_min = round(max(elapsed_min + 0.5, elapsed_min * (total / done)), 1)
            if elapsed_min is not None and projected_min is not None and projected_min > 0:
                pct = round(max(1.0, min(99.5, 100.0 * elapsed_min / projected_min)), 1)
        else:
            st = "pending"
        return {
            "status": st,
            "progress_pct": pct,
            "done": min(done, total),
            "total": total,
            "detail": detail,
            "elapsed_min": round(elapsed_min, 1) if elapsed_min is not None else None,
            "projected_min": round(projected_min, 1) if projected_min is not None else None,
        }

    pipe_info = detect_mopd_pipeline(run_name)
    if pipe_info:
        if pipe_info.get("prompts_mopd", 0) > 0:
            if pipe_info.get("rollouts_mopd_r1", 0) > 0:
                out["rollout-mopd-r1"] = _entry(
                    pipe_info["rollouts_mopd_r1"],
                    pipe_info["prompts_mopd"],
                    f"mopd-r1:{pipe_info['rollouts_mopd_r1']}/{pipe_info['prompts_mopd']}",
                )
            if pipe_info.get("rollouts_mopd_r2", 0) > 0:
                out["rollout-mopd-r2"] = _entry(
                    pipe_info["rollouts_mopd_r2"],
                    pipe_info["prompts_mopd"],
                    f"mopd-r2:{pipe_info['rollouts_mopd_r2']}/{pipe_info['prompts_mopd']}",
                )
        if pipe_info.get("prompts_oapl", 0) > 0 and pipe_info.get("rollouts_oapl", 0) > 0:
            out["rollout-oapl"] = _entry(
                pipe_info["rollouts_oapl"],
                pipe_info["prompts_oapl"],
                f"oapl:{pipe_info['rollouts_oapl']}/{pipe_info['prompts_oapl']} (ct={pipe_info['oapl_contrast']})",
            )

    ag_tot = _agentic_suite_total("tasks_agentic_eval.jsonl", 36)
    ag70_tot = _agentic_suite_total("tasks_agentic_70k.jsonl", 8)
    ag_n, ag_sec = _count_jsonl_tag_stats(ev_dir / "runs_agentic.jsonl", tag)
    if ag_n > 0:
        ag_el = round(max(0.5, (ag_sec / 4.0) / 60.0), 1) if ag_sec > 0 else None
        out["gate-agentic"] = _entry(ag_n, ag_tot, f"{ag_n}/{ag_tot}", elapsed_min=ag_el)
    ag70_n, ag70_sec = _count_jsonl_tag_stats(ev_dir / "runs_agentic_70k.jsonl", tag)
    if ag70_n > 0:
        ag70_el = round(max(0.5, (ag70_sec / 2.0) / 60.0), 1) if ag70_sec > 0 else None
        out["gate-agentic-70k"] = _entry(ag70_n, ag70_tot, f"{ag70_n}/{ag70_tot}", elapsed_min=ag70_el)

    # The core and extra-stress suites run `--workers {student_workers}` (12 on both nodes); per-row `seconds`
    # sum to worker-seconds, so elapsed wall time is the sum over the worker count.
    core_n, core_sec = _count_jsonl_tag_stats(ev_dir / "runs.jsonl", tag)
    if core_n > 0:
        core_el = round(max(0.05, (core_sec / 12.0) / 60.0), 2) if core_sec > 0 else None
        out["eval-core-s0"] = _entry(core_n, 1106, f"{core_n}/1106", elapsed_min=core_el)

    ex_e6, s_e6 = _count_jsonl_tag_stats(ev_dir / "runs_euro6.jsonl", tag)
    ex_tb, s_tb = _count_jsonl_tag_stats(ev_dir / "runs_toolbatch.jsonl", tag)
    ex_tl, s_tl = _count_jsonl_tag_stats(ev_dir / "runs_translit.jsonl", tag)
    ex_rp, s_rp = _count_jsonl_tag_stats(ev_dir / "runs_rpgbatch.jsonl", tag)
    ex_cs, s_cs = _count_jsonl_tag_stats(ev_dir / "runs_cotstress.jsonl", tag)
    # Individual distributed suite progress keys (for split topologies: eval-euro6/toolbatch/translit/rpgbatch/cotstress)
    for tid_ex, cnt_ex, tot_ex, sec_ex, lbl_ex in (
        ("eval-euro6", ex_e6, 162, s_e6, "euro6"),
        ("eval-toolbatch", ex_tb, 24, s_tb, "toolbatch"),
        ("eval-translit", ex_tl, 48, s_tl, "translit"),
        ("eval-rpgbatch", ex_rp, 12, s_rp, "rpgbatch"),
        ("eval-cotstress", ex_cs, 6, s_cs, "cotstress"),
    ):
        if cnt_ex > 0:
            w_eff = min(12.0, float(tot_ex))
            el_ex = round(max(0.05, (sec_ex / w_eff) / 60.0), 2) if sec_ex > 0 else None
            out[tid_ex] = _entry(cnt_ex, tot_ex, f"{lbl_ex}:{cnt_ex}/{tot_ex}", elapsed_min=el_ex)
    ex_tot = ex_e6 + ex_tb + ex_tl + ex_rp + ex_cs
    if ex_tot > 0:
        # Weight the 5 extra suites by empirical wall-clock share (toolbatch/rpgbatch/cotstress are 5-10x slower
        # per item than euro6; translit/rpgbatch/cotstress also omit per-row `seconds` in JSONL).
        ex_w_frac = (
            0.44 * min(1.0, ex_e6 / 162.0)
            + 0.22 * min(1.0, ex_tb / 24.0)
            + 0.09 * min(1.0, ex_tl / 48.0)
            + 0.16 * min(1.0, ex_rp / 12.0)
            + 0.09 * min(1.0, ex_cs / 6.0)
        )
        ex_sec = s_e6 + s_tb + s_tl + s_rp + s_cs
        ex_el: float | None = round(max(0.05, (ex_sec / 12.0) / 60.0), 2) if ex_sec > 0 else None
        p_tb, p_cs = ev_dir / "runs_toolbatch.jsonl", ev_dir / "runs_cotstress.jsonl"
        p_tl, p_rp = ev_dir / "runs_translit.jsonl", ev_dir / "runs_rpgbatch.jsonl"
        # Once translit/rpgbatch/cotstress start, add their elapsed wall-clock past toolbatch completion
        if ex_el is not None and (ex_tl + ex_rp + ex_cs) > 0 and p_tb.is_file():
            tb_mt = p_tb.stat().st_mtime
            tail_mt = max((p.stat().st_mtime for p in (p_tl, p_rp, p_cs) if p.is_file()), default=tb_mt)
            if ex_tot >= 252 and tail_mt > tb_mt:
                tail_m = min(60.0, (tail_mt - tb_mt) / 60.0)
                ex_el = round(ex_el + tail_m, 1)
            elif ex_tot < 252:
                tail_m = max(0.0, min(60.0, (now - tb_mt) / 60.0))
                ex_el = round(ex_el + tail_m, 1)
        ex_proj: float | None = None
        if ex_el is not None and ex_tot < 252 and ex_w_frac >= 0.03:
            ex_proj = round(max(ex_el + 0.5, ex_el / ex_w_frac), 1)
        elif ex_tot >= 252:
            ex_proj = ex_el
        ex_entry = _entry(
            ex_tot,
            252,
            f"e6:{ex_e6} tb:{ex_tb} tl:{ex_tl} rpg:{ex_rp} cs:{ex_cs}",
            elapsed_min=ex_el,
            projected_min=ex_proj,
        )
        if ex_tot < 252:
            ex_entry["progress_pct"] = round(min(99.5, 100.0 * ex_w_frac), 1)
        out["eval-extra-stress"] = ex_entry

    mm_p = rec_dir / f"mmlu2-{tag}.json"
    he_p = rec_dir / f"humaneval-{tag}.json"
    gs_p = rec_dir / f"think-{tag}.json"
    mm_ok, he_ok, gs_ok = int(mm_p.is_file()), int(he_p.is_file()), int(gs_p.is_file())
    if he_ok:
        out["eval-humaneval"] = _entry(1, 1, "humaneval:1/1")
    if mm_ok:
        out["eval-mmlu"] = _entry(1, 1, "mmlu:1/1")
    if gs_ok:
        out["eval-gsm8k"] = _entry(1, 1, "gsm8k:1/1")
    if mm_ok + he_ok + gs_ok > 0:
        cm_el: float | None = None
        if mm_ok and he_ok:
            span_m = (he_p.stat().st_mtime - mm_p.stat().st_mtime) / 60.0
            if 1.0 <= span_m <= 180.0:
                cm_el = round(span_m + 1.8, 1)
        out["eval-code-mmlu"] = _entry(mm_ok + he_ok, 2, f"mmlu:{mm_ok}/1 he:{he_ok}/1", elapsed_min=cm_el)

    pf_trials_list = sorted(ext_pf.glob("*/trial_*.jsonl"), key=lambda p: p.stat().st_mtime) if ext_pf.is_dir() else []
    pf_subdirs = [d for d in ext_pf.iterdir() if d.is_dir()] if ext_pf.is_dir() else []
    pf_started = bool(pf_subdirs)
    if pf_trials_list or pf_started:
        def _trial_num(p: Path) -> int:
            m = re.search(r"trial_(\d+)\.jsonl$", p.name)
            return int(m.group(1)) if m else 0

        a_files = sorted([p for p in pf_trials_list if 1 <= _trial_num(p) <= 15], key=lambda p: p.stat().st_mtime)
        b_files = sorted([p for p in pf_trials_list if 16 <= _trial_num(p) <= 30], key=lambda p: p.stat().st_mtime)
        t0_dir = float(min(pf_subdirs[0].stat().st_ctime, pf_subdirs[0].stat().st_mtime)) if pf_subdirs else 0.0

        b_start_ref = 0.0
        if b_files:
            first_b_mt = float(b_files[0].stat().st_mtime)
            if len(a_files) >= 15 and 0.0 <= (first_b_mt - float(a_files[-1].stat().st_mtime)) <= 180.0:
                b_start_ref = float(a_files[-1].stat().st_mtime)
            elif len(b_files) >= 2:
                # Estimate shard-B start from observed inter-trial cadence instead of an unrelated earlier shard-A finish.
                span_b = max(10.0, float(b_files[-1].stat().st_mtime) - first_b_mt)
                per_t = span_b / max(1, len(b_files) - 1)
                b_start_ref = max(0.0, first_b_mt - per_t)
            else:
                b_start_ref = max(0.0, first_b_mt - 30.0)

        for shard_id, sfiles, lbl_rng, start_ref in (
            ("eval-pfgen-a", a_files, "1..15", t0_dir),
            ("eval-pfgen-b", b_files, "16..30", b_start_ref),
        ):
            n_s = len(sfiles)
            if n_s == 0 and not (shard_id == "eval-pfgen-a" and pf_started):
                continue
            s_el: float | None = None
            s_proj: float | None = None
            det = f"pfgen {lbl_rng}:{n_s}/15"
            if start_ref > 0:
                if n_s >= 15:
                    s_el = round(max(1.0, (sfiles[-1].stat().st_mtime - start_ref) / 60.0), 1)
                    s_proj = s_el
                    det = f"pfgen {lbl_rng}:15/15 ({s_el:.0f}m)"
                elif n_s > 0:
                    last_mt = sfiles[-1].stat().st_mtime
                    wall_el = max(0.5, (now - start_ref) / 60.0)
                    if n_s >= 3:
                        win = min(3, n_s - 1)
                        gap_m = max(0.25, (sfiles[-1].stat().st_mtime - sfiles[-1 - win].stat().st_mtime) / 60.0 / win)
                    else:
                        gap_m = max(0.3, (last_mt - start_ref) / 60.0 / n_s)
                    s_el = round(wall_el, 1)
                    s_proj = round(max(wall_el, wall_el + (15 - n_s) * gap_m), 1)
                    det = f"pfgen {lbl_rng}:{n_s}/15 ({gap_m:.1f}m/t) | {s_el:.0f}m/{s_proj:.0f}m"
                else:
                    s_el = round(max(0.2, (now - start_ref) / 60.0), 1)
            ent = _entry(min(n_s, 15), 15, det, active_hint=(shard_id == "eval-pfgen-a" and pf_started), elapsed_min=s_el, projected_min=s_proj)
            if start_ref > 0:
                ent["t0_ts"] = float(start_ref)
                ent["trial_mtimes"] = [float(p.stat().st_mtime) for p in sfiles]
            out[shard_id] = ent

    ja_dir = ev_dir / "jaclean_dev" / tag
    for shard_id, fname, short_lbl in (
        ("eval-jaclean-pp15", "official_nothink_pp15.jsonl", "pp15"),
        ("eval-jaclean-pp0", "official_nothink_pp0.jsonl", "pp0"),
    ):
        jf = ja_dir / fname
        jn = 0
        if jf.is_file():
            try:
                st_j = jf.stat()
                with jf.open("r", encoding="utf-8", errors="replace") as fh:
                    jn = sum(1 for ln in fh if ln.strip())
                if jn > 0:
                    if jn >= 300:
                        j_el = round(max(0.8, (st_j.st_mtime - st_j.st_ctime) / 60.0), 1)
                        j_proj = j_el
                        j_det = f"{short_lbl}:300/300 ({j_el:.0f}m)"
                    else:
                        j_el = round(max(0.2, (now - st_j.st_ctime) / 60.0), 1)
                        j_proj = round(max(j_el + 0.5, j_el * (300.0 / jn)), 1)
                        j_det = f"{short_lbl}:{jn}/300"
                    out[shard_id] = _entry(min(jn, 300), 300, j_det, elapsed_min=j_el, projected_min=j_proj)
            except OSError:
                pass

    ib_dir = ev_dir.parent / "ibench"
    nd_tag = tag if tag.endswith("-nd") else f"{tag}-nd"
    ib_counts = []
    ib_tot = 0
    ib_n: dict[str, int] = {}

    def _count_nonempty_lines(path: Path, cap: int) -> int:
        if not path.is_file():
            return 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                return min(cap, sum(1 for ln in fh if ln.strip()))
        except OSError:
            return 0

    for bname, target_n in (("insttrans", 600), ("meme", 1200), ("sandglass", 3600)):
        cnt = _count_nonempty_lines(ib_dir / bname / f"pred.{nd_tag}.jsonl", target_n)
        ib_n[bname] = cnt
    it_s1 = _count_nonempty_lines(ib_dir / "insttrans" / f"pred.{nd_tag}.s1of2.jsonl", 300)
    it_s2 = _count_nonempty_lines(ib_dir / "insttrans" / f"pred.{nd_tag}.s2of2.jsonl", 300)
    ia_cnt = max(min(ib_n["insttrans"], 300), it_s1)
    ib_cnt = max(max(0, min(300, ib_n["insttrans"] - 300)), it_s2)
    ib_n["insttrans"] = max(ib_n["insttrans"], ia_cnt + ib_cnt)
    for bname in ("insttrans", "meme", "sandglass"):
        ib_tot += ib_n[bname]
        ib_counts.append(f"{bname[:2]}:{ib_n[bname]}")
    if ib_tot > 0:
        out["eval-ibench"] = _entry(ib_tot, 5400, " ".join(ib_counts))
        # the r2+ topologies split the bench into per-task steps (eval-meme, eval-sandglass, eval-insttrans-a/b)
        if ib_n.get("meme", 0) > 0:
            out["eval-meme"] = _entry(ib_n["meme"], 1200, f"meme:{ib_n['meme']}/1200")
        if ib_n.get("sandglass", 0) > 0:
            out["eval-sandglass"] = _entry(ib_n["sandglass"], 3600, f"sandglass:{ib_n['sandglass']}/3600")
        if ia_cnt > 0:
            out["eval-insttrans-a"] = _entry(ia_cnt, 300, f"insttrans-a:{ia_cnt}/300")
        if ib_cnt > 0:
            out["eval-insttrans-b"] = _entry(ib_cnt, 300, f"insttrans-b:{ib_cnt}/300")

    qe_n = _count_jsonl_tag(ev_dir / "qe.jsonl", tag)
    if qe_n > 0:
        out["eval-qe"] = _entry(qe_n, 264, f"{qe_n}/264", elapsed_min=2.5 if qe_n >= 264 else None)

    jg_n = 0
    jg_p = ev_dir / "judge.json"
    if jg_p.is_file():
        needle = f'"{tag}":'
        try:
            with jg_p.open("r", encoding="utf-8", errors="replace") as fh:
                jg_n = sum(1 for ln in fh if needle in ln)
        except OSError:
            jg_n = 0
    else:
        jg_n = _count_jsonl_tag(ev_dir / "judge.jsonl", tag)
    sp_n = _count_jsonl_tag(ev_dir / "spans.jsonl", tag)
    if jg_n + sp_n > 0:
        # The task continues after judge + eye with the MEME-1200 judge (`--score meme-judge`): its cache
        # (runs/ibench/meme/judge.<tag>-nd/judge_cache.jsonl) counts the items, eval_summary.json ends that stage.
        te_nd = tag if tag.endswith("-nd") else f"{tag}-nd"
        mm_dir = ev_dir.parent / "ibench" / "meme" / f"judge.{te_nd}"
        mm_n = 0
        mm_cache = mm_dir / "judge_cache.jsonl"
        if mm_cache.is_file():
            try:
                with mm_cache.open("r", encoding="utf-8", errors="replace") as fh:
                    mm_n = min(1200, sum(1 for ln in fh if ln.strip()))
            except OSError:
                mm_n = 0
        mm_done = (mm_dir / "eval_summary.json").is_file()
        te_el: float | None = None
        sp_p = ev_dir / "spans.jsonl"
        if mm_done and jg_n >= 146 and sp_n >= 300 and jg_p.is_file() and sp_p.is_file():
            span_m = (sp_p.stat().st_mtime - jg_p.stat().st_mtime) / 60.0
            if 1.0 <= span_m <= 120.0:
                te_el = round(span_m + 1.5, 1)
        jg_c = min(146, jg_n)
        sp_c = min(300, sp_n)
        mm_c = 1200 if mm_done else min(1199, mm_n)
        te_done = jg_c + sp_c + mm_c
        out["teacher-judge-eye"] = _entry(
            te_done,
            1646,
            f"judge:{jg_c}/146 eye:{sp_c}/300 meme:{1200 if mm_done else mm_n}/1200",
            elapsed_min=te_el,
        )
        if jg_n > 0:
            out["teacher-judge"] = _entry(jg_c, 146, f"judge:{jg_c}/146")
        if sp_n > 0:
            out["teacher-eye"] = _entry(sp_c, 300, f"eye:{sp_c}/300")
    # Sharded MEME-1200 teacher judge progress (`teacher-meme-a` 1/2, `teacher-meme-b` 2/2)
    te_nd_sh = tag if tag.endswith("-nd") else f"{tag}-nd"
    mm_sh_dir = ev_dir.parent / "ibench" / "meme" / f"judge.{te_nd_sh}"
    mm_all_done = (mm_sh_dir / "eval_summary.json").is_file()
    for tid_sh, sh_lbl in (("teacher-meme-a", "s1of2"), ("teacher-meme-b", "s2of2")):
        sh_done = mm_all_done or (mm_sh_dir / f"_{sh_lbl}" / "eval_summary.json").is_file()
        sh_cache = mm_sh_dir / f"judge_cache.{sh_lbl}.jsonl"
        sh_n = 0
        if sh_done:
            sh_n = 600
        elif sh_cache.is_file():
            try:
                with sh_cache.open("r", encoding="utf-8", errors="replace") as fh:
                    sh_n = min(599, sum(1 for ln in fh if ln.strip()))
            except OSError:
                sh_n = 0
        if sh_n > 0:
            out[tid_sh] = _entry(sh_n, 600, f"meme-{sh_lbl[-4:]}:{sh_n}/600")

    score_marker = ev_dir / f"scorecard-{tag}.done"
    teacher_ok = (out.get("teacher-judge-eye") or {}).get("status") == "done" or all(
        (out.get(k) or {}).get("status") == "done"
        for k in ("teacher-judge", "teacher-eye", "teacher-meme-a", "teacher-meme-b")
    )
    extra_ok = (out.get("eval-extra-stress") or {}).get("status") == "done" or all(
        (out.get(k) or {}).get("status") == "done"
        for k in ("eval-euro6", "eval-toolbatch", "eval-translit", "eval-rpgbatch", "eval-cotstress")
    )
    code_ok = (out.get("eval-code-mmlu") or {}).get("status") == "done" or all(
        (out.get(k) or {}).get("status") == "done" for k in ("eval-humaneval", "eval-mmlu", "eval-gsm8k")
    )
    ibench_ok = (out.get("eval-ibench") or {}).get("status") == "done" or all(
        (out.get(k) or {}).get("status") == "done"
        for k in ("eval-meme", "eval-sandglass", "eval-insttrans-a", "eval-insttrans-b")
    )
    upstream_done = (
        teacher_ok
        and extra_ok
        and code_ok
        and ibench_ok
        and all(
            (out.get(k) or {}).get("status") == "done"
            for k in (
                "eval-core-s0",
                "eval-pfgen-a",
                "eval-pfgen-b",
                "eval-jaclean-pp15",
                "eval-jaclean-pp0",
                "eval-qe",
            )
        )
    )
    if upstream_done and score_marker.is_file():
        out["score-summary"] = _entry(1, 1, f"{tag} scored", elapsed_min=1.4)

    return out


_REMOTE_EVAL_CACHE: dict[str, Any] = {"at": 0.0, "key": "", "data": {}}
_REMOTE_PROGRESS_BASE: dict[tuple[str, str], tuple[int, float]] = {}


def detect_remote_eval_progress(
    cfg: MultiNodeTopologyConfig, tag: str, *, timeout_s: float = 4.0
) -> dict[str, dict[str, Any]]:
    """Eval progress of `tag` counted in the `runs/` tree of an enabled SSH node (the steps that run there).

    `detect_eval_progress` sees only the artifacts synced to this host, so a step running on the peer node stays at
    0% until `sync-results` pulls its rows at the end. One ssh round trip counts the tag's rows in the eval ledgers
    and the ibench prediction files there; cached 10 s.
    """
    if not tag:
        return {}
    key = f"{tag}|" + ",".join(n.id for n in cfg.nodes if n.enabled)
    now = time.time()
    if _REMOTE_EVAL_CACHE.get("key") == key and now - float(_REMOTE_EVAL_CACHE.get("at") or 0.0) < 10.0:
        return dict(_REMOTE_EVAL_CACHE.get("data") or {})
    nd = tag if tag.endswith("-nd") else f"{tag}-nd"
    needle = f'"tag": "{tag}"'

    def _remote_script(workdir: str) -> str:
        return (
            f"cd {workdir} 2>/dev/null || exit 0; "
            'n() { if [ -f "$1" ]; then grep -cF "$2" "$1" 2>/dev/null || true; else echo 0; fi; }; '
            f"echo agentic $(n runs/eval/runs_agentic.jsonl '{needle}'); "
            f"echo agentic70k $(n runs/eval/runs_agentic_70k.jsonl '{needle}'); "
            f"echo core $(n runs/eval/runs.jsonl '{needle}'); "
            f"echo euro6 $(n runs/eval/runs_euro6.jsonl '{needle}'); "
            f"echo toolbatch $(n runs/eval/runs_toolbatch.jsonl '{needle}'); "
            f"echo translit $(n runs/eval/runs_translit.jsonl '{needle}'); "
            f"echo rpgbatch $(n runs/eval/runs_rpgbatch.jsonl '{needle}'); "
            f"echo cotstress $(n runs/eval/runs_cotstress.jsonl '{needle}'); "
            f"echo qe $(n runs/eval/qe.jsonl '{needle}'); "
            f"echo spans $(n runs/eval/spans.jsonl '{needle}'); "
            f"echo judge $(n runs/eval/judge.json '\"{tag}\":'); "
            f"echo meme_ja $(wc -l < runs/ibench/meme/judge.{nd}/judge_cache.s1of2.jsonl 2>/dev/null || echo 0); "
            f"echo meme_jb $(wc -l < runs/ibench/meme/judge.{nd}/judge_cache.s2of2.jsonl 2>/dev/null || echo 0); "
            f"echo meme_ja_done $([ -f runs/ibench/meme/judge.{nd}/_s1of2/eval_summary.json ] && echo 1 || echo 0); "
            f"echo meme_jb_done $([ -f runs/ibench/meme/judge.{nd}/_s2of2/eval_summary.json ] && echo 1 || echo 0); "
            f"echo ib_insttrans $(wc -l < runs/ibench/insttrans/pred.{nd}.jsonl 2>/dev/null || echo 0); "
            f"echo ib_insttrans_a $(wc -l < runs/ibench/insttrans/pred.{nd}.s1of2.jsonl 2>/dev/null || echo 0); "
            f"echo ib_insttrans_b $(wc -l < runs/ibench/insttrans/pred.{nd}.s2of2.jsonl 2>/dev/null || echo 0); "
            f"echo ib_meme $(wc -l < runs/ibench/meme/pred.{nd}.jsonl 2>/dev/null || echo 0); "
            f"echo ib_sandglass $(wc -l < runs/ibench/sandglass/pred.{nd}.jsonl 2>/dev/null || echo 0); "
            f"echo rec_mmlu $([ -f runs/records/mmlu2-{tag}.json ] && echo 1 || echo 0); "
            f"echo rec_humaneval $([ -f runs/records/humaneval-{tag}.json ] && echo 1 || echo 0); "
            f"echo rec_gsm8k $([ -f runs/records/think-{tag}.json ] && echo 1 || echo 0)"
        )

    counts: dict[str, int] = {}
    for node in cfg.nodes:
        if not node.enabled:
            continue
        mode, detail, _ = resolve_node_transport(node)
        if mode != "ssh" or not detail:
            continue
        try:
            out = run_capture(
                [
                    resolve_ssh_bin(),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(max(2, timeout_s - 1))}",
                    detail,
                    _remote_script(node.remote_workdir or "."),
                ],
                timeout_s=timeout_s + 2.0,
                text=True,
                check=True,
            ).stdout
        except Exception:
            continue
        for ln in out.splitlines():
            k, _, v = ln.partition(" ")
            try:
                counts[k.strip()] = int(v.strip() or 0)
            except ValueError:
                continue
        if counts:
            break
    # Transient SSH timeout grace fallback: keep the last good remote counts for up to 60s so bars never flash.
    if not counts and _REMOTE_EVAL_CACHE.get("key") == key and now - float(_REMOTE_EVAL_CACHE.get("at") or 0.0) < 60.0:
        return dict(_REMOTE_EVAL_CACHE.get("data") or {})

    def _ent(done: int, total: int, detail: str) -> dict[str, Any]:
        pct = round(100.0 * min(done, total) / max(1, total), 1)
        st = "done" if (total > 0 and done >= total) else ("running" if done > 0 else "pending")
        return {
            "status": st,
            "progress_pct": pct,
            "done": min(done, total),
            "total": total,
            "detail": detail,
            "elapsed_min": None,
            "projected_min": None,
        }

    out_prog: dict[str, dict[str, Any]] = {}
    ag_tot = _agentic_suite_total("tasks_agentic_eval.jsonl", 36)
    ag70_tot = _agentic_suite_total("tasks_agentic_70k.jsonl", 8)
    if counts.get("agentic", 0) > 0:
        out_prog["gate-agentic"] = _ent(counts["agentic"], ag_tot, f"{counts['agentic']}/{ag_tot}")
    if counts.get("agentic70k", 0) > 0:
        out_prog["gate-agentic-70k"] = _ent(counts["agentic70k"], ag70_tot, f"{counts['agentic70k']}/{ag70_tot}")
    if counts.get("core", 0) > 0:
        out_prog["eval-core-s0"] = _ent(counts["core"], 1106, f"{counts['core']}/1106")
    e6, tb, tl, rp, cs = (counts.get(k, 0) for k in ("euro6", "toolbatch", "translit", "rpgbatch", "cotstress"))
    for tid_ex, cnt_ex, tot_ex, lbl_ex in (
        ("eval-euro6", e6, 162, "euro6"),
        ("eval-toolbatch", tb, 24, "toolbatch"),
        ("eval-translit", tl, 48, "translit"),
        ("eval-rpgbatch", rp, 12, "rpgbatch"),
        ("eval-cotstress", cs, 6, "cotstress"),
    ):
        if cnt_ex > 0:
            out_prog[tid_ex] = _ent(cnt_ex, tot_ex, f"{lbl_ex}:{cnt_ex}/{tot_ex}")
    if e6 + tb + tl + rp + cs > 0:
        wfrac = (
            0.44 * min(1.0, e6 / 162.0)
            + 0.22 * min(1.0, tb / 24.0)
            + 0.09 * min(1.0, tl / 48.0)
            + 0.16 * min(1.0, rp / 12.0)
            + 0.09 * min(1.0, cs / 6.0)
        )
        ent = _ent(min(e6 + tb + tl + rp + cs, 252), 252, f"e6:{e6} tb:{tb} tl:{tl} rpg:{rp} cs:{cs}")
        if ent["status"] != "done":
            ent["progress_pct"] = round(min(99.5, 100.0 * wfrac), 1)
        out_prog["eval-extra-stress"] = ent
    if counts.get("qe", 0) > 0:
        out_prog["eval-qe"] = _ent(counts["qe"], 264, f"{counts['qe']}/264")
    if counts.get("judge", 0) > 0:
        jg_r = min(146, counts["judge"])
        out_prog["teacher-judge"] = _ent(jg_r, 146, f"judge:{jg_r}/146")
    if counts.get("spans", 0) > 0:
        sp_r = min(300, counts["spans"])
        out_prog["teacher-eye"] = _ent(sp_r, 300, f"eye:{sp_r}/300")
    for tid_sh, k_cnt, k_done, lbl_sh in (
        ("teacher-meme-a", "meme_ja", "meme_ja_done", "1/2"),
        ("teacher-meme-b", "meme_jb", "meme_jb_done", "2/2"),
    ):
        sh_n = 600 if counts.get(k_done, 0) > 0 else min(599, counts.get(k_cnt, 0))
        if sh_n > 0:
            out_prog[tid_sh] = _ent(sh_n, 600, f"meme-{lbl_sh}:{sh_n}/600")
    r_mm = int(counts.get("rec_mmlu", 0) > 0)
    r_he = int(counts.get("rec_humaneval", 0) > 0)
    r_gs = int(counts.get("rec_gsm8k", 0) > 0)
    if r_he:
        out_prog["eval-humaneval"] = _ent(1, 1, "humaneval:1/1")
    if r_mm:
        out_prog["eval-mmlu"] = _ent(1, 1, "mmlu:1/1")
    if r_gs:
        out_prog["eval-gsm8k"] = _ent(1, 1, "gsm8k:1/1")
    mm_ok = r_mm + r_he
    if mm_ok > 0:
        out_prog["eval-code-mmlu"] = _ent(mm_ok, 2, f"mmlu:{r_mm}/1 he:{r_he}/1")
    it_raw = min(counts.get("ib_insttrans", 0), 600)
    ia = max(min(it_raw, 300), min(counts.get("ib_insttrans_a", 0), 300))
    ib = max(max(0, min(300, it_raw - 300)), min(counts.get("ib_insttrans_b", 0), 300))
    it = max(it_raw, ia + ib)
    me, sg = min(counts.get("ib_meme", 0), 1200), min(counts.get("ib_sandglass", 0), 3600)
    if it + me + sg > 0:
        out_prog["eval-ibench"] = _ent(it + me + sg, 5400, f"in:{it} me:{me} sa:{sg}")
        if me > 0:
            out_prog["eval-meme"] = _ent(me, 1200, f"meme:{me}/1200")
        if sg > 0:
            out_prog["eval-sandglass"] = _ent(sg, 3600, f"sandglass:{sg}/3600")
        if ia > 0:
            out_prog["eval-insttrans-a"] = _ent(ia, 300, f"insttrans-a:{ia}/300")
        if ib > 0:
            out_prog["eval-insttrans-b"] = _ent(ib, 300, f"insttrans-b:{ib}/300")
    # Measure true live throughput from observed delta `(done - base_done) / dt_min` so resumed remote tasks with
    # pre-existing cached rows never project a bogus 1-minute duration or fake "saved early" strip.
    for tid, ent in out_prog.items():
        done_n = int(ent.get("done") or 0)
        tot_n = int(ent.get("total") or 0)
        if ent.get("status") != "running" or done_n <= 0 or tot_n <= 0:
            continue
        bkey = (tag, tid)
        prev = _REMOTE_PROGRESS_BASE.get(bkey)
        if prev is None or done_n < prev[0]:
            _REMOTE_PROGRESS_BASE[bkey] = (done_n, now)
            continue
        base_done, base_ts = prev
        dt_min = (now - base_ts) / 60.0
        delta = done_n - base_done
        # Wait for >= 1.0 min AND a full batch wave of completions so 16-worker wave lulls never spike ETA to 80m+.
        min_wave = min(12, max(2, tot_n // 40))
        if delta >= min_wave and dt_min >= 1.0:
            rate = delta / dt_min
            ent["remaining_min"] = round(max(0.1, max(0, tot_n - done_n) / rate), 1)
            ent["rate_per_min"] = round(rate, 2)
    _REMOTE_EVAL_CACHE["at"] = now
    _REMOTE_EVAL_CACHE["key"] = key
    _REMOTE_EVAL_CACHE["data"] = out_prog
    return dict(out_prog)


def save_peer_state(payload: dict[str, Any]) -> None:
    """Persist peer node telemetry + eval progress received via `POST /api/peer`."""
    p = peer_state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "updated_ts": time.time(),
        "at_utc": _utc_now(),
        "run_name": str(payload.get("run_name") or ""),
        "eval_tag": str(payload.get("eval_tag") or ""),
        "telemetries": payload.get("telemetries") or [],
        "eval_progress": payload.get("eval_progress") or {},
    }
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_fresh_peer_state(max_age_s: float = 180.0) -> dict[str, Any]:
    """Load peer telemetry + eval progress if fresher than `max_age_s` seconds."""
    p = peer_state_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if time.time() - float(data.get("updated_ts") or 0.0) > max_age_s:
            return {}
        return data
    except Exception:
        return {}


def push_peer_state(
    url: str,
    tels: list[NodeTelemetry],
    *,
    run_name: str = "",
    eval_tag: str = "",
    timeout_s: float = 4.0,
) -> bool:
    """Push local online node telemetries and local eval artifact progress to a remote dashboard's `/api/peer`."""
    if not url:
        return False
    online_tels = [t.model_dump() for t in tels if t.online]
    ev_prog = detect_eval_progress(run_name, eval_tag or None) if run_name else {}
    body = json.dumps(
        {"run_name": run_name, "eval_tag": eval_tag, "telemetries": online_tels, "eval_progress": ev_prog},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


def overlay_live_telemetry_on_schedule(
    cfg: MultiNodeTopologyConfig,
    base_slots: list[Any],
    base_makespan: float,
    tels: list[NodeTelemetry],
    *,
    eval_progress: dict[str, dict[str, Any]] | None = None,
    live_eval_nodes: dict[str, tuple[str, float]] | None = None,
    migrations: dict[str, dict[str, Any]] | None = None,
    run_name: str = "",
    run_started_utc: str | None = None,
    speed_scale: dict[str, float] | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
    initial_makespan_min: float | None = None,
) -> tuple[list[dict[str, Any]], float, float, float | None, str]:
    """Overlay live node training progress onto planned/saved slots and cascade downstream ETA shifts.

    Preserves started/completed slots' locked launch `planned_start_min` / `planned_end_min` / `planned_node_id`,
    rolls not-yet-started `pending` slots' planned windows forward using live measured speeds & upstream finish
    times, and splits migrated mid-run tasks into explicit per-node `ExecutionSegment`s (`from_node -> to_node`).
    """
    from refinedml.models.scheduler import ExecutionSegment, ScheduledSlot
    from refinedml.scheduler import _ancestor_ids, compute_schedule

    slots: list[ScheduledSlot] = [
        s.model_copy(deep=True) if isinstance(s, ScheduledSlot) else ScheduledSlot.model_validate(s) for s in base_slots
    ]
    for s in slots:
        if s.planned_start_min is None:
            s.planned_start_min = s.start_min
        if s.planned_end_min is None:
            s.planned_end_min = s.end_min
        if s.planned_node_id is None:
            s.planned_node_id = s.node_id
        if s.status == "done":
            s.progress_pct = 100.0
        elif s.progress_pct is None:
            s.progress_pct = 0.0

    plan_ms = round(
        float(initial_makespan_min)
        if initial_makespan_min is not None
        else max((s.planned_end_min if s.planned_end_min is not None else s.end_min for s in slots), default=base_makespan),
        1,
    )
    slot_map = {s.task_id: s for s in slots}
    # A failed step keeps its planned extent in the Gantt (the measured actual_min of an aborted task says nothing
    # about the work it was planned for): drawn from its real start when the scheduler recorded one.
    failed_end = 0.0  # when an aborted run's failed step really stopped (its NOW)
    for s in slots:
        if s.status != "failed":
            continue
        plan_dur = (
            round(s.planned_end_min - s.planned_start_min, 2)
            if s.planned_end_min is not None and s.planned_start_min is not None
            else max(0.5, s.est_min)
        )
        start_min = s.start_min
        if run_started_utc and s.started_at:
            try:
                t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
                t_s = datetime.strptime(s.started_at, "%Y-%m-%dT%H:%M:%SZ")
                start_min = round(max(0.0, (t_s - t_run).total_seconds() / 60.0), 2)
            except ValueError:
                pass
        s.start_min = start_min
        s.est_min = plan_dur
        s.end_min = round(start_min + plan_dur, 2)
        # the part it really ran (actual_min) is the progress fill; the rest stays red as failed
        if s.actual_min is not None and plan_dur > 0:
            s.progress_pct = round(min(100.0, 100.0 * float(s.actual_min) / plan_dur), 1)
            failed_end = max(failed_end, round(start_min + float(s.actual_min), 2))
    live_now_min: float | None = None
    any_overlaid = False

    for t in tels:
        if not t.online or not t.active_train_run:
            continue
        # Ignore temporary scratch benchmark/profile runs (`_prof*`, `_bench*`) when overlaying main schedule
        if t.active_train_run.startswith("_"):
            continue
        if t.active_train_state == "idle":
            continue
        # Match a train/mopd/oapl slot assigned to this node (preferring running, then exact stage suffix match)
        train_roles = ("train", "mopd", "oapl")
        cands = [
            s
            for s in slots
            if s.node_id == t.node_id and s.role in train_roles and s.status in ("running", "paused", "pending")
        ]
        if not cands:
            cands = [s for s in slots if s.role in train_roles and s.status in ("running", "paused", "pending")]
        if not cands:
            continue
        rlow = (t.active_train_run or "").lower()

        def _slot_match_rank(sl: ScheduledSlot, run_low: str = rlow) -> tuple[int, int]:
            st_pri = 0 if sl.status == "running" else (1 if sl.status == "paused" else 2)
            suffix = sl.task_id.removeprefix("train-").replace("-", "_")
            name_pri = (
                0 if (suffix and run_low.endswith("_" + suffix)) or sl.task_id.replace("-", "_") in run_low else 1
            )
            return (st_pri, name_pri)

        tslot = sorted(cands, key=_slot_match_rank)[0]
        for anc in _ancestor_ids(cfg, tslot.task_id):
            if anc in slot_map and slot_map[anc].status == "pending":
                slot_map[anc].status = "done"
                slot_map[anc].actual_min = slot_map[anc].est_min
                slot_map[anc].progress_pct = 100.0
                slot_map[anc].live_delta_min = 0.0
        if t.active_train_state == "completed":
            tslot.status = "done"
            tslot.progress_pct = 100.0
        elif t.active_train_state == "paused":
            tslot.status = "paused"
        else:
            tslot.status = "running"
        started_el: float | None = None
        if run_started_utc and tslot.started_at:
            try:
                t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
                t_s = datetime.strptime(tslot.started_at, "%Y-%m-%dT%H:%M:%SZ")
                tslot.start_min = round(max(0.0, (t_s - t_run).total_seconds() / 60.0), 2)
                if tslot.status == "running":
                    started_el = round(max(0.0, (datetime.now(UTC).replace(tzinfo=None) - t_s).total_seconds() / 60.0), 1)
            except ValueError:
                started_el = None
        if t.active_train_step is not None and t.active_train_total and tslot.status != "done":
            pct = round(100.0 * t.active_train_step / max(1, t.active_train_total), 1)
            tslot.progress_pct = max(0.0, min(100.0, pct))
        elapsed = t.active_train_elapsed_min or 0.0
        eff_el = max(elapsed, started_el) if started_el is not None else elapsed
        eta = t.active_train_eta_min
        if eff_el > 0:
            tslot.actual_min = round(eff_el, 1)
            cur_now = round(tslot.start_min + eff_el, 2)
            live_now_min = cur_now if live_now_min is None else max(live_now_min, cur_now)
            if tslot.status == "done":
                tslot.est_min = round(eff_el, 1)
                tslot.end_min = round(tslot.start_min + eff_el, 2)
            elif eta is not None:
                age_m = float(t.active_train_age_min or 0.0) if started_el is not None else 0.0
                rem_eta = max(0.5, float(eta) - max(0.0, age_m))
                proj_dur = round(max(eff_el + 0.5, eff_el + rem_eta), 1)
                tslot.est_min = proj_dur
                tslot.end_min = round(tslot.start_min + proj_dur, 2)
                # Keep Gantt time-axis progress_pct aligned to global NOW cursor (token-weighted ETA != step fraction!).
                if tslot.status == "running":
                    tslot.progress_pct = round(max(0.5, min(99.5, 100.0 * eff_el / max(0.5, proj_dur))), 1)
            elif tslot.status == "running":
                tslot.est_min = round(max(tslot.est_min, eff_el + 0.5), 1)
                tslot.end_min = round(tslot.start_min + tslot.est_min, 2)
                tslot.progress_pct = round(max(0.5, min(99.5, 100.0 * eff_el / max(0.5, tslot.est_min))), 1)
        if tslot.planned_end_min is not None and tslot.planned_start_min is not None:
            plan_dur = tslot.planned_end_min - tslot.planned_start_min
            tslot.live_delta_min = round((tslot.end_min - tslot.start_min) - plan_dur, 1)
        any_overlaid = True

    # When `refinedml-schedule run` is actively writing `<run_name>.state.json`, that file is the authoritative
    # lifecycle source for every slot's status (`pending` / `running` / `done` / `failed` / `skipped`).
    # Disk artifact counters (`eval_progress`) must NEVER promote a scheduler-managed `pending` slot to `done`
    # or `running` (e.g. from a stale `scorecard-<tag>.done` marker) or rewrite authoritative `done` windows.
    has_scheduler_lifecycle = bool(run_started_utc) and any(
        s.started_at is not None or s.status in ("running", "done", "failed", "skipped") for s in slots
    )
    wall_now_min: float | None = None
    if has_scheduler_lifecycle and run_started_utc and any(s.status == "running" for s in slots):
        try:
            t_run_w = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
            wall_now_min = round(max(0.0, (datetime.now(UTC).replace(tzinfo=None) - t_run_w).total_seconds() / 60.0), 2)
            live_now_min = wall_now_min if live_now_min is None else max(live_now_min, wall_now_min)
        except ValueError:
            wall_now_min = None

    # Overlay live merge/gate/eval/teacher artifact progress using EACH STEP's own elapsed/projected duration
    if eval_progress:
        eff_live_nodes = live_eval_nodes or {}
        eff_migs: dict[str, dict[str, Any]] = dict(migrations or {})
        eff_cursor = live_now_min if live_now_min is not None else 0.0
        node_free: dict[str, float] = defaultdict(float)
        for s in slots:
            # A done slot that eval_progress describes is re-timed in the loop below (legacy planned mode only);
            # scheduler-managed done slots always keep their authoritative saved window as the node's floor.
            ev_s = eval_progress.get(s.task_id) or {}
            if s.status == "done" and (has_scheduler_lifecycle or str(ev_s.get("status") or "") != "done"):
                node_free[s.node_id] = max(node_free[s.node_id], s.end_min)
                if has_scheduler_lifecycle and wall_now_min is None:
                    eff_cursor = max(eff_cursor, s.end_min)
        # Always place completed (`done`) tasks before currently `running` tasks so resumed segments never push earlier finished work backward!
        def _ev_order(x: ScheduledSlot) -> tuple[int, float, str]:
            st_x = str((eval_progress.get(x.task_id) or {}).get("status") or "")
            return (0 if st_x == "done" else 1, x.start_min, x.task_id)

        for s in sorted(slots, key=_ev_order):
            ev = eval_progress.get(s.task_id)
            if not ev:
                continue
            if s.status in ("failed", "skipped"):
                # a step the scheduler marked failed/skipped keeps its saved window; leftover artifacts
                # must not revive it as running
                continue
            if has_scheduler_lifecycle and s.status in ("pending", "done"):
                # In scheduler-managed runs, `state.json` is authoritative for pending/done lifecycle transitions:
                # stale markers or cached files must never fake a pending task (or its ancestors) as done/running,
                # nor rewrite an already-finished task's measured wall-clock window.
                continue
            st_ev = str(ev.get("status") or "pending")
            pct_ev = float(ev.get("progress_pct") or 0.0)
            if st_ev not in ("done", "running"):
                continue
            # Never flip an actively running scheduler-managed slot to `done` prematurely from file counts alone
            # (e.g., duplicate rows from retries or post-eval teardown/scoring still executing on the GPU).
            if has_scheduler_lifecycle and s.status == "running" and st_ev == "done":
                st_ev = "running"
                pct_ev = min(99.5, pct_ev)
            if not has_scheduler_lifecycle:
                for anc in _ancestor_ids(cfg, s.task_id):
                    if anc in slot_map and slot_map[anc].status == "pending":
                        slot_map[anc].status = "done"
                        slot_map[anc].progress_pct = 100.0
                        slot_map[anc].actual_min = slot_map[anc].est_min
            dep_end = max((slot_map[d].end_min for d in _ancestor_ids(cfg, s.task_id) if d in slot_map), default=0.0)
            plan_dur = (
                round(s.planned_end_min - s.planned_start_min, 2)
                if s.planned_end_min is not None and s.planned_start_min is not None
                else max(0.5, s.est_min)
            )
            # Real start from the scheduler's started_at (against the run's created_utc): a step that spent minutes
            # in pack build or waited on an earlier task does not sit at its planned start.
            started_min: float | None = None
            started_el: float | None = None
            if run_started_utc and s.started_at:
                try:
                    t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
                    t_s = datetime.strptime(s.started_at, "%Y-%m-%dT%H:%M:%SZ")
                    started_min = round(max(0.0, (t_s - t_run).total_seconds() / 60.0), 2)
                    started_el = round(max(0.0, (datetime.now(UTC).replace(tzinfo=None) - t_s).total_seconds() / 60.0), 1)
                except ValueError:
                    started_min = None
                    started_el = None
            ev_el = ev.get("elapsed_min")
            ev_proj = ev.get("projected_min")
            ev_rem = ev.get("remaining_min")
            # Guard against stale file-mtime heuristics (e.g., shard-B referencing an earlier shard-A timestamp):
            # a running task's true elapsed time cannot exceed its authoritative scheduler `started_at` wall clock.
            if st_ev == "running" and started_el is not None and ev_el is not None and float(ev_el) > float(started_el) + 1.0:
                ev_el = started_el
                ev_proj = None
            if st_ev == "done":
                live_dur = round(max(0.5, float(ev_el)), 2) if ev_el is not None else plan_dur
            elif ev_proj is not None and float(ev_proj) > 0:
                raw_proj = max(0.5, float(ev_proj))
                # Dampen noisy first-minute startup extrapolations when <10% complete (shrink smoothly toward plan_dur)
                if pct_ev < 10.0 and (ev_el is None or float(ev_el) < 3.0):
                    w = max(0.0, min(1.0, pct_ev / 10.0))
                    live_dur = round(w * raw_proj + (1.0 - w) * plan_dur, 2)
                else:
                    live_dur = round(raw_proj, 2)
            elif ev_rem is not None:
                # Remote live delta throughput: anchor start_min (never jitter left edge) and project end = elapsed + remaining.
                base_el = float(started_el) if started_el is not None else 0.0
                live_dur = round(max(0.5, base_el + float(ev_rem)), 2)
            elif ev_el is not None and pct_ev >= 2.0:
                raw_proj = max(float(ev_el) + 0.5, float(ev_el) / (pct_ev / 100.0))
                if pct_ev < 10.0 and float(ev_el) < 3.0:
                    w = max(0.0, min(1.0, pct_ev / 10.0))
                    live_dur = round(w * raw_proj + (1.0 - w) * plan_dur, 2)
                else:
                    live_dur = round(raw_proj, 2)
            elif started_el is not None:
                # Without a real elapsed/rate measurement (e.g. first 15s of a resumed remote task whose
                # `pct_ev` includes pre-existing cached rows), hold the planned duration instead of dividing
                # `started_el` by cached `pct_ev` (which hallucinates a huge fake "saved early" strip).
                live_dur = round(max(plan_dur, float(started_el)), 2)
            else:
                live_dur = plan_dur
            if st_ev == "done" and s.actual_min is not None:
                # the scheduler's measured task time (pack build + eval) is the truth when it is known; the
                # detector's elapsed (or the plan) is only a fallback
                live_dur = round(max(0.5, float(s.actual_min)), 2)

            # Detect or load mid-task node migration (e.g., started on spark, resumed on rtx5090)
            mig = eff_migs.get(s.task_id)
            if st_ev == "running" and s.task_id in eff_live_nodes:
                live_nid, proc_ts = eff_live_nodes[s.task_id]
                orig_nid = s.planned_node_id or s.node_id
                if live_nid != orig_nid:
                    t0_ts = ev.get("t0_ts")
                    mtimes = ev.get("trial_mtimes") or []
                    prior_m = 0.0
                    prior_det = ""
                    if isinstance(t0_ts, (int, float)) and proc_ts > float(t0_ts) + 30.0:
                        before = [float(mt) for mt in mtimes if float(mt) < proc_ts]
                        if before:
                            prior_m = round(max(0.5, (max(before) - float(t0_ts)) / 60.0), 1)
                            prior_det = f"pfgen:1..{len(before)}"
                        else:
                            prior_m = round(max(0.5, (proc_ts - float(t0_ts)) / 60.0), 1)
                    if prior_m >= 0.5:
                        mig = {
                            "from_node": orig_nid,
                            "to_node": live_nid,
                            "handoff_ts": round(proc_ts, 1),
                            "prior_elapsed_min": prior_m,
                            "prior_detail": prior_det or f"part1 ({orig_nid})",
                        }
                        eff_migs[s.task_id] = mig
                        if run_name:
                            save_task_migration(run_name, s.task_id, mig)
                    else:
                        # Started directly on live_nid from the beginning (clean re-assignment, no split needed)
                        s.node_id = live_nid
                        if run_name and not mig:
                            mig = {"from_node": live_nid, "to_node": live_nid}
                            eff_migs[s.task_id] = mig
                            save_task_migration(run_name, s.task_id, mig)
                elif run_name and not mig:
                    # Persist actual executing node so future topology.toml edits never rewrite completed run history
                    mig = {"from_node": live_nid, "to_node": live_nid}
                    eff_migs[s.task_id] = mig
                    save_task_migration(run_name, s.task_id, mig)

            if mig and mig.get("from_node") == mig.get("to_node") and mig.get("to_node"):
                s.node_id = str(mig["to_node"])
            elif mig and mig.get("from_node") != mig.get("to_node"):
                from_n = str(mig["from_node"])
                to_n = str(mig["to_node"])
                prior_m = max(0.5, float(mig.get("prior_elapsed_min") or 0.5))
                seg1_start = round(max(dep_end, node_free[from_n]), 2)
                seg1_end = round(seg1_start + prior_m, 2)
                rem_dur = round(max(0.5, live_dur - prior_m), 2)
                seg2_start = round(max(seg1_end, node_free[to_n]), 2)
                seg2_end = round(seg2_start + rem_dur, 2)
                el_total = float(ev_el) if ev_el is not None else round(live_dur * (pct_ev / 100.0), 1)
                seg2_el = max(0.0, el_total - prior_m)
                seg2_pct = 100.0 if st_ev == "done" else max(1.0, min(99.5, round(100.0 * seg2_el / max(0.5, rem_dur), 1)))
                s.node_id = to_n
                s.start_min = seg1_start
                s.end_min = seg2_end
                s.est_min = round(seg2_end - seg1_start, 2)
                s.status = "done" if st_ev == "done" else "running"
                s.progress_pct = 100.0 if st_ev == "done" else max(1.0, min(99.5, pct_ev))
                s.actual_min = s.est_min if st_ev == "done" else round(el_total, 1)
                s.segments = [
                    ExecutionSegment(
                        node_id=from_n,
                        start_min=seg1_start,
                        end_min=seg1_end,
                        status="done",
                        progress_pct=100.0,
                        detail=str(mig.get("prior_detail") or f"part1 ({from_n})"),
                    ),
                    ExecutionSegment(
                        node_id=to_n,
                        start_min=seg2_start,
                        end_min=seg2_end,
                        status="done" if st_ev == "done" else "running",
                        progress_pct=seg2_pct,
                        detail=f"resumed from {from_n}",
                    ),
                ]
                node_free[from_n] = max(node_free[from_n], seg1_end)
                node_free[to_n] = max(node_free[to_n], seg2_end)
                eff_cursor = max(eff_cursor, seg2_end if st_ev == "done" else round(seg2_start + seg2_el, 2))
                s.live_delta_min = round(s.est_min - plan_dur, 1)
                any_overlaid = True
                continue

            if started_min is not None:
                new_start = started_min
            elif st_ev == "done":
                new_start = s.start_min
            else:
                new_start = round(max(dep_end, node_free[s.node_id]), 2)
            s.start_min = new_start
            s.est_min = live_dur
            s.end_min = round(new_start + live_dur, 2)
            s.status = "done" if st_ev == "done" else "running"
            s.progress_pct = 100.0 if st_ev == "done" else max(1.0, min(99.5, pct_ev))
            s.segments = []
            if st_ev == "done":
                s.actual_min = live_dur
                node_free[s.node_id] = max(node_free[s.node_id], s.end_min)
                eff_cursor = max(eff_cursor, s.end_min)
            else:
                el = (
                    round(float(ev_el), 1)
                    if ev_el is not None
                    else (started_el if started_el is not None else round(live_dur * (s.progress_pct / 100.0), 1))
                )
                s.actual_min = el
                node_free[s.node_id] = max(node_free[s.node_id], s.end_min)
                eff_cursor = max(eff_cursor, round(s.start_min + el, 2))
            # Per-step pace delta: THIS step's live/projected duration vs THIS step's planned duration (never upstream shift!)
            s.live_delta_min = round(live_dur - plan_dur, 1)
            any_overlaid = True
        if eff_cursor > 0:
            live_now_min = round(max(eff_cursor, failed_end), 2)
            # Align every currently running single-segment task cleanly to global NOW without jittering its left edge:
            # - If a remote task provides `remaining_min` from observed delta rate, keep its anchored `start_min` fixed
            #   and compute `elapsed = live_now_min - start_min`, `end_min = live_now_min + remaining_min`.
            # - Otherwise only shift `start_min` when a task has no anchored `started_at` (legacy live-only overlay).
            for s in slots:
                if s.status == "running" and not s.segments:
                    ev_s = (eval_progress or {}).get(s.task_id) or {}
                    rem_s = ev_s.get("remaining_min")
                    if rem_s is not None:
                        el = round(max(0.1, live_now_min - s.start_min), 2)
                        s.actual_min = round(el, 1)
                        s.est_min = round(max(0.5, el + float(rem_s)), 2)
                        s.end_min = round(s.start_min + s.est_min, 2)
                        s.progress_pct = round(max(1.0, min(99.5, 100.0 * el / s.est_min)), 1)
                        plan_dur_s = (
                            s.planned_end_min - s.planned_start_min
                            if s.planned_end_min is not None and s.planned_start_min is not None
                            else s.est_min
                        )
                        s.live_delta_min = round(s.est_min - max(0.5, plan_dur_s), 1)
                        continue
                    el = s.actual_min if s.actual_min is not None else round(s.est_min * ((s.progress_pct or 0.0) / 100.0), 1)
                    if run_started_utc and s.started_at:
                        try:
                            t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
                            t_s = datetime.strptime(s.started_at, "%Y-%m-%dT%H:%M:%SZ")
                            s.start_min = round(max(0.0, (t_s - t_run).total_seconds() / 60.0), 2)
                            el = round(max(0.1, live_now_min - s.start_min), 2)
                            s.actual_min = round(el, 1)
                            plan_dur_s = (
                                s.planned_end_min - s.planned_start_min
                                if s.planned_end_min is not None and s.planned_start_min is not None
                                else s.est_min
                            )
                            raw_pct = float(s.progress_pct or 0.0)
                            ev_proj_s = ev_s.get("projected_min")
                            ev_el_s = ev_s.get("elapsed_min")
                            if ev_proj_s is not None and float(ev_proj_s) > 0:
                                # Count one-time pre-row startup/warmup overhead (`el - ev_el_s`) ONCE instead of
                                # scaling total wall-clock `el` by `100 / raw_pct`.
                                ev_el_f = max(0.0, float(ev_el_s)) if ev_el_s is not None else 0.0
                                rem_obs = max(0.5, float(ev_proj_s) - ev_el_f)
                                if raw_pct < 15.0 and ev_el_f < 2.0:
                                    w = max(0.0, min(1.0, raw_pct / 15.0))
                                    rem_plan = max(0.5, max(0.5, plan_dur_s) - el)
                                    rem_est = w * rem_obs + (1.0 - w) * rem_plan
                                else:
                                    rem_est = rem_obs
                                s.est_min = round(max(el + 0.5, el + rem_est), 2)
                            elif raw_pct >= 5.0 and el >= 1.5 and ev_s:
                                # Only extrapolate from `raw_pct` when `eval_progress` actually supplied an observed
                                # row/item completion ratio for this task (never from stale previous-pass wall pct).
                                obs_pct = float(ev_s.get("progress_pct") or raw_pct)
                                est_from_pct = el / max(0.01, obs_pct / 100.0)
                                if obs_pct < 20.0:
                                    w = max(0.0, min(1.0, (obs_pct - 5.0) / 15.0))
                                    est_from_pct = w * est_from_pct + (1.0 - w) * max(plan_dur_s, el + 0.5)
                                s.est_min = round(max(el + 0.5, est_from_pct), 2)
                            else:
                                s.est_min = round(max(s.est_min, el + 0.5), 2)
                            s.end_min = round(s.start_min + s.est_min, 2)
                            # Keep green elapsed bar aligned cleanly to global NOW cursor on every node.
                            s.progress_pct = round(max(1.0, min(99.5, 100.0 * el / s.est_min)), 1)
                            s.live_delta_min = round((s.end_min - s.start_min) - max(0.5, plan_dur_s), 1)
                            continue
                        except ValueError:
                            pass
                    aligned_start = round(max(s.start_min, live_now_min - el), 2)
                    if aligned_start > s.start_min + 0.2:
                        s.start_min = aligned_start
                        s.end_min = round(aligned_start + s.est_min, 2)

    cfg_task_ids = {t.id for t in cfg.tasks}
    slots_match_cfg = all(s.task_id in cfg_task_ids for s in slots)
    has_active_and_pending = any(s.status != "pending" for s in slots) and any(s.status == "pending" for s in slots)
    if (any_overlaid or has_active_and_pending) and slots_match_cfg and any(s.status == "pending" for s in slots):
        eff_now = live_now_min if live_now_min is not None else 0.0
        if eff_now <= 0.0 and run_started_utc and any(s.status in ("running", "done", "failed") for s in slots):
            try:
                t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
                eff_now = round(max(0.0, (datetime.now(UTC).replace(tzinfo=None) - t_run).total_seconds() / 60.0), 2)
                live_now_min = eff_now
            except ValueError:
                pass
        if eff_now <= 0.0 and any(s.status in ("done", "failed") for s in slots):
            eff_now = round(max((s.end_min for s in slots if s.status in ("done", "failed")), default=0.0), 2)
            if live_now_min is None:
                live_now_min = eff_now
        # Ensure running tasks with no incremental JSONL row counter (e.g. `diag-loop-64k` or pack build)
        # still report live wall-clock elapsed time, projected duration, and time-axis progress_pct != 0%.
        if eff_now > 0.0 and run_started_utc:
            try:
                t_run = datetime.strptime(run_started_utc, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                t_run = None
            if t_run is not None:
                for s in slots:
                    if s.status != "running" or s.segments or not s.started_at:
                        continue
                    if s.actual_min is not None and float(s.progress_pct or 0.0) > 0.0:
                        continue
                    try:
                        t_s = datetime.strptime(s.started_at, "%Y-%m-%dT%H:%M:%SZ")
                    except ValueError:
                        continue
                    s.start_min = round(max(0.0, (t_s - t_run).total_seconds() / 60.0), 2)
                    el = round(max(0.1, eff_now - s.start_min), 2)
                    s.actual_min = round(el, 1)
                    s.est_min = round(max(s.est_min, el + 0.5), 2)
                    s.end_min = round(s.start_min + s.est_min, 2)
                    s.progress_pct = round(max(1.0, min(99.0, 100.0 * el / max(0.5, s.est_min))), 1)
                    plan_dur_s = (
                        s.planned_end_min - s.planned_start_min
                        if s.planned_end_min is not None and s.planned_start_min is not None
                        else s.est_min
                    )
                    s.live_delta_min = round((s.end_min - s.start_min) - max(0.5, plan_dur_s), 1)
        re_slots, live_ms = compute_schedule(
            cfg,
            optimize=True,
            speed_scale=speed_scale,
            history_medians=history_medians,
            fixed_slots=slot_map,
            now_min=eff_now,
        )
        re_dicts = [s.model_dump() for s in re_slots]
        if any(s.status == "running" for s in re_slots):
            eff_status = "running"
        elif any(s.status == "paused" for s in re_slots):
            eff_status = "paused"
        elif any(s.status == "failed" for s in re_slots):
            eff_status = "failed"
        elif all(s.status in ("done", "skipped") for s in re_slots):
            eff_status = "completed"
        else:
            eff_status = "running"
        return re_dicts, plan_ms, round(live_ms, 1), live_now_min, eff_status

    live_ms = round(max((s.end_min for s in slots), default=base_makespan), 1)
    for s in slots:
        if s.planned_end_min is not None:
            s.live_delta_min = round(s.end_min - s.planned_end_min, 1)
    eff_status = (
        "running"
        if any(s.status == "running" for s in slots)
        else ("completed" if slots and all(s.status == "done" for s in slots) else "planned")
    )
    if live_now_min is None and any(s.status == "done" for s in slots):
        live_now_min = round(max((s.end_min for s in slots if s.status == "done"), default=0.0), 1)
    if failed_end > (live_now_min or 0.0):
        live_now_min = round(failed_end, 2)
    return [s.model_dump() for s in slots], plan_ms, live_ms, live_now_min, eff_status


def _parse_eval_diag_text(text: str) -> dict[str, Any]:
    """Extract BF16 val losses (`vals`, `ans_vals`, `ref_kls`, `stock_vals`) and `--diag` from `eval-diag.log` or `train.log`."""
    vals: dict[str, float] = {}
    ans_vals: dict[str, float] = {}
    ref_kls: dict[str, float] = {}
    stock_vals: dict[str, float] = {}
    cur_val = "val"
    diag: dict[str, float] = {}
    for ln in text.splitlines():
        m_hdr = re.search(r"===\s*(?:BF16\s+)?val:?\s+([^\s=]+)\s*===", ln)
        if m_hdr:
            cur_val = m_hdr.group(1).replace(".jsonl", "")
            continue
        m_vl = re.search(r"val loss\s+([0-9.]+)", ln)
        if m_vl:
            vals[cur_val] = round(float(m_vl.group(1)), 4)
            m_ans = re.search(r"ans_loss\s+([0-9.]+)", ln)
            if m_ans:
                ans_vals[cur_val] = round(float(m_ans.group(1)), 4)
            continue
        m_rk = re.search(r"\bref_kl\s+([0-9.]+)", ln)
        if m_rk:
            ref_kls[cur_val] = round(float(m_rk.group(1)), 5)
            m_st = re.search(r"stock_loss\s+([0-9.]+)", ln)
            if m_st:
                stock_vals[cur_val] = round(float(m_st.group(1)), 4)
            continue
        m_d = re.search(
            r"T=0\.7.*?own_oth\s+([0-9.]+).*?own_en\s+([0-9.]+).*?CE\s+([0-9.]+).*?H\s+([0-9.]+)",
            ln,
        )
        if m_d:
            diag = {
                "own_oth": round(float(m_d.group(1)), 4),
                "own_en": round(float(m_d.group(2)), 4),
                "ce": round(float(m_d.group(3)), 4),
                "h": round(float(m_d.group(4)), 4),
            }
            continue
        m_ao = re.search(
            r"answer\s+other\s+n\s+\d+.*?\(at\s+0\.7:\s*([0-9.]+)\).*?CE\s+([0-9.]+)\s+H\s+([0-9.]+)",
            ln,
        )
        if m_ao:
            diag["own_oth"] = round(float(m_ao.group(1)), 4)
            diag["ce"] = round(float(m_ao.group(2)), 4)
            diag["h"] = round(float(m_ao.group(3)), 4)
            continue
        m_ae = re.search(r"answer\s+other\s+English words:.*?\(at\s+0\.7:\s*([0-9.]+)\)", ln)
        if m_ae:
            diag["own_en"] = round(float(m_ae.group(1)), 4)
    return {
        "vals": vals,
        "ans_vals": ans_vals,
        "ref_kls": ref_kls,
        "stock_vals": stock_vals,
        "diag": diag,
    }


def parse_train_series_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Parse JSONL training step rows (SFT, MOPD, OAPL) into compact chart-ready metric points."""
    pts: list[dict[str, Any]] = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if "step" not in r:
            continue
        oom = r.get("oom")
        oom_tot = int(oom[0]) if isinstance(oom, list) and oom else 0
        algo = str(r.get("algo") or "").lower()
        if not algo:
            if "dom_gap" in r or "abs_gap" in r:
                algo = "mopd"
            elif "delta_abs" in r:
                algo = "oapl"
            else:
                algo = "sft"
        dom_gap = r.get("dom_gap") if isinstance(r.get("dom_gap"), dict) else None
        dom_jsd = r.get("dom_jsd") if isinstance(r.get("dom_jsd"), dict) else None
        raw_tps = r.get("tok_per_s") if r.get("tok_per_s") is not None else r.get("tok_s")
        pts.append(
            {
                "algo": algo,
                "step": int(r["step"]),
                "of": int(r.get("of", 0) or 0),
                "loss": _parse_float(str(r.get("loss"))) if r.get("loss") is not None else None,
                "eval_loss": _parse_float(str(r.get("eval_loss"))) if r.get("eval_loss") is not None else None,
                "ban": _parse_float(str(r.get("ban"))) if r.get("ban") is not None else None,
                "words": _parse_float(str(r.get("words"))) if r.get("words") is not None else None,
                "kl": _parse_float(str(r.get("kl"))) if r.get("kl") is not None else None,
                "kl_only": _parse_float(str(r.get("kl_only"))) if r.get("kl_only") is not None else None,
                "abs_gap": _parse_float(str(r.get("abs_gap"))) if r.get("abs_gap") is not None else None,
                "rev_kl": _parse_float(str(r.get("rev_kl"))) if r.get("rev_kl") is not None else None,
                "dom_t1": _parse_float(str(dom_gap.get("t1"))) if dom_gap and dom_gap.get("t1") is not None else None,
                "dom_t2": _parse_float(str(dom_gap.get("t2"))) if dom_gap and dom_gap.get("t2") is not None else None,
                "dom_t3": _parse_float(str(dom_gap.get("t3"))) if dom_gap and dom_gap.get("t3") is not None else None,
                "dom_jsd": dom_jsd,
                "delta_abs": _parse_float(str(r.get("delta_abs"))) if r.get("delta_abs") is not None else None,
                "ratio": _parse_float(str(r.get("ratio"))) if r.get("ratio") is not None else None,
                "ent": _parse_float(str(r.get("ent"))) if r.get("ent") is not None else None,
                "gnorm": _parse_float(str(r.get("gnorm"))) if r.get("gnorm") is not None else None,
                "tok_per_s": _parse_float(str(raw_tps)) if raw_tps is not None else None,
                "lr": _parse_float(str(r.get("lr"))) if r.get("lr") is not None else None,
                "peak_gib": _parse_float(str(r.get("peak_gib"))) if r.get("peak_gib") is not None else None,
                "min": _parse_float(str(r.get("min"))) if r.get("min") is not None else None,
                "oom": oom_tot,
            }
        )
    return pts


_LAST_GOOD_TRAIN_METRICS: dict[str, Any] = {}


def _read_local_train_run(run_name: str, limit: int) -> tuple[list[str], str]:
    rdir = resolve_path(f"runs/train/{run_name}")
    raw_lines: list[str] = []
    eval_text = ""
    lp = rdir / "log.jsonl"
    if lp.is_file():
        with contextlib.suppress(OSError):
            raw_lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
    ep = rdir / "eval-diag.log"
    if ep.is_file():
        with contextlib.suppress(OSError):
            eval_text = ep.read_text(encoding="utf-8", errors="replace")
    else:
        tp = rdir / "train.log"
        if tp.is_file():
            with contextlib.suppress(OSError):
                eval_text = "\n".join(tp.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
    return raw_lines, eval_text


def _latest_local_train_run() -> tuple[str, str] | None:
    tdir = resolve_path("runs/train")
    if not tdir.is_dir():
        return None
    best: Path | None = None
    best_mt = 0.0
    for cand in tdir.glob("*/log.jsonl"):
        if cand.parent.name.startswith("_"):
            continue
        try:
            mt = cand.stat().st_mtime
            if mt > best_mt:
                best_mt = mt
                best = cand
        except OSError:
            continue
    if best is None:
        return None
    st = "completed" if (best.parent / "final" / "adapter_model.safetensors").is_file() else "paused"
    return best.parent.name, st


_REMOTE_TRAIN_CACHE: dict[str, Any] = {"at": 0.0, "res": None}
_REMOTE_RUN_CACHE: dict[str, tuple[float, tuple[str, str, list[str], str] | None]] = {}


def _fetch_remote_train_run(
    cfg: MultiNodeTopologyConfig, run_name: str, limit: int, timeout_s: float
) -> tuple[str, str, list[str], str] | None:
    """Fetch a specific run's `log.jsonl` + `eval-diag.log` from an SSH peer (cached 30s per run_name)."""
    if not run_name or not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        return None
    now = time.time()
    cached = _REMOTE_RUN_CACHE.get(run_name)
    if cached is not None and (now - cached[0]) < 30.0:
        return cached[1]
    res: tuple[str, str, list[str], str] | None = None
    # Prefer nodes with the `train` capability first so we hit the training host on the first SSH call.
    ordered_nodes = sorted(
        (n for n in cfg.nodes if n.enabled),
        key=lambda n: (0 if "train" in (n.capabilities or []) else 1, n.id),
    )
    rdir = f"runs/train/{run_name}"
    for node in ordered_nodes:
        mode, detail, _ = resolve_node_transport(node)
        if mode != "ssh" or not detail:
            continue
        workdir = node.remote_workdir or "."
        remote = (
            f"cd {workdir} 2>/dev/null && "
            f'if [ -f "{rdir}/log.jsonl" ]; then '
            'echo "___HAS_LOG___"; '
            f'tail -n {int(limit)} "{rdir}/log.jsonl"; '
            'echo "___EVAL_DIAG___"; '
            f'if [ -f "{rdir}/eval-diag.log" ]; then tail -n 120 "{rdir}/eval-diag.log"; '
            f'elif [ -f "{rdir}/train.log" ]; then tail -n 80 "{rdir}/train.log"; fi; '
            'echo "___FINAL___"; '
            f'if [ -f "{rdir}/final/adapter_model.safetensors" ]; then echo yes; else echo no; fi; '
            "fi"
        )
        try:
            out = run_capture(
                [
                    resolve_ssh_bin(),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(max(2, timeout_s - 1))}",
                    detail,
                    remote,
                ],
                timeout_s=timeout_s + 2.0,
                text=True,
                check=True,
            ).stdout
        except Exception:
            continue
        if "___HAS_LOG___" not in out:
            continue
        _, _, rest = out.partition("___HAS_LOG___\n")
        log_part, _, tail = rest.partition("___EVAL_DIAG___")
        eval_text, _, fin = tail.partition("___FINAL___")
        state = "completed" if fin.strip().startswith("yes") else "paused"
        res = (node.id, state, log_part.splitlines(), eval_text)
        break
    _REMOTE_RUN_CACHE[run_name] = (now, res)
    return res


def _latest_remote_train_run(
    cfg: MultiNodeTopologyConfig, limit: int, timeout_s: float
) -> tuple[str, str, str, list[str], str] | None:
    """Newest non-scratch training run of an SSH node (log lines, eval-diag text, state), for when it is done.

    A run trained on the peer node keeps its `runs/train/<run>/log.jsonl` there after the process exits; the local
    archive has no copy. Cached for 30 s so every dashboard poll does not pay an ssh round trip.
    """
    now = time.time()
    if now - float(_REMOTE_TRAIN_CACHE.get("at") or 0.0) < 30.0:
        return _REMOTE_TRAIN_CACHE.get("res")
    res: tuple[str, str, str, list[str], str] | None = None
    for node in cfg.nodes:
        if not node.enabled:
            continue
        mode, detail, _ = resolve_node_transport(node)
        if mode != "ssh" or not detail:
            continue
        workdir = node.remote_workdir or "."
        remote = (
            f"cd {workdir} 2>/dev/null && "
            'd=$(ls -t runs/train/*/log.jsonl 2>/dev/null | grep -v "/_" | head -1); '
            'if [ -n "$d" ]; then dir=$(dirname "$d"); '
            'echo "___RUN_DIR___$(basename "$dir")"; '
            f'tail -n {int(limit)} "$d"; '
            'echo "___EVAL_DIAG___"; tail -n 120 "$dir/eval-diag.log" 2>/dev/null; '
            'echo "___FINAL___"; '
            'if [ -f "$dir/final/adapter_model.safetensors" ]; then echo yes; else echo no; fi; fi'
        )
        try:
            out = run_capture(
                [
                    resolve_ssh_bin(),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(max(2, timeout_s - 1))}",
                    detail,
                    remote,
                ],
                timeout_s=timeout_s + 2.0,
                text=True,
                check=True,
            ).stdout
        except Exception:
            continue
        if "___RUN_DIR___" not in out:
            continue
        _, _, rest = out.partition("___RUN_DIR___")
        rname, _, rest = rest.partition("\n")
        log_part, _, tail = rest.partition("___EVAL_DIAG___")
        eval_text, _, fin = tail.partition("___FINAL___")
        state = "completed" if fin.strip().startswith("yes") else "paused"
        res = (rname.strip(), node.id, state, log_part.splitlines(), eval_text)
        break
    _REMOTE_TRAIN_CACHE["at"] = now
    _REMOTE_TRAIN_CACHE["res"] = res
    return res


_MT_CATALOG_CACHE: dict[str, Any] = {"at": 0.0, "runs": {}, "rollouts": {}}


def _downsample_spark(pts: list[dict[str, Any]], max_pts: int = 24) -> list[dict[str, Any]]:
    if not pts:
        return []
    if len(pts) <= max_pts:
        sel = pts
    else:
        idxs = sorted({round(i * (len(pts) - 1) / (max_pts - 1)) for i in range(max_pts)})
        sel = [pts[i] for i in idxs]
    out: list[dict[str, Any]] = []
    for p in sel:
        row: dict[str, Any] = {"s": p.get("step")}
        if p.get("loss") is not None:
            row["l"] = round(float(p["loss"]), 4)
        if p.get("kl") is not None:
            row["k"] = round(float(p["kl"]), 4)
        if p.get("dom_t1") is not None:
            row["t1"] = round(float(p["dom_t1"]), 4)
        if p.get("dom_t2") is not None:
            row["t2"] = round(float(p["dom_t2"]), 4)
        if p.get("dom_t3") is not None:
            row["t3"] = round(float(p["dom_t3"]), 4)
        if p.get("delta_abs") is not None:
            row["d"] = round(float(p["delta_abs"]), 5)
        out.append(row)
    return out


def _summarize_catalog_entry(
    run_name: str,
    node_id: str,
    state: str,
    raw_lines: list[str],
    eval_text: str,
    mtime: float,
) -> dict[str, Any] | None:
    pts = parse_train_series_lines(raw_lines)
    if not pts:
        return None
    last = pts[-1]
    algo = str(last.get("algo") or "sft").lower()
    ev = _parse_eval_diag_text(eval_text) if eval_text.strip() else {"vals": {}, "ans_vals": {}, "ref_kls": {}, "stock_vals": {}, "diag": {}}

    def _first_val(key: str) -> float | None:
        for p in pts:
            if p.get(key) is not None:
                return float(p[key])
        return None

    def _last_val(key: str) -> float | None:
        for p in reversed(pts):
            if p.get(key) is not None:
                return float(p[key])
        return None

    step = int(last.get("step") or 0)
    of = int(last.get("of") or 0)
    if state == "completed" and of > 0:
        step = max(step, of)
    pct = round(100.0 * min(1.0, step / of), 1) if of > 0 else (100.0 if state == "completed" else 0.0)
    return {
        "run_name": run_name,
        "node_id": node_id,
        "state": state,
        "algo": algo,
        "step": step,
        "of": of,
        "pct": pct,
        "loss_first": _first_val("loss"),
        "loss": _last_val("loss"),
        "kl": _last_val("kl"),
        "kl_only": _last_val("kl_only"),
        "ban": _last_val("ban"),
        "words": _last_val("words"),
        "rev_kl": _last_val("rev_kl"),
        "abs_gap": _last_val("abs_gap"),
        "dom_t1_first": _first_val("dom_t1"),
        "dom_t1": _last_val("dom_t1"),
        "dom_t2_first": _first_val("dom_t2"),
        "dom_t2": _last_val("dom_t2"),
        "dom_t3_first": _first_val("dom_t3"),
        "dom_t3": _last_val("dom_t3"),
        "delta_abs": _last_val("delta_abs"),
        "ent": _last_val("ent"),
        "gnorm": _last_val("gnorm"),
        "tok_per_s": _last_val("tok_per_s"),
        "lr": _last_val("lr"),
        "min": _last_val("min"),
        "peak_gib": _last_val("peak_gib"),
        "n_pts": len(pts),
        "spark": _downsample_spark(pts, max_pts=24),
        "eval": ev,
        "mtime": float(mtime),
    }


def _scan_local_rollouts() -> dict[str, dict[str, int]]:
    """Scan local `runs/pipeline/<base>/` and `runs/<base>_{mopd,oapl}/` rollout JSONL line counts."""
    out: dict[str, dict[str, int]] = {}
    runs_dir = resolve_path("runs")
    if not runs_dir.is_dir():
        return out

    def _cnt(p: Path) -> int:
        if not p.is_file():
            return 0
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                return sum(1 for ln in fh if ln.strip())
        except OSError:
            return 0

    def _contrast(p: Path) -> int:
        if not p.is_file():
            return 0
        ct = 0
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    g = json.loads(ln)
                    rews = [float(x.get("reward", 0.0)) for x in (g.get("rollouts") or [])]
                    if len(rews) >= 2 and (max(rews) - min(rews)) > 1e-4:
                        ct += 1
        except Exception:
            pass
        return ct

    pipe_root = runs_dir / "pipeline"
    if pipe_root.is_dir():
        for d in pipe_root.iterdir():
            if not d.is_dir() or d.name.startswith("_"):
                continue
            b = d.name
            rec = out.setdefault(b, {})
            rec["prompts_mopd"] = max(rec.get("prompts_mopd", 0), _cnt(d / "prompts_mopd.jsonl"))
            rec["rollouts_mopd_r1"] = max(rec.get("rollouts_mopd_r1", 0), _cnt(d / "rollouts_mopd_r1.jsonl"))
            rec["rollouts_mopd_r2"] = max(rec.get("rollouts_mopd_r2", 0), _cnt(d / "rollouts_mopd_r2.jsonl"))
            rec["prompts_oapl"] = max(rec.get("prompts_oapl", 0), _cnt(d / "prompts_oapl.jsonl"))
            rec["rollouts_oapl"] = max(rec.get("rollouts_oapl", 0), _cnt(d / "rollouts_oapl.jsonl"))
            rec["oapl_contrast"] = max(rec.get("oapl_contrast", 0), _contrast(d / "rollouts_oapl.jsonl"))

    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        m_m = re.match(r"^([A-Za-z0-9-]+)_mopd$", d.name)
        if m_m:
            b = m_m.group(1)
            rec = out.setdefault(b, {})
            r1 = max(_cnt(d / "rollouts_mopd_r1.jsonl"), _cnt(d / "rollouts_mopd_v2.jsonl"))
            r2 = _cnt(d / "rollouts_mopd_r2.jsonl")
            pm = _cnt(d / "prompts_mopd.jsonl") or max(r1, r2)
            rec["prompts_mopd"] = max(rec.get("prompts_mopd", 0), pm)
            rec["rollouts_mopd_r1"] = max(rec.get("rollouts_mopd_r1", 0), r1)
            rec["rollouts_mopd_r2"] = max(rec.get("rollouts_mopd_r2", 0), r2)
        m_o = re.match(r"^([A-Za-z0-9-]+)_oapl$", d.name)
        if m_o:
            b = m_o.group(1)
            rec = out.setdefault(b, {})
            rf = d / "rollouts_oapl.jsonl"
            if not rf.is_file():
                rf = d / f"rollouts_{b}_oapl.jsonl"
            ro = _cnt(rf)
            po = _cnt(d / "prompts_oapl.jsonl") or ro
            rec["prompts_oapl"] = max(rec.get("prompts_oapl", 0), po)
            rec["rollouts_oapl"] = max(rec.get("rollouts_oapl", 0), ro)
            rec["oapl_contrast"] = max(rec.get("oapl_contrast", 0), _contrast(rf))
    return out


def _scan_local_train_catalog(max_runs: int = 40) -> dict[str, dict[str, Any]]:
    tdir = resolve_path("runs/train")
    if not tdir.is_dir():
        return {}
    skip_prefixes = ("_", "bench", "smoke", "profile")
    cands = sorted(
        (p for p in tdir.glob("*/log.jsonl") if not any(p.parent.name.startswith(s) for s in skip_prefixes)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:max_runs]
    out: dict[str, dict[str, Any]] = {}
    for lp in cands:
        rname = lp.parent.name
        try:
            mt = lp.stat().st_mtime
            raw_lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-160:]
        except OSError:
            continue
        eval_text = ""
        ep = lp.parent / "eval-diag.log"
        if ep.is_file():
            with contextlib.suppress(OSError):
                eval_text = ep.read_text(encoding="utf-8", errors="replace")
        elif (lp.parent / "train.log").is_file():
            with contextlib.suppress(OSError):
                eval_text = "\n".join((lp.parent / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
        has_final = (lp.parent / "final" / "adapter_model.safetensors").is_file()
        st = "completed" if has_final else "paused"
        ent = _summarize_catalog_entry(rname, "local", st, raw_lines, eval_text, mt)
        if ent is not None:
            out[rname] = ent
    return out


_REMOTE_CATALOG_PY = r"""
import json, os, pathlib, re
root = pathlib.Path("runs")
tdir = root / "train"
skip = ("_", "bench", "smoke", "profile")
runs = {}
if tdir.is_dir():
    cands = sorted(
        [p for p in tdir.glob("*/log.jsonl") if not any(p.parent.name.startswith(s) for s in skip)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:36]
    for lp in cands:
        rdir = lp.parent
        rn = rdir.name
        try:
            mt = lp.stat().st_mtime
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-160:]
        except Exception:
            continue
        ev = ""
        ep = rdir / "eval-diag.log"
        tp = rdir / "train.log"
        if ep.is_file():
            try:
                ev = "\n".join(ep.read_text(encoding="utf-8", errors="replace").splitlines()[-120:])
            except Exception:
                pass
        elif tp.is_file():
            try:
                ev = "\n".join(tp.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
            except Exception:
                pass
        has_fin = (rdir / "final" / "adapter_model.safetensors").is_file()
        runs[rn] = {"mtime": mt, "has_final": has_fin, "lines": lines, "eval_text": ev}

def _cnt(p):
    if not p.is_file():
        return 0
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0

def _ct(p):
    if not p.is_file():
        return 0
    c = 0
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip():
                    continue
                g = json.loads(ln)
                rews = [float(x.get("reward", 0.0)) for x in (g.get("rollouts") or [])]
                if len(rews) >= 2 and (max(rews) - min(rews)) > 1e-4:
                    c += 1
    except Exception:
        pass
    return c

rollouts = {}
pdir = root / "pipeline"
if pdir.is_dir():
    for d in pdir.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        rollouts[d.name] = {
            "prompts_mopd": _cnt(d / "prompts_mopd.jsonl"),
            "rollouts_mopd_r1": _cnt(d / "rollouts_mopd_r1.jsonl"),
            "rollouts_mopd_r2": _cnt(d / "rollouts_mopd_r2.jsonl"),
            "prompts_oapl": _cnt(d / "prompts_oapl.jsonl"),
            "rollouts_oapl": _cnt(d / "rollouts_oapl.jsonl"),
            "oapl_contrast": _ct(d / "rollouts_oapl.jsonl"),
        }
if root.is_dir():
    for d in root.iterdir():
        if not d.is_dir():
            continue
        m = re.match(r"^([A-Za-z0-9-]+)_mopd$", d.name)
        if m:
            b = m.group(1)
            rec = rollouts.setdefault(b, {})
            r1 = max(_cnt(d / "rollouts_mopd_r1.jsonl"), _cnt(d / "rollouts_mopd_v2.jsonl"))
            r2 = _cnt(d / "rollouts_mopd_r2.jsonl")
            pm = _cnt(d / "prompts_mopd.jsonl") or max(r1, r2)
            rec["prompts_mopd"] = max(rec.get("prompts_mopd", 0), pm)
            rec["rollouts_mopd_r1"] = max(rec.get("rollouts_mopd_r1", 0), r1)
            rec["rollouts_mopd_r2"] = max(rec.get("rollouts_mopd_r2", 0), r2)
        m = re.match(r"^([A-Za-z0-9-]+)_oapl$", d.name)
        if m:
            b = m.group(1)
            rec = rollouts.setdefault(b, {})
            rf = d / "rollouts_oapl.jsonl"
            if not rf.is_file():
                rf = d / f"rollouts_{b}_oapl.jsonl"
            ro = _cnt(rf)
            po = _cnt(d / "prompts_oapl.jsonl") or ro
            rec["prompts_oapl"] = max(rec.get("prompts_oapl", 0), po)
            rec["rollouts_oapl"] = max(rec.get("rollouts_oapl", 0), ro)
            rec["oapl_contrast"] = max(rec.get("oapl_contrast", 0), _ct(rf))
print(json.dumps({"runs": runs, "rollouts": rollouts}, ensure_ascii=False))
"""


def _fetch_remote_train_catalog(
    cfg: MultiNodeTopologyConfig,
    timeout_s: float = 8.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """Single batched SSH snapshot of remote `train` node runs & rollouts (cached 15s)."""
    now = time.time()
    if now - float(_MT_CATALOG_CACHE.get("at") or 0.0) < 15.0:
        return dict(_MT_CATALOG_CACHE.get("runs") or {}), dict(_MT_CATALOG_CACHE.get("rollouts") or {})
    runs_out: dict[str, dict[str, Any]] = {}
    roll_out: dict[str, dict[str, int]] = {}
    ordered = sorted(
        (n for n in cfg.nodes if n.enabled),
        key=lambda n: (0 if "train" in (n.capabilities or []) else 1, n.id),
    )
    for node in ordered:
        mode, detail, _ = resolve_node_transport(node)
        if mode != "ssh" or not detail:
            continue
        workdir = node.remote_workdir or "."
        b64 = base64.b64encode(_REMOTE_CATALOG_PY.encode("utf-8")).decode("ascii")
        remote = f"cd {workdir} 2>/dev/null && python3 -c \"import base64; exec(base64.b64decode('{b64}').decode())\""
        try:
            raw = run_capture(
                [
                    resolve_ssh_bin(),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(max(2, timeout_s - 2))}",
                    detail,
                    remote,
                ],
                timeout_s=timeout_s + 2.0,
                text=True,
                check=True,
            ).stdout
            blob = json.loads(raw)
        except Exception:
            continue
        for rn, rec in (blob.get("runs") or {}).items():
            st = "completed" if rec.get("has_final") else "paused"
            ent = _summarize_catalog_entry(
                rn,
                node.id,
                st,
                list(rec.get("lines") or []),
                str(rec.get("eval_text") or ""),
                float(rec.get("mtime") or 0.0),
            )
            if ent is not None and (rn not in runs_out or ent["mtime"] > runs_out[rn]["mtime"]):
                runs_out[rn] = ent
        for b, rc in (blob.get("rollouts") or {}).items():
            dst = roll_out.setdefault(b, {})
            for k, v in (rc or {}).items():
                dst[k] = max(int(dst.get(k, 0)), int(v or 0))
        if runs_out:
            break
    if runs_out or roll_out or not _MT_CATALOG_CACHE.get("runs"):
        _MT_CATALOG_CACHE["at"] = now
        _MT_CATALOG_CACHE["runs"] = runs_out
        _MT_CATALOG_CACHE["rollouts"] = roll_out
    return dict(_MT_CATALOG_CACHE.get("runs") or {}), dict(_MT_CATALOG_CACHE.get("rollouts") or {})


def collect_train_catalog(
    cfg: MultiNodeTopologyConfig,
    tels: list[NodeTelemetry],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """Merge local + remote training catalogs and overlay live running telemetry."""
    runs = _scan_local_train_catalog(max_runs=40)
    rollouts = _scan_local_rollouts()
    rem_runs, rem_rolls = _fetch_remote_train_catalog(cfg)
    for rn, ent in rem_runs.items():
        if rn not in runs or float(ent.get("mtime") or 0.0) >= float(runs[rn].get("mtime") or 0.0):
            runs[rn] = ent
    for b, rc in rem_rolls.items():
        dst = rollouts.setdefault(b, {})
        for k, v in rc.items():
            dst[k] = max(int(dst.get(k, 0)), int(v or 0))

    # Overlay live running telemetry so active step/loss/tok_s stay fresh every 5s
    for t in tels:
        rname = (t.active_train_run or "").strip()
        if not t.online or not rname or rname.startswith("_"):
            continue
        cur = runs.get(rname)
        if t.active_train_state == "running":
            if cur is None:
                step = t.active_train_step or 0
                of = t.active_train_total or 0
                runs[rname] = {
                    "run_name": rname,
                    "node_id": t.node_id,
                    "state": "running",
                    "algo": _infer_train_mode(rname).lower(),
                    "step": step,
                    "of": of,
                    "pct": round(100.0 * min(1.0, step / of), 1) if of > 0 else 0.0,
                    "loss": t.active_train_loss,
                    "kl": t.active_train_kl,
                    "tok_per_s": t.active_train_tok_s,
                    "min": t.active_train_elapsed_min,
                    "eta_min": t.active_train_eta_min,
                    "spark": [],
                    "eval": {"vals": {}, "ans_vals": {}, "ref_kls": {}, "stock_vals": {}, "diag": {}},
                    "mtime": time.time(),
                }
            else:
                cur = dict(cur)
                cur["state"] = "running"
                cur["node_id"] = t.node_id
                if t.active_train_step is not None:
                    cur["step"] = max(int(cur.get("step") or 0), int(t.active_train_step))
                if t.active_train_total is not None:
                    cur["of"] = int(t.active_train_total)
                if cur.get("of"):
                    cur["pct"] = round(100.0 * min(1.0, (cur["step"] or 0) / cur["of"]), 1)
                if t.active_train_loss is not None:
                    cur["loss"] = t.active_train_loss
                if t.active_train_kl is not None:
                    cur["kl"] = t.active_train_kl
                if t.active_train_tok_s is not None:
                    cur["tok_per_s"] = t.active_train_tok_s
                if t.active_train_elapsed_min is not None:
                    cur["min"] = t.active_train_elapsed_min
                if t.active_train_eta_min is not None:
                    cur["eta_min"] = t.active_train_eta_min
                cur["mtime"] = time.time()
                runs[rname] = cur
    return runs, rollouts


def _val_pick(d: dict[str, Any], *substrings: str) -> float | None:
    if not isinstance(d, dict):
        return None
    for sub in substrings:
        for k, v in d.items():
            if sub in k.lower() and v is not None:
                return float(v)
    return None


def build_multi_teacher_pipelines(
    catalog: dict[str, dict[str, Any]],
    rollouts_by_base: dict[str, dict[str, int]],
    *,
    selected_run: str = "",
    live_run: str = "",
) -> dict[str, Any]:
    """Group specialist teachers (`T1`/`T2`/`T3`), MOPD fusion (`R1`/`R2`), and OAPL stages per pipeline round."""
    grouped: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for rname, ent in catalog.items():
        m = _MT_RUN_RE.match(rname)
        if not m:
            continue
        base = m.group(1)
        kind = m.group(2).lower()
        variant = (m.group(3) or "").strip()
        grouped.setdefault(base, []).append((kind, variant, ent))

    for base in rollouts_by_base:
        if base not in grouped and not base.startswith("_"):
            grouped.setdefault(base, [])

    pipelines: dict[str, dict[str, Any]] = {}
    base_order: list[tuple[float, str]] = []

    for base, items in grouped.items():
        t1_items = sorted([x for x in items if x[0] == "t1"], key=lambda x: float(x[2].get("mtime") or 0.0))
        t2_items = sorted([x for x in items if x[0] == "t2"], key=lambda x: float(x[2].get("mtime") or 0.0))
        mopd_items = sorted([x for x in items if x[0] == "mopd"], key=lambda x: float(x[2].get("mtime") or 0.0))
        oapl_items = sorted(
            [x for x in items if x[0] in ("oapl", "rl_oapl")],
            key=lambda x: float(x[2].get("mtime") or 0.0),
        )

        # Collect empirical stock baselines from any teacher/stage eval-diag logs in this pipeline
        stock_vals: dict[str, float] = {}
        for _, _, ent in items:
            sv = (ent.get("eval") or {}).get("stock_vals") or {}
            for k, v in sv.items():
                stock_vals.setdefault(k, float(v))

        def _make_card(
            stage_num: int,
            stage_key: str,
            badge: str,
            title: str,
            ent: dict[str, Any] | None,
            *,
            accent: str = "accent",
            subtitle: str = "",
        ) -> dict[str, Any]:
            if ent is None:
                return {
                    "stage_num": stage_num,
                    "stage_key": stage_key,
                    "badge": badge,
                    "title": title,
                    "subtitle": subtitle,
                    "accent": accent,
                    "run_name": "",
                    "node_id": "",
                    "state": "pending",
                    "algo": stage_key,
                    "step": 0,
                    "of": 0,
                    "pct": 0.0,
                    "spark": [],
                    "eval": {"vals": {}, "ans_vals": {}, "ref_kls": {}, "stock_vals": {}, "diag": {}},
                    "metrics": {},
                }
            ev = ent.get("eval") or {}
            vals = ev.get("vals") or {}
            ans_vals = ev.get("ans_vals") or {}
            ref_kls = ev.get("ref_kls") or {}
            diag = ev.get("diag") or {}
            return {
                "stage_num": stage_num,
                "stage_key": stage_key,
                "badge": badge,
                "title": title,
                "subtitle": subtitle,
                "accent": accent,
                "run_name": ent["run_name"],
                "node_id": ent.get("node_id") or "",
                "state": ent.get("state") or "completed",
                "algo": ent.get("algo") or "sft",
                "step": ent.get("step") or 0,
                "of": ent.get("of") or 0,
                "pct": ent.get("pct") or 0.0,
                "tok_per_s": ent.get("tok_per_s"),
                "min": ent.get("min"),
                "eta_min": ent.get("eta_min"),
                "lr": ent.get("lr"),
                "peak_gib": ent.get("peak_gib"),
                "spark": ent.get("spark") or [],
                "eval": ev,
                "metrics": {
                    "loss_first": ent.get("loss_first"),
                    "loss": ent.get("loss"),
                    "kl": ent.get("kl"),
                    "kl_only": ent.get("kl_only"),
                    "ban": ent.get("ban"),
                    "words": ent.get("words"),
                    "rev_kl": ent.get("rev_kl"),
                    "abs_gap": ent.get("abs_gap"),
                    "dom_t1_first": ent.get("dom_t1_first"),
                    "dom_t1": ent.get("dom_t1"),
                    "dom_t2_first": ent.get("dom_t2_first"),
                    "dom_t2": ent.get("dom_t2"),
                    "dom_t3_first": ent.get("dom_t3_first"),
                    "dom_t3": ent.get("dom_t3"),
                    "delta_abs": ent.get("delta_abs"),
                    "ent": ent.get("ent"),
                    "gnorm": ent.get("gnorm"),
                    "val_core": _val_pick(vals, "core"),
                    "val_core_ans": _val_pick(ans_vals, "core"),
                    "val_euro6": _val_pick(vals, "euro6", "translit"),
                    "val_ldoc": _val_pick(vals, "ldoc"),
                    "val_pres": _val_pick(vals, "preserve"),
                    "pres_kl": _val_pick(ref_kls, "preserve"),
                    "core_kl": _val_pick(ref_kls, "core"),
                    "forb_oth": diag.get("own_oth"),
                    "forb_en": diag.get("own_en"),
                    "forb_h": diag.get("h"),
                },
            }

        stage1_teachers: list[dict[str, Any]] = []
        if t1_items:
            for _, var, ent in t1_items:
                lbl = f"T1 ({var})" if var else "T1"
                stage1_teachers.append(
                    _make_card(
                        1,
                        "t1",
                        lbl,
                        "Short Translation & Translit Specialist",
                        ent,
                        accent="accent",
                        subtitle="22-lang short trans · translit/SFX · format",
                    )
                )
        else:
            stage1_teachers.append(
                _make_card(
                    1,
                    "t1",
                    "T1",
                    "Short Translation & Translit Specialist",
                    None,
                    accent="accent",
                    subtitle="Pending Stage 1 SFT (`train-t1-short.toml`)",
                )
            )

        if t2_items:
            for _, var, ent in t2_items:
                lbl = f"T2 ({var})" if var else "T2"
                stage1_teachers.append(
                    _make_card(
                        1,
                        "t2",
                        lbl,
                        "Long-Doc & Batch Specialist",
                        ent,
                        accent="warn",
                        subtitle="Long-doc · structured Write/Edit batch · verbatim paths",
                    )
                )
        else:
            stage1_teachers.append(
                _make_card(
                    1,
                    "t2",
                    "T2",
                    "Long-Doc & Batch Specialist",
                    None,
                    accent="warn",
                    subtitle="Pending Stage 1 SFT (`train-t2-long.toml`)",
                )
            )

        # T3 Stock Reference Anchor card (empirical baseline from eval-diag logs)
        stage1_teachers.append(
            {
                "stage_num": 1,
                "stage_key": "t3",
                "badge": "T3",
                "title": "Stock Reference Anchor",
                "subtitle": "Unmodified Qwen4-35B-A3B (coding, math, agentic)",
                "accent": "ok",
                "run_name": "",
                "node_id": "base",
                "state": "reference",
                "algo": "ref",
                "step": 0,
                "of": 0,
                "pct": 100.0,
                "spark": [],
                "eval": {"vals": stock_vals, "ans_vals": {}, "ref_kls": {}, "stock_vals": stock_vals, "diag": {}},
                "metrics": {
                    "val_core": _val_pick(stock_vals, "core"),
                    "val_euro6": _val_pick(stock_vals, "euro6", "translit"),
                    "val_ldoc": _val_pick(stock_vals, "ldoc"),
                    "val_pres": _val_pick(stock_vals, "preserve"),
                    "pres_kl": 0.0,
                },
            }
        )

        stage2_mopd: list[dict[str, Any]] = []
        if mopd_items:
            for idx, (_, var, ent) in enumerate(mopd_items, start=1):
                lbl = f"MOPD {var.upper()}" if var else f"MOPD R{idx}"
                stage2_mopd.append(
                    _make_card(
                        2,
                        "mopd",
                        lbl,
                        f"Dense Top-32 FKL/JSD Fusion ({var or f'R{idx}'})",
                        ent,
                        accent="crit",
                        subtitle="T1 + T2 + T3=stock multi-teacher distillation",
                    )
                )
        else:
            stage2_mopd.append(
                _make_card(
                    2,
                    "mopd",
                    "MOPD R1/R2",
                    "Dense Top-32 Multi-Teacher Fusion",
                    None,
                    accent="crit",
                    subtitle="Pending Stage 2 (`svd_teachers` init -> R2 refresh)",
                )
            )

        stage3_oapl: list[dict[str, Any]] = []
        if oapl_items:
            for _, var, ent in oapl_items:
                lbl = f"OAPL ({var})" if var else "OAPL"
                stage3_oapl.append(
                    _make_card(
                        3,
                        "oapl",
                        lbl,
                        "Reinforced-Verifier OAPL (RL)",
                        ent,
                        accent="ok",
                        subtitle="6-slice verifier + wrapper-stripped MetricX-24 QE",
                    )
                )
        else:
            stage3_oapl.append(
                _make_card(
                    3,
                    "oapl",
                    "OAPL",
                    "Reinforced-Verifier OAPL (RL)",
                    None,
                    accent="ok",
                    subtitle="Pending Stage 3 (`G=4` MetricX-24 + script/loop/path reward)",
                )
            )

        all_real = [c for c in (*stage1_teachers, *stage2_mopd, *stage3_oapl) if c.get("run_name")]
        n_done = sum(1 for c in all_real if c["state"] == "completed")
        has_running = any(c["state"] == "running" for c in all_real)
        t1_done = any(c["state"] == "completed" for c in stage1_teachers if c["stage_key"] == "t1")
        t2_done = any(c["state"] == "completed" for c in stage1_teachers if c["stage_key"] == "t2")
        m_done_cnt = sum(1 for c in stage2_mopd if c["state"] == "completed")
        oapl_done = any(c["state"] == "completed" for c in stage3_oapl if c["run_name"])
        stages_done = int(t1_done and t2_done) + int(m_done_cnt > 0) + int(oapl_done)
        pipe_status = "running" if has_running else ("completed" if stages_done == 3 else "in_progress")

        # Stage-by-Stage Progression Table rows (Stock baseline -> T1 -> T2 -> MOPD -> OAPL)
        stage_rows: list[dict[str, Any]] = []
        if stock_vals:
            stage_rows.append(stage1_teachers[-1])
        for c in (*stage1_teachers[:-1], *stage2_mopd, *stage3_oapl):
            if c.get("run_name"):
                stage_rows.append(c)

        rolls = dict(rollouts_by_base.get(base) or {})
        max_mt = max((float(x[2].get("mtime") or 0.0) for x in items), default=0.0)
        pipelines[base] = {
            "pipeline_run": base,
            "status": pipe_status,
            "stages_done": stages_done,
            "stages_total": 3,
            "runs_done": n_done,
            "runs_total": len(all_real),
            "stage1_teachers": stage1_teachers,
            "stage2_mopd": stage2_mopd,
            "stage3_oapl": stage3_oapl,
            "stage_rows": stage_rows,
            "rollouts": {
                "prompts_mopd": int(rolls.get("prompts_mopd", 0)),
                "rollouts_mopd_r1": int(rolls.get("rollouts_mopd_r1", 0)),
                "rollouts_mopd_r2": int(rolls.get("rollouts_mopd_r2", 0)),
                "prompts_oapl": int(rolls.get("prompts_oapl", 0)),
                "rollouts_oapl": int(rolls.get("rollouts_oapl", 0)),
                "oapl_contrast": int(rolls.get("oapl_contrast", 0)),
            },
            "t1_done": t1_done,
            "t2_done": t2_done,
            "mopd_r1_done": m_done_cnt >= 1,
            "mopd_r2_done": m_done_cnt >= 2,
            "oapl_done": oapl_done,
        }
        base_order.append((max_mt, base))

    available_pipelines = [b for _, b in sorted(base_order, reverse=True)]
    sel_pipe = ""
    for cand_run in (selected_run, live_run):
        b = _base_pipeline_run_name(cand_run)
        if b and b in pipelines:
            sel_pipe = b
            break
    if not sel_pipe and available_pipelines:
        sel_pipe = available_pipelines[0]

    return {
        "selected_pipeline": sel_pipe,
        "available_pipelines": available_pipelines,
        "pipelines": pipelines,
    }


def fetch_train_metrics_series(
    cfg: MultiNodeTopologyConfig,
    tels: list[NodeTelemetry],
    *,
    limit: int = 160,
    timeout_s: float = 8.0,
    run_override: str | None = None,
) -> dict[str, Any]:
    """Fetch full step-by-step training metrics (`loss`, `ban`, `words`, `kl`, `tok_per_s`, `lr`, eval/diag).

    When `run_override` is provided, reads that specific historical or live round without overwriting
    the live fallback cache. Never blanks out charts after training ends or on transient SSH timeouts.
    """
    if run_override:
        # Check if `run_override` is actively running on a live node first; else read local archive or SSH training peer!
        live_match = next(
            (t for t in tels if t.online and t.active_train_run == run_override and t.active_train_state == "running"),
            None,
        )
        if live_match is None:
            raw_lines, eval_text = _read_local_train_run(run_override, limit)
            pts = parse_train_series_lines(raw_lines)
            node_id = "archive"
            rdir = resolve_path(f"runs/train/{run_override}")
            st = "completed" if (rdir / "final" / "adapter_model.safetensors").is_file() else "paused"
            if not pts:
                # A run trained on a remote SSH node (e.g. Spark) keeps `log.jsonl` there until `sync-results`.
                remote_run = _fetch_remote_train_run(cfg, run_override, limit, timeout_s)
                if remote_run is not None:
                    r_node_id, r_state, r_lines, r_eval = remote_run
                    r_pts = parse_train_series_lines(r_lines)
                    if r_pts:
                        pts = r_pts
                        eval_text = r_eval or eval_text
                        node_id = r_node_id
                        st = r_state
            ev = _parse_eval_diag_text(eval_text) if eval_text.strip() else {"vals": {}, "diag": {}}
            return {"run_name": run_override, "node_id": node_id, "state": st, "points": pts, "eval": ev}
        picked_tel: NodeTelemetry | None = live_match
    else:
        # Prefer a running non-scratch train run, else paused/completed non-scratch train run
        picked_tel = None
        for want_state in ("running", "paused", "completed"):
            for t in tels:
                if (
                    t.online
                    and t.active_train_run
                    and not t.active_train_run.startswith("_")
                    and t.active_train_state == want_state
                ):
                    picked_tel = t
                    break
            if picked_tel is not None:
                break

    if picked_tel is None or not picked_tel.active_train_run:
        # Keep the latest completed/paused run visible even after 6h+ (never vanish after training ends)
        latest = _latest_local_train_run()
        if latest is not None:
            rname, rst = latest
            raw_lines, eval_text = _read_local_train_run(rname, limit)
            pts = parse_train_series_lines(raw_lines)
            ev = _parse_eval_diag_text(eval_text) if eval_text.strip() else {"vals": {}, "diag": {}}
            if pts:
                res = {"run_name": rname, "node_id": "local", "state": rst, "points": pts, "eval": ev}
                _LAST_GOOD_TRAIN_METRICS.clear()
                _LAST_GOOD_TRAIN_METRICS.update(res)
                return res
        # No live training anywhere: the newest run may have trained on the peer node (its log lives there).
        remote_latest = _latest_remote_train_run(cfg, limit, timeout_s)
        if remote_latest is not None:
            rname, node_id, rst, raw_lines, eval_text = remote_latest
            pts = parse_train_series_lines(raw_lines)
            if pts:
                ev = _parse_eval_diag_text(eval_text) if eval_text.strip() else {"vals": {}, "diag": {}}
                res = {"run_name": rname, "node_id": node_id, "state": rst, "points": pts, "eval": ev}
                _LAST_GOOD_TRAIN_METRICS.clear()
                _LAST_GOOD_TRAIN_METRICS.update(res)
                return res
        if _LAST_GOOD_TRAIN_METRICS.get("points"):
            return dict(_LAST_GOOD_TRAIN_METRICS)
        return {"run_name": "", "node_id": "", "state": "idle", "points": [], "eval": {"vals": {}, "diag": {}}}

    run_name = picked_tel.active_train_run
    node = next((n for n in cfg.nodes if n.id == picked_tel.node_id), None)
    raw_lines = []
    eval_text = ""

    # Fast local shortcut when run is already completed and synced locally (avoids SSH timeouts under heavy eval load)
    if picked_tel.active_train_state == "completed":
        raw_lines, eval_text = _read_local_train_run(run_name, limit)

    if not raw_lines and node is not None:
        mode, detail, _ = resolve_node_transport(node)
        if mode == "local":
            raw_lines, eval_text = _read_local_train_run(run_name, limit)
        elif mode == "ssh" and detail:
            workdir = node.remote_workdir or "."
            rdir = f"runs/train/{run_name}"
            remote = (
                f"cd {workdir} 2>/dev/null && "
                f'if [ -f "{rdir}/log.jsonl" ]; then tail -n {int(limit)} "{rdir}/log.jsonl"; fi; '
                f'echo "___EVAL_DIAG___"; '
                f'if [ -f "{rdir}/eval-diag.log" ]; then tail -n 120 "{rdir}/eval-diag.log"; '
                f'elif [ -f "{rdir}/train.log" ]; then tail -n 80 "{rdir}/train.log"; fi'
            )
            try:
                out = run_capture(
                    [
                        resolve_ssh_bin(),
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        f"ConnectTimeout={int(max(2, timeout_s - 1))}",
                        detail,
                        remote,
                    ],
                    timeout_s=timeout_s + 2.0,
                    text=True,
                    check=True,
                ).stdout
                if "___EVAL_DIAG___" in out:
                    log_part, eval_text = out.split("___EVAL_DIAG___", 1)
                    raw_lines = log_part.splitlines()
                else:
                    raw_lines = out.splitlines()
            except Exception:
                raw_lines = []
            # If SSH timed out or returned empty, fall back to locally synced copy
            if not raw_lines:
                raw_lines, eval_text = _read_local_train_run(run_name, limit)

    pts = parse_train_series_lines(raw_lines)
    ev = _parse_eval_diag_text(eval_text) if eval_text.strip() else {"vals": {}, "diag": {}}
    if pts:
        res = {
            "run_name": run_name,
            "node_id": picked_tel.node_id,
            "state": picked_tel.active_train_state,
            "points": pts,
            "eval": ev,
        }
        _LAST_GOOD_TRAIN_METRICS.clear()
        _LAST_GOOD_TRAIN_METRICS.update(res)
        return res
    if _LAST_GOOD_TRAIN_METRICS.get("run_name") == run_name and _LAST_GOOD_TRAIN_METRICS.get("points"):
        cached = dict(_LAST_GOOD_TRAIN_METRICS)
        cached["state"] = picked_tel.active_train_state
        return cached
    return {
        "run_name": run_name,
        "node_id": picked_tel.node_id,
        "state": picked_tel.active_train_state,
        "points": [],
        "eval": ev,
    }


_TOPO_NAME_CACHE: dict[str, tuple[Path, float, MultiNodeTopologyConfig]] = {}


def _resolve_topology_for_state(
    cfg: MultiNodeTopologyConfig,
    state: Any,
) -> MultiNodeTopologyConfig:
    """Resolve the matching topology config when viewing a run created by a different topology."""
    from refinedml.scheduler import load_multi_topology

    want = str(getattr(state, "topology_name", "") or "").strip()
    if not want or want == cfg.topology.name:
        return cfg
    cached = _TOPO_NAME_CACHE.get(want)
    if cached is not None:
        cpath, cmtime, ccfg = cached
        if cpath.is_file() and cpath.stat().st_mtime == cmtime:
            return ccfg
    cfg_dir = REPO_ROOT / "configs"
    if cfg_dir.is_dir():
        for p in sorted(cfg_dir.glob("topology-*.toml")):
            try:
                cand = load_multi_topology(p)
                mt = p.stat().st_mtime
                _TOPO_NAME_CACHE[cand.topology.name] = (p, mt, cand)
                if cand.topology.name == want:
                    return cand
            except Exception:
                continue
    return cfg


def collect_dashboard_snapshot(
    cfg: MultiNodeTopologyConfig,
    *,
    meter: EnergyMeter,
    run_name: str | None = None,
    record_energy: bool = True,
    session_start_ts: float | None = None,
    kwh_rate: float = 0.0,
    currency: str = "KRW",
) -> dict[str, Any]:
    """Collect live hardware telemetry, cumulative energy, placement audit, schedule state, and history."""
    from refinedml.scheduler import _load_history_medians, audit_placement, compute_schedule

    tels = probe_all_nodes(cfg, timeout_s=5.0)
    peer = load_fresh_peer_state(max_age_s=180.0)
    if peer.get("telemetries"):
        peer_by_id = {str(pt.get("node_id")): pt for pt in peer["telemetries"] if pt.get("online")}
        merged_tels: list[NodeTelemetry] = []
        for t in tels:
            if not t.online and t.node_id in peer_by_id:
                try:
                    merged_tels.append(NodeTelemetry.model_validate(peer_by_id[t.node_id]))
                    continue
                except Exception:
                    pass
            merged_tels.append(t)
        tels = merged_tels

    live_run_name = (
        next(
            (
                t.active_train_run
                for t in tels
                if t.online and t.active_train_run and not t.active_train_run.startswith("_") and t.active_train_state == "running"
            ),
            "",
        )
        or next(
            (t.active_train_run for t in tels if t.online and t.active_train_run and not t.active_train_run.startswith("_")),
            "",
        )
        or str(peer.get("run_name") or "")
    )
    catalog, rollouts_by_base = collect_train_catalog(cfg, tels)
    available_runs = list_available_runs(tels, catalog=catalog)
    requested_run = (run_name or "").strip()
    if requested_run.lower() in ("", "auto", "live"):
        requested_run = ""
    viewing_history = bool(requested_run and requested_run != live_run_name)

    state, has_saved = _load_active_schedule_state(cfg, requested_run or None)
    active_run_label = requested_run or live_run_name or (state.run_name if state else "")
    # The eval tag comes from the loaded schedule state when there is one: the live training label may already
    # have moved on (r2d trains while the newest saved state is still the r2c round's).
    eval_tag_active = (state.tag if state else "") or (eval_tag_for_run(active_run_label) if active_run_label else "")
    local_eval_prog = detect_eval_progress(active_run_label, eval_tag_active or None) if active_run_label else {}
    peer_eval_prog: dict[str, dict[str, Any]] = {} if viewing_history else (peer.get("eval_progress") or {})
    eval_prog: dict[str, dict[str, Any]] = dict(local_eval_prog)
    for tid, pev in peer_eval_prog.items():
        lev = eval_prog.get(tid)
        if lev is None or float(pev.get("progress_pct", 0.0)) > float(lev.get("progress_pct", 0.0)):
            eval_prog[tid] = pev
    if not viewing_history and active_run_label:
        # a step running on the peer node has no local artifacts until sync-results: count its rows there
        try:
            remote_eval_prog = detect_remote_eval_progress(cfg, eval_tag_active, timeout_s=3.0)
        except Exception:
            remote_eval_prog = {}
        for tid, pev in remote_eval_prog.items():
            lev = eval_prog.get(tid)
            if lev is None or float(pev.get("progress_pct", 0.0)) > float(lev.get("progress_pct", 0.0)):
                eval_prog[tid] = pev

    active_task_label = ""
    if state:
        running_slots = [s.task_id for s in state.slots if s.status == "running"]
        active_task_label = running_slots[0] if running_slots else ""
    if record_energy and meter_status() is None:
        meter.record(tels, run_name=live_run_name or active_run_label or "", task_id=active_task_label)

    energy = meter.summarize(tels, session_start_ts=session_start_ts, kwh_rate=kwh_rate, currency=currency)
    series = meter.recent_power_series(limit=40)

    history = [r.model_dump() for r in _load_recent_history(limit=8)]
    train_metrics = fetch_train_metrics_series(cfg, tels, limit=160, run_override=requested_run or None)
    multi_teacher = build_multi_teacher_pipelines(
        catalog,
        rollouts_by_base,
        selected_run=requested_run or train_metrics.get("run_name") or active_run_label,
        live_run=live_run_name,
    )
    mopd_pipe = detect_mopd_pipeline(active_run_label)
    if not mopd_pipe and multi_teacher.get("selected_pipeline"):
        sp_obj = (multi_teacher.get("pipelines") or {}).get(multi_teacher["selected_pipeline"]) or {}
        sp_rolls = sp_obj.get("rollouts") or {}
        mopd_pipe = {
            "pipeline_run": sp_obj.get("pipeline_run", ""),
            "t1_done": bool(sp_obj.get("t1_done")),
            "t2_done": bool(sp_obj.get("t2_done")),
            "mopd_r1_done": bool(sp_obj.get("mopd_r1_done")),
            "mopd_r2_done": bool(sp_obj.get("mopd_r2_done")),
            "oapl_done": bool(sp_obj.get("oapl_done")),
            **sp_rolls,
        }

    live_nodes = {} if viewing_history else detect_live_eval_nodes(cfg)
    sched_tels = _historical_train_telemetry(cfg, active_run_label) if viewing_history else tels
    eff_run_key = active_run_label or (state.run_name if state else "planned")
    eff_cfg = cfg if state is None else _resolve_topology_for_state(cfg, state)
    from refinedml.scheduler import apply_topology_overrides as _apply_topo_overrides

    if state is None:
        eff_cfg, _ = _apply_topo_overrides(eff_cfg)
    else:
        opt_ids = {t.id for t in eff_cfg.tasks if t.optional}
        eff_cfg, _ = _apply_topo_overrides(
            eff_cfg, enable_tasks=[s.task_id for s in state.slots if s.task_id in opt_ids]
        )
    saved_migs = load_task_migrations(eff_run_key)
    if state is None:
        base_slots, base_ms = compute_schedule(eff_cfg, optimize=True)
        over_slots, plan_ms, live_ms, live_now, eff_status = overlay_live_telemetry_on_schedule(
            eff_cfg,
            base_slots,
            base_ms,
            sched_tels,
            eval_progress=eval_prog,
            live_eval_nodes=live_nodes,
            migrations=saved_migs,
            run_name=eff_run_key,
        )
        schedule_view: dict[str, Any] = {
            "saved": False,
            "run_name": eff_run_key,
            "status": eff_status,
            "makespan_min": live_ms,
            "plan_makespan_min": plan_ms,
            "drift_min": round(live_ms - plan_ms, 1),
            "live_now_min": live_now,
            "node_speed_scale": {n.id: 1.0 for n in eff_cfg.nodes if n.enabled},
            "slots": over_slots,
            "rebalance_events": [],
        }
    else:
        initial_plan_ms = (
            state.initial_makespan_min
            if state.initial_makespan_min is not None
            else (state.rebalance_events[0].old_makespan_min if state.rebalance_events else None)
        )
        over_slots, plan_ms, live_ms, live_now, eff_status = overlay_live_telemetry_on_schedule(
            eff_cfg,
            state.slots,
            state.makespan_min,
            sched_tels,
            eval_progress=eval_prog,
            live_eval_nodes=live_nodes,
            migrations=saved_migs,
            run_name=eff_run_key,
            run_started_utc=state.created_utc,
            speed_scale={**state.node_speed_scale, **state.node_workload_scale},
            history_medians=_load_history_medians(topology_name=eff_cfg.topology.name),
            initial_makespan_min=initial_plan_ms,
        )
        schedule_view = {
            "saved": has_saved,
            "run_name": state.run_name,
            "status": eff_status if state.status in ("planned", "running") else state.status,
            "makespan_min": live_ms,
            "plan_makespan_min": plan_ms,
            "drift_min": round(live_ms - plan_ms, 1),
            "live_now_min": live_now,
            "node_speed_scale": state.node_speed_scale,
            "slots": over_slots,
            "rebalance_events": [e.model_dump() for e in state.rebalance_events],
        }

    # Placement optimization summary (graceful if no nodes enabled)
    try:
        aud = audit_placement(eff_cfg)
        audit_summary: dict[str, Any] = {
            "current_makespan_min": aud["current_makespan_min"],
            "optimal_makespan_min": aud["optimal_makespan_min"],
            "saved_min": aud["saved_min"],
            "current_skew_min": aud["current_skew_min"],
            "optimal_skew_min": aud["optimal_skew_min"],
            "suboptimal": [f.model_dump() for f in aud["findings"] if f.verdict == "SUBOPTIMAL"],
            "findings": [f.model_dump() for f in aud["findings"]],
        }
    except Exception as exc:
        audit_summary = {"error": str(exc), "findings": [], "suboptimal": [], "saved_min": 0.0}

    return {
        "at_utc": _utc_now(),
        "local_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "selected_run": requested_run or "auto",
        "live_run": live_run_name,
        "viewing_history": viewing_history,
        "available_runs": available_runs,
        "mopd_pipeline": mopd_pipe,
        "multi_teacher": multi_teacher,
        "topology": cfg.topology.model_dump(),
        "nodes_cfg": [n.model_dump() for n in cfg.nodes],
        "telemetries": [t.model_dump() for t in tels],
        "energy": energy.model_dump(),
        "power_series": series,
        "train_metrics": train_metrics,
        "eval_progress": eval_prog,
        "schedule": schedule_view,
        "audit": audit_summary,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Terminal Live Dashboard Renderer (Windows cp949 + Linux UTF-8 safe ASCII)
# ---------------------------------------------------------------------------


def _bar(pct: float, width: int = 18) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = round((clamped / 100.0) * width)
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _sparkline(values: list[float], width: int = 34) -> str:
    if not values:
        return "(no samples yet)"
    chars = "._-:=+*#%@"
    tail = values[-width:]
    lo = min(tail)
    hi = max(tail)
    span = max(1e-6, hi - lo)
    out = []
    for v in tail:
        idx = round(((v - lo) / span) * (len(chars) - 1))
        out.append(chars[max(0, min(len(chars) - 1, idx))])
    return f"{''.join(out)}  (min {lo:.0f}W / max {hi:.0f}W)"


def render_tui_snapshot(
    snap: dict[str, Any],
    *,
    interval_s: float = 5.0,
    view: str = "overview",
    paused: bool = False,
    notice: str = "",
    term_cols: int = 92,
) -> str:
    """Render an interactive terminal dashboard view (`overview` | `audit` | `energy` | `history` | `train`)."""
    lines: list[str] = []
    e = snap["energy"]
    topo = snap["topology"]
    sched = snap["schedule"]
    meter_badge = f"METER:ON(pid={e['meter_pid']})" if e["meter_active"] else "METER:ATTACHED"
    pause_badge = " [PAUSED]" if paused else ""
    rule_w = max(72, min(140, term_cols - 1))
    gantt_w = max(28, min(96, rule_w - 36))
    spark_w = max(24, min(72, rule_w - 40))

    lines.append("=" * rule_w)
    lines.append(f" Qwen4-RefinedML Live TUI | {topo['name']} | {snap['local_time']} | {meter_badge}{pause_badge}")
    tabs = "  ".join(
        f"[{k.upper()}]" if k == view else f" {k} " for k in ("overview", "audit", "energy", "history", "train")
    )
    lines.append(f" View: {tabs}   | Refresh: {interval_s:.0f}s")
    lines.append(
        " Keys: [1/o]Overview [2/a]Audit [3/e]Energy [4/h]History [5/t]Train | [r]Ref [m]Meter [b]Rebal [p]Pause [q]Quit"
    )
    if notice:
        lines.append(f" >> {notice}")
    lines.append("=" * rule_w)

    # Compact cluster power banner (always visible)
    cost_str = f" | ~{e['total_kwh'] * e['kwh_rate']:,.0f} {e['currency']}" if e["kwh_rate"] > 0 else ""
    lines.append(
        f" POWER: {e['live_cluster_w']:6.1f}W live (avg {e['avg_power_w']:5.1f}W, peak {e['peak_power_w']:5.1f}W) | "
        f"CUMULATIVE: {e['total_kwh']:7.4f} kWh ({e['total_wh']:6.1f} Wh) | Today {e['today_wh']:5.1f} Wh{cost_str}"
    )
    if e["inferred_active_wh"] >= 1.0:
        inferred_tot = e["total_wh"] + e["inferred_active_wh"]
        lines.append(
            f"        (+{e['inferred_active_wh']:.1f} Wh pre-attach active run -> est total ~ {inferred_tot / 1000.0:.4f} kWh)"
        )
    lines.append("-" * rule_w)

    if view == "energy":
        lines.append(" [CUMULATIVE ENERGY & POWER BREAKDOWN]")
        lines.append(
            f"  Metered time : {e['metered_hours']:.3f} h ({e['sample_count']} samples) | "
            f"Session: {e['session_wh']:.2f} Wh | Ledger: {energy_log_path()}"
        )
        lines.append(
            "  By Node      : " + ("  ".join(f"{k}={v:.2f}Wh" for k, v in e["by_node_wh"].items()) or "(none)")
        )
        lines.append("  By Run       : " + ("  ".join(f"{k}={v:.2f}Wh" for k, v in e["by_run_wh"].items()) or "(none)"))
        series_vals = [float(p["total_w"]) for p in snap["power_series"]]
        lines.append(f"  Power Trend  : {_sparkline(series_vals, width=spark_w)}")
        lines.append("-" * rule_w)
        lines.append("  Recent Samples (UTC | cluster W | per-node W):")
        for pt in snap["power_series"][-10:]:
            n_str = "  ".join(f"{k}={v:.1f}W" for k, v in sorted(pt["nodes"].items()))
            lines.append(f"   {pt['at_utc']} | {pt['total_w']:6.1f}W | {n_str}")
        lines.append("=" * rule_w)
        return "\n".join(lines)

    if view == "audit":
        aud = snap.get("audit", {})
        lines.append(" [PLACEMENT OPTIMIZATION AUDIT (CURRENT TOPOLOGY)]")
        if aud.get("error"):
            lines.append(f"  Error: {aud['error']}")
        else:
            saved = float(aud.get("saved_min", 0.0))
            verdict = f"SAVES {saved:.1f} min" if saved > 0.1 else "ALREADY OPTIMAL"
            lines.append(
                f"  Configured: {aud['current_makespan_min']:.1f}m (skew {aud['current_skew_min']:.1f}m) -> "
                f"HEFT Optimal: {aud['optimal_makespan_min']:.1f}m (skew {aud['optimal_skew_min']:.1f}m) | {verdict}"
            )
            lines.append(f"  {'task_id':18s} | {'verdict':10s} | {'cur -> opt':23s} | detail")
            lines.append("  " + "-" * (rule_w - 4))
            for f in aud.get("findings", []):
                arr = (
                    f"{f['current_node']} -> {f['optimal_node']}"
                    if f["current_node"] != f["optimal_node"]
                    else f["current_node"]
                )
                lines.append(f"  {f['task_id']:18s} | {f['verdict']:10s} | {arr:23s} | {f['reason']}")
        lines.append("=" * rule_w)
        return "\n".join(lines)

    if view == "history":
        lines.append(" [RECENT EXECUTION HISTORY & REBALANCE LOG]")
        if snap["history"]:
            lines.append(
                f"  {'UTC':20s} | {'task_id':18s} | {'node':10s} | {'est':6s} | {'act':6s} | {'drift':7s} | rc"
            )
            lines.append("  " + "-" * (rule_w - 4))
            for h in snap["history"]:
                lines.append(
                    f"  {h['at_utc']:20s} | {h['task_id']:18s} | {h['node_id']:10s} | "
                    f"{h['est_min']:5.1f}m | {h['actual_min']:5.1f}m | {h['drift_pct']:+6.1f}% | {h['exit_code']}"
                )
        else:
            lines.append("  No completed task history yet.")
        lines.append("-" * rule_w)
        lines.append(f" [REBALANCE EVENTS ({len(sched['rebalance_events'])})]")
        for ev in sched["rebalance_events"][-8:]:
            lines.append(
                f"  - {ev['at_utc']} [{ev.get('reason', 'drift')}] `{ev['trigger_task']}`: "
                f"makespan {ev['old_makespan_min']:.1f}m -> {ev['new_makespan_min']:.1f}m | moved={len(ev['migrations'])}"
            )
            for m in ev["migrations"]:
                lines.append(f"      MOVED: {m}")
        if not sched["rebalance_events"]:
            lines.append("  No rebalance events recorded yet (press [b] to probe live nodes & rebalance).")
        lines.append("=" * rule_w)
        return "\n".join(lines)

    if view == "train":
        mt = snap.get("multi_teacher") or {}
        sel_pipe = mt.get("selected_pipeline") or ""
        pipe_obj = (mt.get("pipelines") or {}).get(sel_pipe) if sel_pipe else None
        if pipe_obj and pipe_obj.get("stage_rows"):
            lines.append(
                f" [MULTI-TEACHER 3-STAGE PIPELINE: {sel_pipe} ({pipe_obj.get('status')}) | "
                f"stages {pipe_obj.get('stages_done')}/{pipe_obj.get('stages_total')}]"
            )
            lines.append(
                f"  {'Stage':10s} | {'Run':14s} | {'Step':8s} | {'Loss':7s} | {'T1/T2/T3 FKL':17s} | {'core(ans)':12s} | {'ldoc':6s} | {'presKL':6s} | Status"
            )
            lines.append("  " + "-" * (rule_w - 4))
            for sr in pipe_obj["stage_rows"]:
                m = sr.get("metrics") or {}
                st_s = f"{sr.get('step', 0)}/{sr.get('of', 0)}" if sr.get("of") else "-"
                ls = f"{m['loss']:.4f}" if m.get("loss") is not None else "-"
                if any(m.get(k) is not None for k in ("dom_t1", "dom_t2", "dom_t3")):
                    f1 = f"{m['dom_t1']:.3f}" if m.get("dom_t1") is not None else "-"
                    f2 = f"{m['dom_t2']:.3f}" if m.get("dom_t2") is not None else "-"
                    f3 = f"{m['dom_t3']:.3f}" if m.get("dom_t3") is not None else "-"
                    fkl_s = f"{f1}/{f2}/{f3}"
                else:
                    fkl_s = "-"
                vc = f"{m['val_core']:.3f}" if m.get("val_core") is not None else "-"
                if m.get("val_core_ans") is not None:
                    vc += f"({m['val_core_ans']:.3f})"
                vl = f"{m['val_ldoc']:.4f}" if m.get("val_ldoc") is not None else "-"
                pk = f"{m['pres_kl']:.4f}" if m.get("pres_kl") is not None else "-"
                lines.append(
                    f"  {str(sr.get('badge') or '')[:10]:10s} | {str(sr.get('run_name') or 'stock')[:14]:14s} | "
                    f"{st_s:8s} | {ls:>7s} | {fkl_s:>17s} | {vc:>12s} | {vl:>6s} | {pk:>6s} | {str(sr.get('state') or '').upper()}"
                )
            lines.append("-" * rule_w)
        tm = snap.get("train_metrics") or {}
        pts = tm.get("points") or []
        lines.append(
            f" [TRAINING METRICS TREND: {tm.get('run_name') or '(none)'} | node={tm.get('node_id') or '-'} | "
            f"state={tm.get('state') or 'idle'} | {len(pts)} pts]"
        )
        if pts:

            def _metric_spark(key: str, label: str, fmt: str = ".3f") -> str:
                vals = [float(p[key]) for p in pts if p.get(key) is not None]
                if not vals:
                    return f"  {label:8s}: (n/a)"
                chars = "._-:=+*#%@"
                tail = vals[-spark_w:]
                lo, hi = min(tail), max(tail)
                sp = max(1e-9, hi - lo)
                bar = "".join(
                    chars[max(0, min(len(chars) - 1, round(((v - lo) / sp) * (len(chars) - 1))))] for v in tail
                )
                return f"  {label:8s}: {bar}  {vals[0]:{fmt}} -> {vals[-1]:{fmt}} (min {lo:{fmt}} / max {hi:{fmt}})"

            algo = str(pts[-1].get("algo") or "sft").lower()
            if algo == "mopd":
                lines.append(_metric_spark("loss", "MOPD los", ".4f"))
                lines.append(_metric_spark("dom_t1", "T1 FKL", ".4f"))
                lines.append(_metric_spark("dom_t2", "T2 FKL", ".4f"))
                lines.append(_metric_spark("dom_t3", "T3 FKL", ".4f"))
                lines.append(_metric_spark("rev_kl", "Dist JSD", ".4f"))
                lines.append(_metric_spark("tok_per_s", "tok/s", ".0f"))
            elif algo == "oapl":
                lines.append(_metric_spark("loss", "OAPL los", ".4f"))
                lines.append(_metric_spark("delta_abs", "|d logp|", ".5f"))
                lines.append(_metric_spark("kl", "KL (k3)", ".5f"))
                lines.append(_metric_spark("ent", "Entropy", ".4f"))
                lines.append(_metric_spark("tok_per_s", "tok/s", ".0f"))
            else:
                lines.append(_metric_spark("loss", "SFT loss", ".4f"))
                if any(p.get("ban") is not None for p in pts):
                    lines.append(_metric_spark("ban", "Scr ban", ".4f"))
                    lines.append(_metric_spark("words", "EN words", ".4f"))
                elif any(p.get("kl_only") is not None for p in pts):
                    lines.append(_metric_spark("kl_only", "KL-only", ".4f"))
                lines.append(_metric_spark("kl", "Fwd KL", ".4f"))
                lines.append(_metric_spark("tok_per_s", "tok/s", ".0f"))
            ev = tm.get("eval") or {}
            if ev.get("vals") or ev.get("diag"):
                lines.append("-" * rule_w)
                if ev.get("vals"):
                    v_str = "  ".join(f"{k}={v:.4f}" for k, v in ev["vals"].items())
                    lines.append(f"  Eval Val : {v_str}")
                if ev.get("diag"):
                    dg = ev["diag"]
                    lines.append(
                        f"  Diag 0.7 : own_oth={dg.get('own_oth')}  own_en={dg.get('own_en')}  "
                        f"CE={dg.get('ce')}  H={dg.get('h')}"
                    )
            lines.append("-" * rule_w)
            if algo == "mopd":
                lines.append(
                    f"  {'step':9s} | {'loss':7s} | {'t1_fkl':6s} | {'t2_fkl':6s} | {'t3_fkl':6s} | {'jsd':6s} | {'tok/s':5s} | {'lr':8s} | {'peak':5s}"
                )
                lines.append("  " + "-" * (rule_w - 4))
                for p in pts[-12:]:
                    st_s = f"{p['step']}/{p['of']}" if p.get("of") else str(p["step"])
                    l_s = f"{p['loss']:.4f}" if p.get("loss") is not None else "-"
                    t1_s = f"{p['dom_t1']:.4f}" if p.get("dom_t1") is not None else "-"
                    t2_s = f"{p['dom_t2']:.4f}" if p.get("dom_t2") is not None else "-"
                    t3_s = f"{p['dom_t3']:.4f}" if p.get("dom_t3") is not None else "-"
                    j_s = f"{p['rev_kl']:.4f}" if p.get("rev_kl") is not None else "-"
                    t_s = f"{p['tok_per_s']:.0f}" if p.get("tok_per_s") is not None else "-"
                    lr_s = f"{p['lr']:.2e}" if p.get("lr") is not None else "-"
                    pk_s = f"{p['peak_gib']:.1f}" if p.get("peak_gib") is not None else "-"
                    lines.append(
                        f"  {st_s:9s} | {l_s:>7s} | {t1_s:>6s} | {t2_s:>6s} | {t3_s:>6s} | {j_s:>6s} | {t_s:>5s} | {lr_s:>8s} | {pk_s:>5s}"
                    )
            elif algo == "oapl":
                lines.append(
                    f"  {'step':9s} | {'loss':7s} | {'d_logp':7s} | {'kl_k3':7s} | {'ent':6s} | {'gnorm':6s} | {'tok/s':5s} | {'lr':8s} | {'peak':5s}"
                )
                lines.append("  " + "-" * (rule_w - 4))
                for p in pts[-12:]:
                    st_s = f"{p['step']}/{p['of']}" if p.get("of") else str(p["step"])
                    l_s = f"{p['loss']:.4f}" if p.get("loss") is not None else "-"
                    d_s = f"{p['delta_abs']:.5f}" if p.get("delta_abs") is not None else "-"
                    k_s = f"{p['kl']:.5f}" if p.get("kl") is not None else "-"
                    e_s = f"{p['ent']:.4f}" if p.get("ent") is not None else "-"
                    g_s = f"{p['gnorm']:.3f}" if p.get("gnorm") is not None else "-"
                    t_s = f"{p['tok_per_s']:.0f}" if p.get("tok_per_s") is not None else "-"
                    lr_s = f"{p['lr']:.2e}" if p.get("lr") is not None else "-"
                    pk_s = f"{p['peak_gib']:.1f}" if p.get("peak_gib") is not None else "-"
                    lines.append(
                        f"  {st_s:9s} | {l_s:>7s} | {d_s:>7s} | {k_s:>7s} | {e_s:>6s} | {g_s:>6s} | {t_s:>5s} | {lr_s:>8s} | {pk_s:>5s}"
                    )
            else:
                lines.append(
                    f"  {'step':9s} | {'loss':7s} | {'ban':7s} | {'kl_only':7s} | {'kl':7s} | {'tok/s':5s} | {'lr':8s} | {'peak':5s} | oom"
                )
                lines.append("  " + "-" * (rule_w - 4))
                for p in pts[-12:]:
                    st_s = f"{p['step']}/{p['of']}" if p.get("of") else str(p["step"])
                    l_s = f"{p['loss']:.4f}" if p.get("loss") is not None else "-"
                    b_s = f"{p['ban']:.4f}" if p.get("ban") is not None else "-"
                    ko_s = f"{p['kl_only']:.4f}" if p.get("kl_only") is not None else "-"
                    k_s = f"{p['kl']:.4f}" if p.get("kl") is not None else "-"
                    t_s = f"{p['tok_per_s']:.0f}" if p.get("tok_per_s") is not None else "-"
                    lr_s = f"{p['lr']:.2e}" if p.get("lr") is not None else "-"
                    pk_s = f"{p['peak_gib']:.1f}" if p.get("peak_gib") is not None else "-"
                    lines.append(
                        f"  {st_s:9s} | {l_s:>7s} | {b_s:>7s} | {ko_s:>7s} | {k_s:>7s} | {t_s:>5s} | {lr_s:>8s} | {pk_s:>5s} | {p.get('oom', 0)}"
                    )
        else:
            lines.append("  No step metrics recorded yet.")
        lines.append("=" * rule_w)
        return "\n".join(lines)

    # Default view == "overview"
    series_vals = [float(p["total_w"]) for p in snap["power_series"]]
    lines.append(f" Power Trend : {_sparkline(series_vals, width=spark_w)}")
    lines.append("-" * rule_w)

    lines.append(" [LIVE COMPUTE NODES]")
    sched_slots = sched.get("slots") or []
    eval_prog_map = snap.get("eval_progress") or {}
    for t in snap["telemetries"]:
        if not t["online"]:
            lines.append(f"  {t['node_id']:10s} [OFFLINE] {t['label']} -- {t['error']}")
            continue
        util = t["gpu_util_pct"] if t["gpu_util_pct"] is not None else 0.0
        mem_u = (t["mem_used_mib"] or 0.0) / 1024.0
        mem_t = max(0.1, (t["mem_total_mib"] or 1.0) / 1024.0)
        mem_pct = 100.0 * mem_u / mem_t
        pwr = t["power_w"] if t["power_w"] is not None else 0.0
        plim = max(1.0, t["power_limit_w"] or 300.0)
        temp = f"{t['temp_c']:.0f}C" if t["temp_c"] is not None else "n/a"
        node_wh = e["by_node_wh"].get(t["node_id"], 0.0)
        lines.append(
            f"  {t['node_id']:10s} [ONLINE ] {t['gpu_name'] or t['label']} | {temp:>4s} | "
            f"{pwr:5.1f}/{plim:.0f}W | cum {node_wh:.1f}Wh"
        )
        lines.append(
            f"             GPU {_bar(util, 16)} {util:5.1f}%   MEM {_bar(mem_pct, 16)} {mem_u:5.1f}/{mem_t:5.1f} GiB"
        )
        if t.get("active_service"):
            lines.append(f"             SVC   [LIVE] {t['active_service']}")
        active_eval_slot = next(
            (
                s
                for s in sched_slots
                if s["node_id"] == t["node_id"] and s["status"] == "running" and s["role"] != "train"
            ),
            None,
        )
        if active_eval_slot is not None:
            ep_info = eval_prog_map.get(active_eval_slot["task_id"]) or {}
            ep_pct = float(active_eval_slot.get("progress_pct") or 0.0)
            ep_det = ep_info.get("detail") or f"{ep_pct:.1f}%"
            ep_pace = float(active_eval_slot.get("live_delta_min") or 0.0)
            pace_s = f" ({ep_pace:+.1f}m vs plan)" if abs(ep_pace) >= 0.5 else ""
            lines.append(
                f"             TASK  [RUN ] `{active_eval_slot['task_id']}` {_bar(ep_pct, 14)} {ep_pct:4.1f}% | {ep_det}{pace_s}"
            )
        if t["active_train_run"]:
            st = t["active_train_step"]
            tot = t["active_train_total"]
            tstate = t.get("active_train_state") or "running"
            if tstate == "completed":
                loss_s = f"loss={t['active_train_loss']:.4f}" if t["active_train_loss"] is not None else ""
                tps_s = f"{t['active_train_tok_s']:.0f} tok/s" if t["active_train_tok_s"] is not None else ""
                lines.append(
                    f"             Last train: `{t['active_train_run']}` DONE ({tot or st}/{tot or st}, {loss_s}, {tps_s})"
                )
            else:
                badge = {
                    "running": f"RUN pid={t['active_train_pid']}" if t.get("active_train_pid") else "RUNNING",
                    "paused": f"PAUSED {t['active_train_age_min']:.0f}m ago"
                    if t.get("active_train_age_min") is not None
                    else "PAUSED",
                }.get(tstate, tstate.upper())
                if st is not None and tot:
                    pct = 100.0 * st / max(1, tot)
                    loss_s = f"loss={t['active_train_loss']:.4f}" if t["active_train_loss"] is not None else ""
                    kl_s = f"kl={t['active_train_kl']:.4f}" if t["active_train_kl"] is not None else ""
                    tps_s = f"{t['active_train_tok_s']:.0f} tok/s" if t["active_train_tok_s"] is not None else ""
                    if tstate == "paused":
                        tail_s = f"{loss_s} {kl_s} (stopped -- no active trainer PID)".strip()
                    else:
                        eta_s = (
                            f"ETA {t['active_train_eta_min']:.0f}m ({t['active_train_eta_min'] / 60:.1f}h)"
                            if t["active_train_eta_min"] is not None
                            else ""
                        )
                        tail_s = f"{loss_s} {kl_s} {tps_s} {eta_s}".strip()
                    lines.append(
                        f"             TRAIN [{badge}] `{t['active_train_run']}` {_bar(pct, 14)} {st}/{tot} ({pct:4.1f}%) {tail_s}".rstrip()
                    )
                else:
                    state_msg = "loading model / preparing step 1..." if tstate == "running" else f"({badge})"
                    lines.append(f"             TRAIN [{badge}] `{t['active_train_run']}` {state_msg}")
    lines.append("-" * rule_w)

    slots = sched["slots"]
    makespan = float(sched["makespan_min"])
    plan_ms = float(sched.get("plan_makespan_min", makespan))
    drift_ms = round(makespan - plan_ms, 1)
    drift_hdr = f" | drift {drift_ms:+.1f}m vs plan {plan_ms:.0f}m" if abs(drift_ms) >= 0.5 else ""
    aud_saved = float(snap.get("audit", {}).get("saved_min", 0.0))
    opt_tag = f" | audit:SAVES {aud_saved:.0f}m" if aud_saved > 0.1 else " | audit:OPTIMAL"
    lines.append(
        f" [OVERLAP GANTT: {sched['run_name']} | {sched['status']} | "
        f"live {makespan:.1f}m ({makespan / 60:.2f}h){drift_hdr}{opt_tag}]"
    )
    span = max(1.0, makespan, plan_ms)
    width = gantt_w
    known_ids = [n["id"] for n in snap["nodes_cfg"] if n.get("enabled", True)]
    extra_ids = sorted({s["node_id"] for s in slots if s["node_id"] not in known_ids})
    has_live_overlay = any(
        s["status"] in ("done", "running", "paused")
        or abs(float(s.get("live_delta_min") or 0.0)) >= 0.5
        or (s.get("planned_node_id") and s["planned_node_id"] != s["node_id"])
        for s in slots
    )
    for nid in [*known_ids, *extra_ids]:
        tag = f"{nid}*" if nid in extra_ids else nid
        if has_live_overlay:
            p_ns = [s for s in slots if (s.get("planned_node_id") or s["node_id"]) == nid]
            p_bar = [" "] * width
            for s in p_ns:
                ps = float(s["planned_start_min"] if s.get("planned_start_min") is not None else s["start_min"])
                pe = float(s["planned_end_min"] if s.get("planned_end_min") is not None else s["end_min"])
                lo = min(width - 1, max(0, int((ps / span) * width)))
                hi = min(width, max(lo + 1, int((pe / span) * width)))
                for i in range(lo, hi):
                    p_bar[i] = "."
            p_busy = sum(
                float(s.get("planned_end_min") or s["end_min"]) - float(s.get("planned_start_min") or s["start_min"])
                for s in p_ns
            )
            lines.append(f"  {tag:9s} plan|{''.join(p_bar)}| {p_busy:5.0f}m")

        ns = sorted((s for s in slots if s["node_id"] == nid), key=lambda x: x["start_min"])
        bar = [" "] * width
        for s in ns:
            lo = min(width - 1, max(0, int((s["start_min"] / span) * width)))
            hi = min(width, max(lo + 1, int((s["end_min"] / span) * width)))
            p_start = float(s["planned_start_min"] if s.get("planned_start_min") is not None else s["start_min"])
            p_end = float(s["planned_end_min"] if s.get("planned_end_min") is not None else s["end_min"])
            own_plan_end = s["start_min"] + max(0.5, p_end - p_start)
            p_hi = min(width, max(lo + 1, int((own_plan_end / span) * width)))
            same_n = (s.get("planned_node_id") or s["node_id"]) == nid
            if s["status"] != "pending" and same_n and s["end_min"] + 0.5 < own_plan_end:
                for i in range(hi, p_hi):
                    if bar[i] == " ":
                        bar[i] = ":"
            if s["status"] == "done":
                for i in range(lo, hi):
                    bar[i] = "!" if (same_n and i >= p_hi and s["end_min"] > own_plan_end + 0.5) else "#"
            elif s["status"] in ("running", "paused"):
                pct = float(s.get("progress_pct") or 0.0)
                prog_end = s["start_min"] + (s["end_min"] - s["start_min"]) * (pct / 100.0)
                mid = min(hi, max(lo, int((prog_end / span) * width)))
                for i in range(lo, mid):
                    bar[i] = "#"
                if mid < hi:
                    bar[mid] = "|" if s["status"] == "paused" else ">"
                rem_ch = "~" if s["status"] == "paused" else "="
                for i in range(mid + 1, hi):
                    bar[i] = "!" if (same_n and i >= p_hi and s["end_min"] > own_plan_end + 0.5) else rem_ch
            elif s["status"] == "failed":
                for i in range(lo, hi):
                    bar[i] = "X"
            else:
                ch = "*" if s["on_critical_path"] else "="
                ms_hi = min(width, max(0, int((plan_ms / span) * width)))
                for i in range(lo, hi):
                    bar[i] = "!" if (i >= ms_hi and makespan > plan_ms + 0.5) else ch
        busy = sum(s["end_min"] - s["start_min"] for s in ns)
        row_lbl = f"{tag:9s} live" if has_live_overlay else f"{tag:14s}"
        lines.append(f"  {row_lbl}|{''.join(bar)}| {busy:5.0f}m ({100.0 * busy / span:3.0f}%)")
    lines.append("  Legend: [.]plan [#]done [>]run [|/~]paused [*=]rem [!]overrun [:]early (* detached)")
    lines.append("")
    lines.append(
        f"  {'task_id':17s} | {'node':8s} | {'status':7s} | {'prog':5s} | {'window (m)':14s} | {'drift':7s} | notes"
    )
    for s in sorted(slots, key=lambda x: (x["start_min"], x["task_id"])):
        pct = float(s.get("progress_pct") or (100.0 if s["status"] == "done" else 0.0))
        prog_s = f"{pct:4.0f}%" if pct >= 10 else f"{pct:4.1f}%"
        d_min = float(s.get("live_delta_min") or 0.0)
        drift_s = f"{d_min:+6.1f}m" if abs(d_min) >= 0.5 else "  on-tm"
        crit = "[CRIT]" if s["on_critical_path"] else "      "
        lines.append(
            f"  {s['task_id']:17s} | {s['node_id']:8s} | {s['status']:7s} | {prog_s:>5s} | "
            f"{s['start_min']:5.1f}->{s['end_min']:<6.1f} | {drift_s:>7s} | {crit} {s['workload']}"
        )
    lines.append("=" * rule_w)
    return "\n".join(lines)


class _AlternateScreen:
    """Enter VT100 alternate screen buffer with hidden cursor (`htop`/`btop` style) and restore on exit."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled and sys.stdout.isatty()

    def __enter__(self) -> _AlternateScreen:
        if not self._enabled:
            return self
        if os.name == "nt":
            with contextlib.suppress(Exception):
                import ctypes

                kernel32 = ctypes.windll.kernel32
                handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[H\x1b[2J")
        sys.stdout.flush()
        return self

    def __exit__(self, *args: object) -> None:
        if not self._enabled:
            return
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


def _format_viewport_frame(frame: str, *, cols: int, rows: int, scroll: int = 0) -> tuple[str, int]:
    """Fit `frame` strictly inside `(cols, rows)` so in-place redraw never wraps or scrolls the terminal."""
    max_w = max(20, cols - 1)
    max_h = max(6, rows)
    raw_lines = frame.splitlines()
    if len(raw_lines) <= max_h:
        clamped_scroll = 0
        visible = raw_lines
    else:
        max_scroll = max(0, len(raw_lines) - (max_h - 1))
        clamped_scroll = max(0, min(scroll, max_scroll))
        # Always keep the 5-line top banner pinned and scroll the body below it
        hdr_n = min(5, max_h - 2)
        body = raw_lines[hdr_n:]
        body_h = max(1, max_h - hdr_n - 1)
        max_scroll = max(0, len(body) - body_h)
        clamped_scroll = max(0, min(scroll, max_scroll))
        body_slice = body[clamped_scroll : clamped_scroll + body_h]
        hidden_below = max(0, len(body) - (clamped_scroll + body_h))
        footer = (
            f" -- scroll {clamped_scroll + 1}-{clamped_scroll + len(body_slice)}/{len(body)} "
            f"({hidden_below} below) | [j/k]scroll [1-5]tabs [q]quit --"
        )
        visible = [*raw_lines[:hdr_n], *body_slice, footer]
    clipped = [ln[:max_w] for ln in visible[:max_h]]
    # Home cursor, clear each line to EOL, no trailing newline on final row, then clear below
    rendered = "\x1b[H" + "\x1b[K\n".join(clipped) + "\x1b[K\x1b[J"
    return rendered, clamped_scroll


class _InteractiveKeyReader:
    """Cross-platform non-blocking single-key reader (Windows `msvcrt` + POSIX `termios`/`select`)."""

    def __init__(self) -> None:
        self._is_tty = sys.stdin.isatty()
        self._old_attrs: Any = None

    def __enter__(self) -> _InteractiveKeyReader:
        if self._is_tty and os.name != "nt":
            try:
                self._old_attrs = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except Exception:
                self._old_attrs = None
        return self

    def __exit__(self, *args: object) -> None:
        if self._old_attrs is not None and os.name != "nt":
            with contextlib.suppress(Exception):
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_attrs)

    def poll_key(self, timeout_s: float) -> str | None:
        if not self._is_tty:
            time.sleep(timeout_s)
            return None
        if os.name == "nt":
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0") and msvcrt.kbhit():
                        code = msvcrt.getwch()
                        if code == "H":
                            return "k"  # Up arrow
                        if code == "P":
                            return "j"  # Down arrow
                        continue
                    return ch
                time.sleep(0.05)
            return None
        rlist, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if rlist:
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                r2, _, _ = select.select([sys.stdin], [], [], 0.02)
                if r2 and sys.stdin.read(1) == "[":
                    r3, _, _ = select.select([sys.stdin], [], [], 0.02)
                    if r3:
                        code = sys.stdin.read(1)
                        if code == "A":
                            return "k"
                        if code == "B":
                            return "j"
                return None
            return ch
        return None


def _trigger_live_probe_rebalance(cfg: MultiNodeTopologyConfig, run_name: str | None) -> str:
    """Rebalance saved schedule (or create one) by auto-excluding currently offline nodes."""
    from refinedml.scheduler import apply_topology_overrides, compute_schedule, rebalance_schedule

    eff_cfg, notes = apply_topology_overrides(cfg, probe_live=True)
    state, _has_saved = _load_active_schedule_state(cfg, run_name)
    rname = state.run_name if state else (run_name or "live")
    if state is None:
        slots, ms = compute_schedule(cfg, optimize=True)
        state = ScheduleRunState(
            run_name=rname,
            topology_name=cfg.topology.name,
            tag=rname,
            created_utc=_utc_now(),
            updated_utc=_utc_now(),
            node_speed_scale={n.id: 1.0 for n in cfg.nodes if n.enabled},
            slots=slots,
            makespan_min=ms,
            status="running",
        )
    updated, ev = rebalance_schedule(eff_cfg, state, trigger_task=None, reason="node_offline" if notes else "manual")
    sp = schedule_dir() / f"{rname}.state.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    summary = (
        f"Rebalanced `{rname}` ({ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m, moved={len(ev.migrations)})"
    )
    if notes:
        summary += " | " + "; ".join(notes)
    return summary


def run_tui_dashboard(
    cfg: MultiNodeTopologyConfig,
    *,
    topology_path: Path | None = None,
    run_name: str | None = None,
    interval_s: float = 5.0,
    once: bool = False,
    record_energy: bool = True,
    kwh_rate: float = 0.0,
    currency: str = "KRW",
) -> None:
    """Run live interactive terminal dashboard (single-key views/actions; Ctrl+C or `q` detaches cleanly)."""
    from refinedml.scheduler import load_multi_topology

    meter = EnergyMeter()
    session_start = time.time()
    last_mtime = topology_path.stat().st_mtime if topology_path and topology_path.is_file() else 0.0
    cur_cfg = cfg
    cur_interval = max(1.0, interval_s)
    view = "overview"
    paused = False
    notice = ""
    scroll = 0
    snap: dict[str, Any] | None = None
    last_size = shutil.get_terminal_size((100, 36))
    resized_flag = [False]
    prev_winch: Any = None
    has_winch = hasattr(signal, "SIGWINCH")

    def _on_winch(_signum: int, _frame: Any) -> None:
        resized_flag[0] = True

    if has_winch and not once:
        with contextlib.suppress(Exception):
            prev_winch = signal.signal(signal.SIGWINCH, _on_winch)

    def _paint(cur_snap: dict[str, Any], *, full_clear: bool = False) -> None:
        nonlocal scroll, last_size
        sz = shutil.get_terminal_size((100, 36))
        last_size = sz
        frame_text = render_tui_snapshot(
            cur_snap,
            interval_s=cur_interval,
            view=view,
            paused=paused,
            notice=notice,
            term_cols=sz.columns,
        )
        if once or not sys.stdout.isatty():
            sys.stdout.write(frame_text + "\n")
            sys.stdout.flush()
            return
        rendered, scroll = _format_viewport_frame(frame_text, cols=sz.columns, rows=sz.lines, scroll=scroll)
        if full_clear:
            sys.stdout.write("\x1b[2J")
        sys.stdout.write(rendered)
        sys.stdout.flush()

    try:
        with _AlternateScreen(enabled=not once), _InteractiveKeyReader() as keys:
            try:
                while True:
                    if topology_path and topology_path.is_file():
                        try:
                            mt = topology_path.stat().st_mtime
                            if mt != last_mtime:
                                cur_cfg = load_multi_topology(topology_path)
                                last_mtime = mt
                                notice = f"Hot-reloaded topology `{topology_path.name}`"
                        except Exception as exc:
                            notice = f"Topology reload ignored: {exc}"

                    if not paused or snap is None:
                        snap = collect_dashboard_snapshot(
                            cur_cfg,
                            meter=meter,
                            run_name=run_name,
                            record_energy=record_energy,
                            session_start_ts=session_start,
                            kwh_rate=kwh_rate,
                            currency=currency,
                        )
                    _paint(snap)
                    if once:
                        break

                    deadline = time.time() + cur_interval
                    while True:
                        rem = deadline - time.time()
                        if rem <= 0:
                            break
                        ch = keys.poll_key(min(0.10, rem))
                        cur_size = shutil.get_terminal_size((100, 36))
                        if resized_flag[0] or cur_size != last_size:
                            resized_flag[0] = False
                            if snap is not None:
                                _paint(snap, full_clear=True)
                        if not ch:
                            continue
                        k = ch.lower()
                        if k in ("q", "\x03"):
                            raise KeyboardInterrupt
                        if k in ("1", "o"):
                            view, notice, scroll = "overview", "", 0
                        elif k in ("2", "a"):
                            view, notice, scroll = "audit", "", 0
                        elif k in ("3", "e"):
                            view, notice, scroll = "energy", "", 0
                        elif k in ("4", "h"):
                            view, notice, scroll = "history", "", 0
                        elif k in ("5", "t"):
                            view, notice, scroll = "train", "", 0
                        elif k == "j":
                            scroll += 2
                        elif k == "k":
                            scroll = max(0, scroll - 2)
                        elif k == "p":
                            paused = not paused
                            notice = "Auto-refresh paused" if paused else "Auto-refresh resumed"
                        elif k in ("+", "="):
                            cur_interval = max(1.0, cur_interval - 1.0)
                            notice = f"Refresh interval -> {cur_interval:.0f}s"
                        elif k == "-":
                            cur_interval = min(60.0, cur_interval + 1.0)
                            notice = f"Refresh interval -> {cur_interval:.0f}s"
                        elif k == "m":
                            if meter_status() is not None:
                                stop_meter_daemon()
                                notice = "Stopped background energy meter"
                            elif topology_path is not None:
                                pid = start_meter_daemon(topology_path, interval_s=10.0)
                                notice = f"Started background energy meter (PID {pid})"
                            snap = None
                            break
                        elif k == "b":
                            try:
                                notice = _trigger_live_probe_rebalance(cur_cfg, run_name)
                            except Exception as exc:
                                notice = f"Rebalance failed: {exc}"
                            snap = None
                            break
                        elif k == "r":
                            notice = "Refreshed now"
                            snap = None
                            break
                        else:
                            continue
                        # Immediate in-place re-render for view/scroll/pause/rate toggles
                        if snap is not None:
                            _paint(snap)
            except KeyboardInterrupt:
                pass
    finally:
        if has_winch and prev_winch is not None:
            with contextlib.suppress(Exception):
                signal.signal(signal.SIGWINCH, prev_winch)
    if not once:
        typer.echo("[dashboard] Detached cleanly. Running jobs and background meter continue unaffected.")


# ---------------------------------------------------------------------------
# Self-Contained Local Web Dashboard (`--web --port 8765`, zero external deps)
# ---------------------------------------------------------------------------

_WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Qwen4-RefinedML Live Cluster Dashboard</title>
<style>
  :root {
    --bg: #f8fafc; --surface: #ffffff; --border: #e2e8f0; --text: #0f172a;
    --muted: #64748b; --accent: #2563eb; --ok: #16a34a; --warn: #d97706;
    --bad: #dc2626; --bar-bg: #e2e8f0; --crit: #7c3aed;
  }
  [data-theme="dark"] {
    --bg: #0b1120; --surface: #111827; --border: #1f2937; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #60a5fa; --ok: #4ade80; --warn: #fbbf24;
    --bad: #f87171; --bar-bg: #1e293b; --crit: #a78bfa;
  }
  * { box-sizing: border-box; }
  html, body { max-width: 100%; overflow-x: hidden; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  .wrap { max-width: 1200px; margin: 0 auto; padding: 20px; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 12px;
           margin-bottom: 18px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 1.25rem; }
  .meta { font-size: 0.85rem; color: var(--muted); word-break: break-word; }
  button { background: var(--surface); color: var(--text); border: 1px solid var(--border);
           border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 0.85rem; }
  .grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
          margin-bottom: 16px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
          padding: 16px; min-width: 0; }
  .card h2 { margin: 0 0 10px; font-size: 0.9rem; text-transform: uppercase;
             letter-spacing: 0.04em; color: var(--muted); }
  .kpi { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em; }
  .sub { font-size: 0.82rem; color: var(--muted); margin-top: 4px; word-break: break-word; }
  .bar { height: 10px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; margin: 6px 0 10px; }
  .bar > span { display: block; height: 100%; background: var(--accent); transition: width 0.4s; }
  .bar.ok > span { background: var(--ok); }
  .bar.warn > span { background: var(--warn); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem;
          font-weight: 600; border: 1px solid var(--border); white-space: nowrap; }
  .pill.on { color: var(--ok); border-color: var(--ok); }
  .pill.off { color: var(--bad); border-color: var(--bad); }
  .pill.crit { color: var(--crit); border-color: var(--crit); }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; margin-top: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; min-width: 600px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; }
  .gantt-toolbar { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
  .gantt-zoom { display: inline-flex; gap: 6px; align-items: center; }
  .gantt-seg { display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; background: var(--surface); }
  .gantt-seg button { border: none; border-right: 1px solid var(--border); border-radius: 0; padding: 3px 9px; font-size: 0.76rem; }
  .gantt-seg button:last-child { border-right: none; }
  .gantt-seg button.active { background: var(--accent); color: #fff; }
  .gantt-now-btn { padding: 3px 10px; font-size: 0.76rem; border-radius: 7px; border: 1px solid var(--bad); color: var(--bad); font-weight: 600; margin-left: 6px; }
  .gantt-now-btn:hover { background: rgba(220,38,38,0.08); }
  .gantt-scroll { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; padding-bottom: 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); }
  .gantt-canvas { position: relative; min-width: 100%; }
  .gantt-axis-row { display: flex; align-items: stretch; border-bottom: 1px solid var(--border); background: var(--surface); }
  .gantt-axis-corner { width: 146px; flex: 0 0 146px; box-sizing: border-box; position: sticky; left: 0; z-index: 11; background: var(--surface); border-right: 1px solid var(--border);
                       box-shadow: 2px 0 6px rgba(15,23,42,0.06);
                       padding: 4px 10px; font-size: 0.72rem; color: var(--muted); display: flex; align-items: center; justify-content: space-between; overflow: hidden; }
  .gantt-axis { position: relative; flex: 1; height: 24px; }
  .gantt-tick { position: absolute; top: 0; bottom: 0; border-left: 1px solid var(--border); padding-left: 5px;
                font-size: 0.69rem; color: var(--muted); line-height: 24px; white-space: nowrap; pointer-events: none; }
  .gantt-row { display: flex; align-items: stretch; border-bottom: 1px solid var(--border); }
  .gantt-row:last-child { border-bottom: none; }
  .gantt-hdr { width: 146px; flex: 0 0 146px; box-sizing: border-box; position: sticky; left: 0; z-index: 10; background: var(--surface); border-right: 1px solid var(--border);
               box-shadow: 2px 0 6px rgba(15,23,42,0.06);
               padding: 8px 6px 8px 10px; display: flex; align-items: stretch; justify-content: space-between; gap: 6px; }
  .gantt-hdr-id { display: flex; flex-direction: column; justify-content: center; min-width: 0; }
  .gantt-node { font-weight: 700; font-size: 0.85rem; line-height: 1.25; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .gantt-busy { font-size: 0.72rem; color: var(--muted); white-space: nowrap; }
  .gantt-subtags { display: flex; flex-direction: column; flex: 0 0 36px; text-align: right; font-size: 0.64rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
  .gantt-subtags .st-plan { height: 22px; line-height: 22px; margin-bottom: 5px; }
  .gantt-subtags .st-live { height: 36px; line-height: 36px; font-weight: 600; color: var(--text); }
  .gantt-lanes { position: relative; flex: 1; padding: 8px 0; }
  .gantt-gridline { position: absolute; top: 0; bottom: 0; border-left: 1px dotted var(--border); opacity: 0.65; pointer-events: none; z-index: 0; }
  .gantt-sub { position: relative; width: 100%; border-radius: 5px; }
  .gantt-sub.plan { height: 22px; background: rgba(148,163,184,0.08); margin-bottom: 5px; }
  .gantt-sub.live { height: 36px; background: var(--bar-bg); }
  .gantt-plan { position: absolute; top: 2px; bottom: 2px; border-radius: 4px; font-size: 0.66rem; color: var(--muted);
                border: 1.5px dashed var(--muted); background: rgba(148,163,184,0.14); z-index: 1;
                display: flex; align-items: center; overflow: hidden; white-space: nowrap; box-sizing: border-box; }
  .gantt-plan.clipped { border-right: 2px solid var(--ok); border-top-right-radius: 1px; border-bottom-right-radius: 1px; }
  .gantt-plan.has-ov { border-right: none; border-top-right-radius: 0; border-bottom-right-radius: 0; }
  .gantt-plan-ov { position: absolute; top: 2px; bottom: 2px; border-top-right-radius: 4px; border-bottom-right-radius: 4px;
                   border: 1.5px dashed rgba(220,38,38,0.55); border-left: 2px solid var(--bad);
                   background: repeating-linear-gradient(45deg, rgba(220,38,38,0.16), rgba(220,38,38,0.16) 4px, rgba(220,38,38,0.04) 4px, rgba(220,38,38,0.04) 8px);
                   z-index: 1; box-sizing: border-box; }
  .gantt-plan.replan { border-color: var(--accent); color: var(--accent); background: var(--surface); z-index: 2; opacity: 0.92; }
  .gantt-plan .plbl { padding: 0 5px; overflow: hidden; text-overflow: ellipsis; }
  .gantt-slot { position: absolute; top: 3px; bottom: 3px; border-radius: 5px; font-size: 0.75rem; font-weight: 500;
                color: #fff; overflow: hidden; white-space: nowrap; z-index: 2; box-sizing: border-box;
                display: flex; align-items: center; background: var(--accent); opacity: 0.96;
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.18); }
  .gantt-slot .lbl { position: relative; z-index: 4; padding: 0 7px; text-shadow: 0 1px 2px rgba(0,0,0,0.55); overflow: hidden; text-overflow: ellipsis; }
  .gantt-slot .prog { position: absolute; left: 0; top: 0; bottom: 0; background: var(--ok); opacity: 0.95; z-index: 1; }
  .gantt-slot .ov-cap { position: absolute; top: 0; bottom: 0; z-index: 2; pointer-events: none;
                        background: repeating-linear-gradient(45deg, rgba(220,38,38,0.62), rgba(220,38,38,0.62) 4px, rgba(220,38,38,0.18) 4px, rgba(220,38,38,0.18) 8px);
                        border-left: 1.5px solid rgba(255,255,255,0.8); }
  .gantt-slot.done { background: var(--ok); }
  .gantt-slot.running { background: var(--warn); }
  .gantt-slot.paused { background: repeating-linear-gradient(135deg, #64748b, #64748b 5px, #475569 5px, #475569 10px); }
  .gantt-slot.crit { background: var(--crit); }
  .gantt-slot.failed { background: var(--bad); }
  .gantt-early { position: absolute; bottom: 0; height: 3px; border-radius: 2px; z-index: 4; pointer-events: none;
                 background: repeating-linear-gradient(90deg, var(--ok) 0 4px, rgba(22,163,74,0.30) 4px 8px); }
  .gantt-plan-end { position: absolute; top: 0; bottom: 0; width: 0; border-left: 1.5px dashed var(--muted); z-index: 4; pointer-events: none; opacity: 0.85; }
  .gantt-plan-end.early { border-left-color: var(--ok); }
  .gantt-now { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--bad); z-index: 5; pointer-events: none; }
  .legend { display: flex; gap: 10px 14px; flex-wrap: wrap; font-size: 0.76rem; color: var(--muted); margin: 6px 0 10px; }
  .lg-sw { display: inline-block; width: 12px; height: 10px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }
  svg.chart { width: 100%; height: 96px; display: block; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .metrics-grid { display: grid; gap: 12px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .m-panel { border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; background: var(--bg); min-width: 0; }
  .m-hdr { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; font-size: 0.8rem; }
  .m-title { font-weight: 600; color: var(--text); }
  .m-val { font-size: 0.78rem; color: var(--muted); }
  .m-leg { display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.71rem; color: var(--muted); margin-top: 3px; }
  .m-leg i { display: inline-block; width: 10px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }
  svg.mchart { width: 100%; height: 92px; display: block; }
  .eval-strip { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; font-size: 0.78rem; }

  /* Multi-Teacher 3-Stage Pipeline Board */
  .mt-hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
  .mt-tabs { display: inline-flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .mt-tab { padding: 4px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
            border: 1px solid var(--border); background: var(--bg); color: var(--text); cursor: pointer; }
  .mt-tab.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .mt-tab.stage-tab { font-size: 0.74rem; padding: 3px 9px; }
  .mt-stages { display: grid; gap: 12px; grid-template-columns: repeat(3, minmax(0, 1fr)); margin-bottom: 12px; }
  .mt-col { border: 1px solid var(--border); border-top: 3px solid var(--accent); border-radius: 10px;
            background: var(--bg); padding: 11px; display: flex; flex-direction: column; gap: 9px; min-width: 0; }
  .mt-col.s2 { border-top-color: var(--crit); }
  .mt-col.s3 { border-top-color: var(--ok); }
  .mt-col-hdr { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }
  .mt-col-title { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text); }
  .mt-col-sub { font-size: 0.72rem; color: var(--muted); }
  .mt-roll-bar { display: flex; flex-wrap: wrap; gap: 6px; }
  .mt-tile { border: 1px solid var(--border); border-radius: 9px; padding: 10px; background: var(--surface);
             transition: border-color 0.15s, box-shadow 0.15s; min-width: 0; }
  .mt-tile.clickable { cursor: pointer; }
  .mt-tile.clickable:hover { border-color: var(--accent); }
  .mt-tile.selected { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(37,99,235,0.22); }
  .mt-tile.pending { opacity: 0.72; border-style: dashed; }
  .mt-tile-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; }
  .mt-badge { display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 0.72rem; font-weight: 700;
              color: #fff; background: var(--accent); white-space: nowrap; }
  .mt-badge.warn { background: var(--warn); }
  .mt-badge.ok { background: var(--ok); }
  .mt-badge.crit { background: var(--crit); }
  .mt-run { font-size: 0.78rem; font-weight: 600; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .mt-sub { font-size: 0.73rem; color: var(--muted); margin-bottom: 6px; }
  .mt-bar { height: 6px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; margin: 4px 0 6px; }
  .mt-bar > span { display: block; height: 100%; background: var(--accent); }
  .mt-bar.ok > span { background: var(--ok); }
  .mt-bar.warn > span { background: var(--warn); }
  .mt-bar.crit > span { background: var(--crit); }
  svg.mt-spark { width: 100%; height: 42px; display: block; margin: 4px 0 6px; }
  .mt-kv { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 8px; font-size: 0.74rem; }
  .mt-kv-item { display: flex; justify-content: space-between; gap: 4px; border-top: 1px dashed var(--border); padding-top: 3px; min-width: 0; }
  .mt-kv-k { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .mt-kv-v { font-weight: 600; color: var(--text); white-space: nowrap; }
  .mt-dom-row { display: flex; gap: 5px; flex-wrap: wrap; margin: 4px 0 6px; }
  .mt-dom-pill { font-size: 0.71rem; padding: 2px 6px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); }
  .mt-dom-pill.t1 { border-color: var(--accent); color: var(--accent); }
  .mt-dom-pill.t2 { border-color: var(--warn); color: var(--warn); }
  .mt-dom-pill.t3 { border-color: var(--ok); color: var(--ok); }
  tr.mt-row.clickable { cursor: pointer; }
  tr.mt-row.clickable:hover { background: rgba(37,99,235,0.06); }
  tr.mt-row.selected { background: rgba(37,99,235,0.12); font-weight: 600; }
  @media (max-width: 1040px) {
    .mt-stages { grid-template-columns: minmax(0, 1fr); }
  }
  @media (max-width: 720px) {
    .metrics-grid { grid-template-columns: minmax(0, 1fr); }
    .wrap { padding: 12px; }
    .grid { grid-template-columns: minmax(0, 1fr); gap: 10px; }
    .card { padding: 12px; }
    h1 { font-size: 1.08rem; }
    .kpi { font-size: 1.38rem; }
    button { padding: 5px 10px; font-size: 0.8rem; }
    .gantt-axis-corner, .gantt-hdr { width: 122px; flex: 0 0 122px; padding: 8px 6px 8px 8px; }
    .gantt-node { font-size: 0.78rem; }
    table { font-size: 0.78rem; }
    th, td { padding: 6px 7px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Qwen4-RefinedML Live Cluster Dashboard</h1>
      <div class="meta" id="hdr-meta">Connecting...</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <label class="sub" style="margin:0;display:flex;align-items:center;gap:6px;">
        Round:
        <select id="run-select" style="background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:0.84rem;font-family:inherit;cursor:pointer;">
          <option value="auto">Auto (Live)</option>
        </select>
      </label>
      <span class="pill" id="meter-pill">METER</span>
      <button id="meter-btn" type="button">Toggle Meter</button>
      <button id="rebal-btn" type="button">Rebalance (Live)</button>
      <button id="refresh-btn" type="button">Refresh</button>
      <button id="theme-btn" type="button">Toggle Theme</button>
    </div>
  </header>
  <div id="hist-banner" class="card" style="display:none;margin-bottom:14px;padding:10px 14px;border-color:var(--warn);background:rgba(217,119,6,0.08);">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
      <span id="hist-banner-txt" style="font-size:0.86rem;font-weight:600;"></span>
      <button id="back-live-btn" type="button">Back to Live Round</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Live Cluster Power</h2>
      <div class="kpi mono" id="live-w">-- W</div>
      <div class="sub" id="pwr-sub">Avg -- W | Peak -- W</div>
    </div>
    <div class="card">
      <h2>Cumulative Energy</h2>
      <div class="kpi mono" id="cum-kwh">-- kWh</div>
      <div class="sub" id="cum-sub">Today -- Wh | Session -- Wh</div>
    </div>
    <div class="card">
      <h2>Schedule Makespan</h2>
      <div class="kpi mono" id="ms-val">-- h</div>
      <div class="sub" id="ms-sub">Status: --</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <h2>Power Consumption Trend (W)</h2>
    <svg class="chart" id="pwr-chart" viewBox="0 0 600 96" preserveAspectRatio="none"></svg>
    <div class="sub" id="node-wh-sub"></div>
  </div>

  <div class="grid" id="nodes-grid"></div>

  <div class="card" id="mt-pipeline-card" style="margin-bottom:16px;">
    <div class="mt-hdr">
      <div>
        <h2 style="margin:0;">Multi-Teacher 3-Stage Pipeline (Stage 1 Teachers &rarr; Stage 2 MOPD &rarr; Stage 3 OAPL)</h2>
        <div class="sub" id="mt-pipe-sub" style="margin-top:2px;">Click any Teacher or Stage card to inspect its step-by-step curves below. All Loss, val-*, and KL gap metrics: &darr; lower is better (0 KL = identical to teacher).</div>
      </div>
      <div class="mt-tabs" id="mt-pipe-tabs"></div>
    </div>
    <div class="mt-stages" id="mt-stages-grid"></div>
    <div class="table-wrap" id="mt-table-wrap" style="margin-top:6px;">
      <table>
        <thead>
          <tr>
            <th>Stage</th><th>Run</th><th>Algo</th><th>Steps</th>
            <th title="Training loss (lower is better)">Train Loss &darr;</th>
            <th title="Forward-KL distance from each teacher (0 = identical to teacher; lower = closer, higher T3 = more drift from stock)">Teacher KL Gap &darr; (T1 / T2 / T3)</th>
            <th title="BF16 validation CE loss on val-r5-core (lower is better vs stock)">val-core &darr; (ans)</th>
            <th title="BF16 validation CE loss on val-r5-euro6-translit (lower is better vs stock)">val-euro6 &darr;</th>
            <th title="BF16 validation CE loss on val-r6-t2-ldoc (lower is better vs stock)">val-ldoc &darr;</th>
            <th title="Forward-KL drift vs stock on val-r5-preserve (lower = better preservation)">Pres KL &darr;</th>
            <th title="Forbidden-script mass on non-Latin languages (lower is better) / entropy H">forb oth &darr; / H</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="mt-table-body"></tbody>
      </table>
    </div>
  </div>

  <div class="card" id="train-metrics-card" style="margin-bottom:16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <h2 style="margin:0;">Detailed Stage / Teacher Metrics</h2>
        <div class="mt-tabs" id="tm-stage-tabs"></div>
      </div>
      <div class="sub mono" id="tm-meta" style="margin:0;">Waiting for training metrics...</div>
    </div>
    <div class="metrics-grid">
      <div class="m-panel">
        <div class="m-hdr"><span class="m-title" id="tm-loss-lbl">SFT Loss (CE)</span><span class="m-val mono" id="tm-loss-val">--</span></div>
        <svg class="mchart" id="tm-loss-svg" viewBox="0 0 360 92" preserveAspectRatio="none"></svg>
        <div class="m-leg" id="tm-loss-leg"></div>
      </div>
      <div class="m-panel">
        <div class="m-hdr"><span class="m-title" id="tm-ban-lbl">Script-Ban (ban / words)</span><span class="m-val mono" id="tm-ban-val">--</span></div>
        <svg class="mchart" id="tm-ban-svg" viewBox="0 0 360 92" preserveAspectRatio="none"></svg>
        <div class="m-leg" id="tm-ban-leg"></div>
      </div>
      <div class="m-panel">
        <div class="m-hdr"><span class="m-title" id="tm-kl-lbl">Selective Forward-KL (vs stock)</span><span class="m-val mono" id="tm-kl-val">--</span></div>
        <svg class="mchart" id="tm-kl-svg" viewBox="0 0 360 92" preserveAspectRatio="none"></svg>
        <div class="m-leg" id="tm-kl-leg"></div>
      </div>
      <div class="m-panel">
        <div class="m-hdr"><span class="m-title" id="tm-tps-lbl">Throughput (tok/s) &amp; LR</span><span class="m-val mono" id="tm-tps-val">--</span></div>
        <svg class="mchart" id="tm-tps-svg" viewBox="0 0 360 92" preserveAspectRatio="none"></svg>
        <div class="m-leg" id="tm-tps-leg"></div>
      </div>
    </div>
    <div class="eval-strip" id="tm-eval-strip"></div>
    <div class="eval-strip" id="eval-prog-strip"></div>
    <div class="eval-strip" id="mopd-pipe-strip"></div>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <div class="gantt-toolbar">
      <h2 style="margin:0;">Multi-Node Schedule Gantt (Plan vs Live Progress)</h2>
      <div class="gantt-zoom">
        <span class="sub" style="margin:0;font-size:0.75rem;">Zoom:</span>
        <div class="gantt-seg">
          <button type="button" data-zoom="fit">Fit</button>
          <button type="button" data-zoom="1x" class="active">1x (Scroll)</button>
          <button type="button" data-zoom="2x">2x (Wide)</button>
        </div>
        <button type="button" id="gantt-now-btn" class="gantt-now-btn" title="Jump timeline to current NOW position">&#9679; Jump to NOW</button>
      </div>
    </div>
    <div class="legend">
      <span><i class="lg-sw" style="border:1.5px dashed var(--muted);background:rgba(148,163,184,0.18);"></i>Locked launch plan</span>
      <span><i class="lg-sw" style="border:1.5px dashed var(--accent);background:var(--surface);"></i>Calibrated plan (pending)</span>
      <span><i class="lg-sw" style="background:var(--ok);"></i>Completed / elapsed</span>
      <span><i class="lg-sw" style="background:var(--warn);"></i>Running remaining</span>
      <span><i class="lg-sw" style="background:var(--crit);"></i>Critical-path pending</span>
      <span><i class="lg-sw" style="background:var(--bad);"></i>Overrun / NOW</span>
      <span><i class="lg-sw" style="background:repeating-linear-gradient(90deg,var(--ok) 0 3px,rgba(22,163,74,0.30) 3px 6px);"></i>Saved early (strip under the bar)</span>
    </div>
    <div class="gantt-scroll" id="gantt-scroll"><div id="gantt-box"></div></div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Task</th><th>Node</th><th>Status</th><th>Progress</th><th>Live Window (dur)</th><th>Plan (dur)</th><th>Step Pace</th><th>Workload</th></tr></thead>
        <tbody id="tasks-body"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Rebalance &amp; Recent Execution History</h2>
    <div id="rebal-box" class="sub" style="margin-bottom:10px;"></div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>UTC</th><th>Task</th><th>Node</th><th>Est</th><th>Actual</th><th>Drift</th><th>RC</th></tr></thead>
        <tbody id="hist-body"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const root = document.documentElement;
if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) root.setAttribute('data-theme', 'dark');
document.getElementById('theme-btn').onclick = () => {
  root.setAttribute('data-theme', root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
};
document.getElementById('refresh-btn').onclick = () => refresh();
document.getElementById('meter-btn').onclick = async () => {
  const r = await fetch('/api/meter', {method: 'POST'});
  const j = await r.json();
  document.getElementById('hdr-meta').textContent = j.message || 'Meter toggled';
  refresh();
};
document.getElementById('rebal-btn').onclick = async () => {
  const r = await fetch('/api/rebalance', {method: 'POST'});
  const j = await r.json();
  document.getElementById('hdr-meta').textContent = j.message || 'Rebalanced';
  refresh();
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderChart(series) {
  const svg = document.getElementById('pwr-chart');
  if (!series || series.length < 2) {
    svg.innerHTML = '<text x="10" y="52" fill="#94a3b8" font-size="12">Collecting live wattage samples...</text>';
    return;
  }
  const vals = series.map(p => p.total_w);
  const hi = Math.max(50, ...vals) * 1.1;
  const pts = vals.map((v, i) => {
    const x = (i / (vals.length - 1)) * 596 + 2;
    const y = 90 - (v / hi) * 82;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const fillPts = `2,92 ${pts} 598,92`;
  svg.innerHTML = `
    <polygon points="${fillPts}" fill="rgba(37,99,235,0.14)" />
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="2.2" />
    <text x="6" y="14" fill="var(--muted)" font-size="11">${hi.toFixed(0)}W</text>
    <text x="6" y="90" fill="var(--muted)" font-size="11">0W</text>`;
}

function renderMiniChart(svgId, seriesList, opts = {}) {
  const svg = document.getElementById(svgId);
  const allVals = seriesList.flatMap(s => s.vals.filter(v => v != null && Number.isFinite(v)));
  if (allVals.length < 2) {
    svg.innerHTML = '<text x="8" y="48" fill="#94a3b8" font-size="11">Waiting for step metrics...</text>';
    return;
  }
  const minV = opts.zeroMin ? Math.min(0, ...allVals) : Math.min(...allVals);
  const maxV = opts.maxVal != null ? Math.max(opts.maxVal, ...allVals) : Math.max(...allVals);
  const pad = Math.max((maxV - minV) * 0.14, 1e-4);
  const lo = opts.zeroMin && minV >= 0 ? 0 : (minV - pad);
  const hi = opts.maxVal != null && maxV <= opts.maxVal ? opts.maxVal : (maxV + pad);
  const spanY = Math.max(1e-9, hi - lo);
  const W = 360, H = 92;
  const yOf = v => Math.max(4, Math.min(H - 6, (H - 8) - ((v - lo) / spanY) * (H - 18)));
  const baseY = (lo < 0 && hi > 0) ? yOf(0) : (H - 8);

  function toPts(arr) {
    const valid = arr.map((v, i) => (v != null && Number.isFinite(v)) ? [i, v] : null).filter(Boolean);
    const n = Math.max(1, arr.length - 1);
    return valid.map(([i, v]) => {
      const x = 4 + (i / n) * (W - 8);
      const y = yOf(v);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }

  let html = `<line x1="4" y1="${H-8}" x2="${W-4}" y2="${H-8}" stroke="var(--border)" stroke-width="1" />`;
  if (lo < 0 && hi > 0) {
    html += `<line x1="4" y1="${baseY.toFixed(1)}" x2="${W-4}" y2="${baseY.toFixed(1)}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3,3" opacity="0.65" />`;
  }
  seriesList.forEach(s => {
    const pts = toPts(s.vals);
    if (!pts) return;
    if (s.fill) {
      const firstX = pts.split(' ')[0].split(',')[0];
      const lastX = pts.split(' ').slice(-1)[0].split(',')[0];
      html += `<polygon points="${firstX},${baseY.toFixed(1)} ${pts} ${lastX},${baseY.toFixed(1)}" fill="${s.fill}" />`;
    }
    html += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} />`;
  });
  const fmt = opts.fmt || (v => v.toFixed(3));
  html += `<text x="6" y="13" fill="var(--muted)" font-size="10">${fmt(hi)}</text>`;
  html += `<text x="6" y="${H-11}" fill="var(--muted)" font-size="10">${fmt(lo)}</text>`;
  svg.innerHTML = html;
}

function fmtNum(v, d = 4) {
  return (v != null && Number.isFinite(Number(v))) ? Number(v).toFixed(d) : '-';
}

function buildSparkSvg(seriesList) {
  const allVals = seriesList.flatMap(s => s.vals.filter(v => v != null && Number.isFinite(v)));
  if (allVals.length < 2) {
    return '<svg class="mt-spark" viewBox="0 0 220 42"><text x="4" y="24" fill="var(--muted)" font-size="10">No step curve yet</text></svg>';
  }
  const lo = Math.min(0, ...allVals);
  const hi = Math.max(...allVals) * 1.08 + 1e-6;
  const span = Math.max(1e-9, hi - lo);
  const W = 220, H = 42;
  let body = `<line x1="2" y1="${H-3}" x2="${W-2}" y2="${H-3}" stroke="var(--border)" stroke-width="1" />`;
  seriesList.forEach(s => {
    const valid = s.vals.map((v, i) => (v != null && Number.isFinite(v)) ? [i, v] : null).filter(Boolean);
    if (valid.length < 2) return;
    const n = Math.max(1, s.vals.length - 1);
    const pts = valid.map(([i, v]) => {
      const x = 3 + (i / n) * (W - 6);
      const y = Math.max(3, Math.min(H - 4, (H - 4) - ((v - lo) / span) * (H - 9)));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    body += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.7}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} />`;
  });
  return `<svg class="mt-spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${body}</svg>`;
}

function selectRun(runName, keepPipeline = true) {
  selectedRun = runName || 'auto';
  runSel.value = selectedRun;
  const url = new URL(window.location.href);
  if (selectedRun === 'auto') url.searchParams.delete('run'); else url.searchParams.set('run', selectedRun);
  if (!keepPipeline) {
    selectedPipeline = '';
    url.searchParams.delete('pipeline');
  }
  window.history.replaceState({}, '', url);
  refresh();
}

function selectPipeline(pipeName, pipelines) {
  selectedPipeline = pipeName || '';
  const url = new URL(window.location.href);
  if (selectedPipeline) url.searchParams.set('pipeline', selectedPipeline); else url.searchParams.delete('pipeline');
  const p = (pipelines || {})[selectedPipeline];
  if (p) {
    const stageRuns = (p.stage_rows || []).map(r => r.run_name).filter(Boolean);
    if (stageRuns.length && !stageRuns.includes(selectedRun)) {
      selectedRun = stageRuns[stageRuns.length - 1];
      runSel.value = selectedRun;
      url.searchParams.set('run', selectedRun);
    }
  }
  window.history.replaceState({}, '', url);
  refresh();
}

function renderMultiTeacher(mt, activeRunName) {
  const card = document.getElementById('mt-pipeline-card');
  const tabsEl = document.getElementById('mt-pipe-tabs');
  const gridEl = document.getElementById('mt-stages-grid');
  const tblBody = document.getElementById('mt-table-body');
  const subEl = document.getElementById('mt-pipe-sub');
  const tmTabsEl = document.getElementById('tm-stage-tabs');
  const availPipes = (mt && mt.available_pipelines) || [];
  const pipes = (mt && mt.pipelines) || {};
  if (!availPipes.length) {
    card.style.display = 'none';
    tmTabsEl.innerHTML = '';
    return;
  }
  card.style.display = 'block';
  const curPipeName = (selectedPipeline && pipes[selectedPipeline])
    ? selectedPipeline
    : ((mt && mt.selected_pipeline && pipes[mt.selected_pipeline]) ? mt.selected_pipeline : availPipes[0]);
  const pipe = pipes[curPipeName];
  if (!pipe) return;

  tabsEl.innerHTML = availPipes.map(pn => {
    const po = pipes[pn];
    const active = pn === curPipeName ? 'active' : '';
    const stTag = po.status === 'running' ? 'LIVE' : `${po.stages_done}/${po.stages_total}`;
    return `<button type="button" class="mt-tab ${active}" data-pipe="${esc(pn)}">${esc(pn)} (${esc(stTag)})</button>`;
  }).join('');
  tabsEl.querySelectorAll('button[data-pipe]').forEach(btn => {
    btn.onclick = () => selectPipeline(btn.getAttribute('data-pipe'), pipes);
  });

  subEl.textContent = `Pipeline "${pipe.pipeline_run}" · ${pipe.stages_done}/${pipe.stages_total} stages complete (${pipe.runs_done}/${pipe.runs_total} runs) — click any Teacher or Stage card to inspect full curves below.`;

  const statePill = st => {
    const s = String(st || '').toLowerCase();
    if (s === 'running') return '<span class="pill crit">RUNNING</span>';
    if (s === 'completed') return '<span class="pill on">DONE</span>';
    if (s === 'reference') return '<span class="pill on">REF</span>';
    if (s === 'paused') return '<span class="pill off">PAUSED</span>';
    return '<span class="pill">PENDING</span>';
  };

  const renderTile = c => {
    const m = c.metrics || {};
    const clickable = Boolean(c.run_name);
    const isSel = clickable && c.run_name === activeRunName;
    const isPend = c.state === 'pending';
    const cls = `mt-tile ${clickable ? 'clickable' : ''} ${isSel ? 'selected' : ''} ${isPend ? 'pending' : ''}`;
    const badgeCls = c.accent === 'warn' ? 'warn' : (c.accent === 'ok' ? 'ok' : (c.accent === 'crit' ? 'crit' : ''));
    const barCls = c.accent === 'warn' ? 'warn' : (c.accent === 'ok' ? 'ok' : (c.accent === 'crit' ? 'crit' : ''));

    let sparkHtml = '';
    const sp = c.spark || [];
    if (c.stage_key === 'mopd' && sp.length >= 2) {
      sparkHtml = buildSparkSvg([
        {vals: sp.map(x => x.t1), color: 'var(--accent)', width: 1.8},
        {vals: sp.map(x => x.t2), color: 'var(--warn)', width: 1.8},
        {vals: sp.map(x => x.t3), color: 'var(--ok)', width: 1.6, dash: '4,2'},
      ]);
    } else if (c.stage_key === 'oapl' && sp.length >= 2) {
      sparkHtml = buildSparkSvg([
        {vals: sp.map(x => x.l), color: 'var(--ok)', width: 1.8},
        {vals: sp.map(x => x.d != null ? x.d * 10 : null), color: 'var(--warn)', width: 1.5, dash: '3,2'},
      ]);
    } else if ((c.stage_key === 't1' || c.stage_key === 't2') && sp.length >= 2) {
      sparkHtml = buildSparkSvg([
        {vals: sp.map(x => x.l), color: c.stage_key === 't2' ? 'var(--warn)' : 'var(--accent)', width: 1.8},
        {vals: sp.map(x => x.k), color: 'var(--ok)', width: 1.5, dash: '3,2'},
      ]);
    }

    let domHtml = '';
    if (c.stage_key === 'mopd' && (m.dom_t1 != null || m.dom_t2 != null || m.dom_t3 != null)) {
      const fPair = (a, b) => (a != null && b != null) ? `${a.toFixed(3)}→${b.toFixed(3)}` : fmtNum(b, 3);
      domHtml = `<div class="mt-dom-row mono" title="KL distance to each teacher (↓ lower = closer to teacher; higher T3 = more drift from stock)">
        <span class="mt-dom-pill t1" title="KL gap to T1 short/translit teacher (↓ closer)">T1 gap ${fPair(m.dom_t1_first, m.dom_t1)}</span>
        <span class="mt-dom-pill t2" title="KL gap to T2 long-doc/batch teacher (↓ closer)">T2 gap ${fPair(m.dom_t2_first, m.dom_t2)}</span>
        <span class="mt-dom-pill t3" title="KL drift from T3=stock reference (0 = exact stock; higher = drifted away from stock)">T3 drift ${fPair(m.dom_t3_first, m.dom_t3)}</span>
      </div>`;
    }

    const kv = [];
    if (c.state === 'reference') {
      kv.push(['val-core ↓', fmtNum(m.val_core, 4)], ['val-euro6 ↓', fmtNum(m.val_euro6, 4)]);
      kv.push(['val-ldoc ↓', fmtNum(m.val_ldoc, 4)], ['val-pres ↓', fmtNum(m.val_pres, 4)]);
    } else if (!isPend) {
      if (c.stage_key === 'mopd') {
        kv.push(['Distill Loss ↓', m.loss_first != null ? `${fmtNum(m.loss_first, 3)}→${fmtNum(m.loss, 3)}` : fmtNum(m.loss, 4)]);
        kv.push(['JSD ↓ / Ent', `${fmtNum(m.rev_kl, 4)} / ${fmtNum(m.ent, 3)}`]);
      } else if (c.stage_key === 'oapl') {
        kv.push(['OAPL Loss ↓', fmtNum(m.loss, 4)], ['|Δ logp|', fmtNum(m.delta_abs, 5)]);
        kv.push(['KL (k3) ↓ / Ent', `${fmtNum(m.kl, 5)} / ${fmtNum(m.ent, 3)}`], ['Grad Norm', fmtNum(m.gnorm, 3)]);
      } else {
        kv.push(['Train Loss ↓', m.loss_first != null ? `${fmtNum(m.loss_first, 2)}→${fmtNum(m.loss, 3)}` : fmtNum(m.loss, 4)]);
        if (m.ban != null) kv.push(['Script-Ban ↓', `${fmtNum(m.ban, 3)} / w:${fmtNum(m.words, 2)}`]);
        else kv.push(['KL ↓ / kl_only', `${fmtNum(m.kl, 3)} / ${fmtNum(m.kl_only, 4)}`]);
      }
      if (m.val_core != null) kv.push(['val-core ↓ (ans)', `${fmtNum(m.val_core, 3)} (${fmtNum(m.val_core_ans, 3)})`]);
      if (m.val_ldoc != null) kv.push(['val-ldoc ↓', fmtNum(m.val_ldoc, 4)]);
      else if (m.val_euro6 != null) kv.push(['val-euro6 ↓', fmtNum(m.val_euro6, 4)]);
      if (m.pres_kl != null) kv.push(['Pres ref_kl ↓', fmtNum(m.pres_kl, 4)]);
      if (m.forb_oth != null || m.forb_h != null) kv.push(['forb oth ↓ / H', `${fmtNum(m.forb_oth, 4)} / ${fmtNum(m.forb_h, 3)}`]);
    }

    const progLine = c.of
      ? `<div class="mt-bar ${barCls}"><span style="width:${(c.pct || 0).toFixed(1)}%"></span></div>
         <div class="sub mono" style="margin:0 0 4px;font-size:0.71rem;">step ${c.step}/${c.of} (${(c.pct || 0).toFixed(0)}%)${c.tok_per_s != null ? ` · ${Math.round(c.tok_per_s)} tok/s` : ''}${c.min != null ? ` · ${Number(c.min).toFixed(1)}m` : ''}${c.eta_min ? ` · ETA ${Number(c.eta_min).toFixed(0)}m` : ''}</div>`
      : '';

    const kvHtml = kv.length
      ? `<div class="mt-kv mono">${kv.map(([k, v]) => `<div class="mt-kv-item"><span class="mt-kv-k">${esc(k)}</span><span class="mt-kv-v">${esc(v)}</span></div>`).join('')}</div>`
      : '';

    return `<div class="${cls}" ${clickable ? `data-run="${esc(c.run_name)}"` : ''}>
      <div class="mt-tile-top">
        <div style="display:flex;align-items:center;gap:6px;min-width:0;">
          <span class="mt-badge ${badgeCls}">${esc(c.badge)}</span>
          <span class="mt-run mono">${esc(c.run_name || c.title)}</span>
        </div>
        ${statePill(c.state)}
      </div>
      <div class="mt-sub">${esc(c.subtitle || c.title)}</div>
      ${progLine}
      ${domHtml}
      ${sparkHtml}
      ${kvHtml}
    </div>`;
  };

  const r = pipe.rollouts || {};
  const mRollPills = [];
  if (r.prompts_mopd) mRollPills.push(`<span class="pill">Prompts: ${r.prompts_mopd}</span>`);
  if (r.rollouts_mopd_r1) mRollPills.push(`<span class="pill ${r.rollouts_mopd_r1 >= (r.prompts_mopd || 1) ? 'on' : 'crit'}">R1 Roll: ${r.rollouts_mopd_r1}</span>`);
  if (r.rollouts_mopd_r2) mRollPills.push(`<span class="pill ${r.rollouts_mopd_r2 >= (r.prompts_mopd || 1) ? 'on' : 'crit'}">R2 Roll: ${r.rollouts_mopd_r2}</span>`);
  const oRollPills = [];
  if (r.prompts_oapl) oRollPills.push(`<span class="pill">Prompts: ${r.prompts_oapl}</span>`);
  if (r.rollouts_oapl) oRollPills.push(`<span class="pill ${r.rollouts_oapl >= (r.prompts_oapl || 1) ? 'on' : 'crit'}">OAPL Roll: ${r.rollouts_oapl}</span>`);
  if (r.oapl_contrast) oRollPills.push(`<span class="pill on">Contrast: ${r.oapl_contrast}</span>`);

  gridEl.innerHTML = `
    <div class="mt-col s1">
      <div class="mt-col-hdr"><span class="mt-col-title">Stage 1 · Specialist Teachers</span><span class="mt-col-sub">T1 / T2 / T3</span></div>
      ${(pipe.stage1_teachers || []).map(renderTile).join('')}
    </div>
    <div class="mt-col s2">
      <div class="mt-col-hdr"><span class="mt-col-title">Stage 2 · Multi-Teacher MOPD</span><span class="mt-col-sub">Dense Top-32 FKL+JSD</span></div>
      ${mRollPills.length ? `<div class="mt-roll-bar">${mRollPills.join('')}</div>` : ''}
      ${(pipe.stage2_mopd || []).map(renderTile).join('')}
    </div>
    <div class="mt-col s3">
      <div class="mt-col-hdr"><span class="mt-col-title">Stage 3 · Reinforced OAPL</span><span class="mt-col-sub">6-Slice + MetricX-24</span></div>
      ${oRollPills.length ? `<div class="mt-roll-bar">${oRollPills.join('')}</div>` : ''}
      ${(pipe.stage3_oapl || []).map(renderTile).join('')}
    </div>`;

  gridEl.querySelectorAll('.mt-tile[data-run]').forEach(el => {
    el.onclick = () => selectRun(el.getAttribute('data-run'), true);
  });

  // Stage-by-Stage Progression Table
  const rows = pipe.stage_rows || [];
  const stockM = ((rows.find(x => x.state === 'reference') || {}).metrics) || {};
  const fmtValDelta = (val, ref, digits = 4) => {
    if (val == null) return '-';
    const base = fmtNum(val, digits);
    if (ref == null || !Number.isFinite(Number(val)) || !Number.isFinite(Number(ref))) return base;
    const d = Number(val) - Number(ref);
    if (Math.abs(d) < 1e-6) return base;
    const cls = d < 0 ? 'var(--ok)' : 'var(--crit)';
    const sign = d > 0 ? '+' : '';
    return `${base} <span style="color:${cls};font-size:0.74rem;">(${sign}${d.toFixed(3)})</span>`;
  };
  tblBody.innerHTML = rows.length ? rows.map(c => {
    const m = c.metrics || {};
    const clickable = Boolean(c.run_name);
    const isSel = clickable && c.run_name === activeRunName;
    const isRef = c.state === 'reference';
    const fklTxt = (m.dom_t1 != null || m.dom_t2 != null || m.dom_t3 != null)
      ? `<span style="color:var(--accent)">${fmtNum(m.dom_t1, 3)}</span> / <span style="color:var(--warn)">${fmtNum(m.dom_t2, 3)}</span> / <span style="color:var(--ok)">${fmtNum(m.dom_t3, 3)}</span>`
      : '-';
    const vcTxt = m.val_core != null
      ? `${isRef ? fmtNum(m.val_core, 4) : fmtValDelta(m.val_core, stockM.val_core, 4)}${m.val_core_ans != null ? ` <span class="sub">(${fmtNum(m.val_core_ans, 3)})</span>` : ''}`
      : '-';
    const veTxt = isRef ? fmtNum(m.val_euro6, 4) : fmtValDelta(m.val_euro6, stockM.val_euro6, 4);
    const vlTxt = isRef ? fmtNum(m.val_ldoc, 4) : fmtValDelta(m.val_ldoc, stockM.val_ldoc, 4);
    const forbTxt = (m.forb_oth != null || m.forb_h != null)
      ? `${fmtNum(m.forb_oth, 4)} / ${fmtNum(m.forb_h, 3)}`
      : '-';
    return `<tr class="mt-row ${clickable ? 'clickable' : ''} ${isSel ? 'selected' : ''}" ${clickable ? `data-run="${esc(c.run_name)}"` : ''}>
      <td><span class="mt-badge ${c.accent === 'warn' ? 'warn' : (c.accent === 'ok' ? 'ok' : (c.accent === 'crit' ? 'crit' : ''))}">${esc(c.badge)}</span></td>
      <td class="mono">${esc(c.run_name || 'stock (base)')}</td>
      <td class="mono">${esc(String(c.algo || '').toUpperCase())}</td>
      <td class="mono">${c.of ? `${c.step}/${c.of}` : '-'}</td>
      <td class="mono">${fmtNum(m.loss, 4)}</td>
      <td class="mono">${fklTxt}</td>
      <td class="mono">${vcTxt}</td>
      <td class="mono">${veTxt}</td>
      <td class="mono">${vlTxt}</td>
      <td class="mono">${fmtNum(m.pres_kl, 4)}</td>
      <td class="mono">${forbTxt}</td>
      <td>${statePill(c.state)}</td>
    </tr>`;
  }).join('') : '<tr><td colspan="12" class="sub">No stage runs recorded for this pipeline yet.</td></tr>';

  tblBody.querySelectorAll('tr[data-run]').forEach(el => {
    el.onclick = () => selectRun(el.getAttribute('data-run'), true);
  });

  // Quick-switch Stage Tabs right in the Detailed Training Metrics card header
  const stageButtons = rows.filter(c => c.run_name);
  tmTabsEl.innerHTML = stageButtons.map(c => {
    const active = c.run_name === activeRunName ? 'active' : '';
    return `<button type="button" class="mt-tab stage-tab ${active}" data-run="${esc(c.run_name)}">${esc(c.badge)}</button>`;
  }).join('');
  tmTabsEl.querySelectorAll('button[data-run]').forEach(btn => {
    btn.onclick = () => selectRun(btn.getAttribute('data-run'), true);
  });
}

function renderTrainMetrics(tm) {
  const pts = (tm && tm.points) || [];
  const meta = document.getElementById('tm-meta');
  const evStrip = document.getElementById('tm-eval-strip');
  const legLoss = document.getElementById('tm-loss-leg');
  const legBan = document.getElementById('tm-ban-leg');
  const legKl = document.getElementById('tm-kl-leg');
  const legTps = document.getElementById('tm-tps-leg');
  const renderEval = () => {
    const ev = (tm && tm.eval) || {};
    const pills = [];
    if (ev.vals) {
      const ansMap = ev.ans_vals || {};
      const klMap = ev.ref_kls || {};
      Object.entries(ev.vals).forEach(([k, v]) => {
        const extra = [];
        if (ansMap[k] != null) extra.push(`ans ${Number(ansMap[k]).toFixed(4)}`);
        if (klMap[k] != null) extra.push(`KL ${Number(klMap[k]).toFixed(4)}`);
        const suf = extra.length ? ` (${extra.join(', ')})` : '';
        pills.push(`<span class="pill">val:${esc(k)} = ${Number(v).toFixed(4)}${esc(suf)}</span>`);
      });
    }
    if (ev.diag && Object.keys(ev.diag).length) {
      pills.push(`<span class="pill on">diag@0.7 own_oth=${ev.diag.own_oth} | own_en=${ev.diag.own_en} | CE=${ev.diag.ce} | H=${ev.diag.h}</span>`);
    }
    if (!pills.length) {
      pills.push('<span class="sub">BF16 validation &amp; script-diag metrics appear automatically once eval finishes.</span>');
    }
    evStrip.innerHTML = pills.join('');
  };
  if (!pts.length) {
    meta.textContent = 'No training step history available.';
    ['tm-loss-val','tm-ban-val','tm-kl-val','tm-tps-val'].forEach(id => { document.getElementById(id).textContent = '--'; });
    ['tm-loss-svg','tm-ban-svg','tm-kl-svg','tm-tps-svg'].forEach(id => renderMiniChart(id, []));
    [legLoss, legBan, legKl, legTps].forEach(el => { if (el) el.innerHTML = ''; });
    renderEval();
    return;
  }
  const first = pts[0], last = pts[pts.length - 1];
  const oomSum = pts.reduce((a, p) => a + (p.oom || 0), 0);
  const algo = (last.algo || 'sft').toLowerCase();
  const algoLbl = algo === 'mopd' ? 'MOPD' : (algo === 'oapl' ? 'OAPL' : 'SFT');
  meta.textContent = `${tm.run_name} @ ${tm.node_id} (${tm.state}, ${algoLbl}) | step ${first.step}..${last.step}/${last.of || '?'} | ${pts.length} pts${algo === 'sft' ? ` | OOM=${oomSum}` : ''}`;

  const ema = (arr, a = 0.25) => {
    let cur = null;
    return arr.map(v => {
      if (v == null) return cur;
      cur = cur == null ? v : a * v + (1 - a) * cur;
      return cur;
    });
  };
  const fLast = (arr, d = 4) => {
    const v = arr.filter(x => x != null);
    return v.length ? `${v[0].toFixed(d)} -> ${v[v.length - 1].toFixed(d)}` : '--';
  };
  const losses = pts.map(p => p.loss);
  const tps = pts.map(p => p.tok_per_s);
  const lrs = pts.map(p => p.lr);
  const lastLr = lrs.filter(x => x != null).slice(-1)[0];
  const maxTps = Math.max(1, ...tps.filter(x => x != null));
  const maxLr = Math.max(1e-12, ...lrs.filter(x => x != null));
  const scaledLr = lrs.map(v => v != null ? (v / maxLr) * maxTps * 0.95 : null);

  if (algo === 'mopd') {
    const t1s = pts.map(p => p.dom_t1);
    const t2s = pts.map(p => p.dom_t2);
    const t3s = pts.map(p => p.dom_t3);
    const jsds = pts.map(p => p.rev_kl);
    const ents = pts.map(p => p.ent);
    const lt1 = t1s.filter(x => x != null).slice(-1)[0];
    const lt2 = t2s.filter(x => x != null).slice(-1)[0];
    const lt3 = t3s.filter(x => x != null).slice(-1)[0];
    document.getElementById('tm-loss-lbl').textContent = 'MOPD Distill Loss (FKL + JSD)';
    document.getElementById('tm-ban-lbl').textContent = 'Per-Teacher Domain FKL (T1 / T2 / T3)';
    document.getElementById('tm-kl-lbl').textContent = 'Distill JSD & Policy Entropy';
    document.getElementById('tm-tps-lbl').textContent = 'Throughput (tok/s) & LR';
    document.getElementById('tm-loss-val').textContent = fLast(losses, 4);
    document.getElementById('tm-ban-val').textContent =
      `T1=${lt1 != null ? lt1.toFixed(3) : '-'} · T2=${lt2 != null ? lt2.toFixed(3) : '-'} · T3=${lt3 != null ? lt3.toFixed(3) : '-'}`;
    document.getElementById('tm-kl-val').textContent = `jsd ${fLast(jsds, 4)}`;
    document.getElementById('tm-tps-val').textContent =
      `${fLast(tps, 0)} tok/s${lastLr != null ? ` | lr ${lastLr.toExponential(1)}` : ''}`;
    legLoss.innerHTML = '<span><i style="background:var(--accent)"></i>Total MOPD Loss (EMA)</span>';
    legBan.innerHTML = '<span><i style="background:var(--accent)"></i>T1 Short</span><span><i style="background:var(--warn)"></i>T2 Long</span><span><i style="background:var(--ok)"></i>T3 Stock (dashed)</span>';
    legKl.innerHTML = '<span><i style="background:var(--ok)"></i>JSD (EMA)</span><span><i style="background:var(--muted)"></i>Entropy (dashed)</span>';
    legTps.innerHTML = '<span><i style="background:var(--accent)"></i>tok/s</span><span><i style="background:var(--muted)"></i>LR schedule</span>';
    renderMiniChart('tm-loss-svg', [
      {vals: losses, color: 'rgba(37,99,235,0.35)', width: 1.3},
      {vals: ema(losses), color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(3)});
    renderMiniChart('tm-ban-svg', [
      {vals: ema(t1s), color: 'var(--accent)', width: 2.1},
      {vals: ema(t2s), color: 'var(--warn)', width: 2.1},
      {vals: ema(t3s), color: 'var(--ok)', width: 1.8, dash: '4,2'},
    ], {zeroMin: true, fmt: v => v.toFixed(3)});
    renderMiniChart('tm-kl-svg', [
      {vals: ents, color: 'var(--muted)', width: 1.3, dash: '3,2'},
      {vals: jsds, color: 'rgba(22,163,74,0.35)', width: 1.2},
      {vals: ema(jsds), color: 'var(--ok)', width: 2.1, fill: 'rgba(22,163,74,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(3)});
    renderMiniChart('tm-tps-svg', [
      {vals: scaledLr, color: 'var(--muted)', width: 1.3, dash: '4,3'},
      {vals: tps, color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(0)});
  } else if (algo === 'oapl') {
    const deltas = pts.map(p => p.delta_abs);
    const kls = pts.map(p => p.kl);
    const ents = pts.map(p => p.ent);
    const gnorms = pts.map(p => p.gnorm);
    document.getElementById('tm-loss-lbl').textContent = 'OAPL Squared Advantage Loss';
    document.getElementById('tm-ban-lbl').textContent = 'Policy Shift |d logp| & KL (k3)';
    document.getElementById('tm-kl-lbl').textContent = 'Token Entropy & Grad Norm';
    document.getElementById('tm-tps-lbl').textContent = 'Throughput (tok/s) & LR';
    document.getElementById('tm-loss-val').textContent = fLast(losses, 4);
    document.getElementById('tm-ban-val').textContent = `|d| ${fLast(deltas, 4)}`;
    document.getElementById('tm-kl-val').textContent = `ent ${fLast(ents, 3)}`;
    document.getElementById('tm-tps-val').textContent =
      `${fLast(tps, 0)} tok/s${lastLr != null ? ` | lr ${lastLr.toExponential(1)}` : ''}`;
    legLoss.innerHTML = '<span><i style="background:var(--accent)"></i>OAPL Loss (EMA)</span>';
    legBan.innerHTML = '<span><i style="background:var(--warn)"></i>|Δ logp|</span><span><i style="background:var(--crit)"></i>KL k3 (dashed)</span>';
    legKl.innerHTML = '<span><i style="background:var(--ok)"></i>Entropy</span><span><i style="background:var(--muted)"></i>Grad Norm (dashed)</span>';
    legTps.innerHTML = '<span><i style="background:var(--accent)"></i>tok/s</span><span><i style="background:var(--muted)"></i>LR schedule</span>';
    renderMiniChart('tm-loss-svg', [
      {vals: losses, color: 'rgba(37,99,235,0.35)', width: 1.3},
      {vals: ema(losses), color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(3)});
    renderMiniChart('tm-ban-svg', [
      {vals: kls, color: 'var(--crit)', width: 1.5, dash: '3,2'},
      {vals: deltas, color: 'rgba(217,119,6,0.38)', width: 1.2},
      {vals: ema(deltas), color: 'var(--warn)', width: 2.1, fill: 'rgba(217,119,6,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(4)});
    renderMiniChart('tm-kl-svg', [
      {vals: gnorms, color: 'var(--muted)', width: 1.3, dash: '3,2'},
      {vals: ents, color: 'rgba(22,163,74,0.35)', width: 1.2},
      {vals: ema(ents), color: 'var(--ok)', width: 2.1, fill: 'rgba(22,163,74,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(3)});
    renderMiniChart('tm-tps-svg', [
      {vals: scaledLr, color: 'var(--muted)', width: 1.3, dash: '4,3'},
      {vals: tps, color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(0)});
  } else {
    const bans = pts.map(p => p.ban);
    const words = pts.map(p => p.words);
    const klOnly = pts.map(p => p.kl_only);
    const kls = pts.map(p => p.kl);
    const hasBan = bans.some(x => x != null);
    document.getElementById('tm-loss-lbl').textContent = 'Specialist SFT Loss (CE)';
    document.getElementById('tm-ban-lbl').textContent = hasBan ? 'Script-Ban (ban / words)' : 'Preserve Anchor (kl_only)';
    document.getElementById('tm-kl-lbl').textContent = 'Selective Forward-KL (vs stock)';
    document.getElementById('tm-tps-lbl').textContent = 'Throughput (tok/s) & LR';
    document.getElementById('tm-loss-val').textContent = fLast(losses, 4);
    document.getElementById('tm-ban-val').textContent = hasBan ? `ban ${fLast(bans, 3)}` : `kl_only ${fLast(klOnly, 4)}`;
    document.getElementById('tm-kl-val').textContent = fLast(kls, 4);
    document.getElementById('tm-tps-val').textContent =
      `${fLast(tps, 0)} tok/s${lastLr != null ? ` | lr ${lastLr.toExponential(1)}` : ''}`;
    legLoss.innerHTML = '<span><i style="background:var(--accent)"></i>CE Loss (EMA)</span>';
    legBan.innerHTML = hasBan
      ? '<span><i style="background:var(--warn)"></i>Script-Ban</span><span><i style="background:var(--crit)"></i>EN Words (dashed)</span>'
      : '<span><i style="background:var(--warn)"></i>kl_only Preserve (ban=0)</span>';
    legKl.innerHTML = '<span><i style="background:var(--ok)"></i>Forward-KL vs Stock</span>';
    legTps.innerHTML = '<span><i style="background:var(--accent)"></i>tok/s</span><span><i style="background:var(--muted)"></i>LR schedule</span>';
    renderMiniChart('tm-loss-svg', [
      {vals: losses, color: 'rgba(37,99,235,0.35)', width: 1.3},
      {vals: ema(losses), color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(2)});
    if (hasBan) {
      renderMiniChart('tm-ban-svg', [
        {vals: words, color: 'var(--crit)', width: 1.4, dash: '3,2'},
        {vals: bans, color: 'rgba(217,119,6,0.38)', width: 1.2},
        {vals: ema(bans), color: 'var(--warn)', width: 2.1, fill: 'rgba(217,119,6,0.10)'},
      ], {zeroMin: true, fmt: v => v.toFixed(2)});
    } else {
      renderMiniChart('tm-ban-svg', [
        {vals: klOnly, color: 'rgba(217,119,6,0.38)', width: 1.2},
        {vals: ema(klOnly), color: 'var(--warn)', width: 2.1, fill: 'rgba(217,119,6,0.10)'},
      ], {zeroMin: true, fmt: v => v.toFixed(3)});
    }
    renderMiniChart('tm-kl-svg', [
      {vals: kls, color: 'rgba(22,163,74,0.35)', width: 1.2},
      {vals: ema(kls), color: 'var(--ok)', width: 2.1, fill: 'rgba(22,163,74,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(2)});
    renderMiniChart('tm-tps-svg', [
      {vals: scaledLr, color: 'var(--muted)', width: 1.3, dash: '4,3'},
      {vals: tps, color: 'var(--accent)', width: 2.2, fill: 'rgba(37,99,235,0.10)'},
    ], {zeroMin: true, fmt: v => v.toFixed(0)});
  }
  renderEval();
}

let selectedRun = new URLSearchParams(window.location.search).get('run') || 'auto';
let selectedPipeline = new URLSearchParams(window.location.search).get('pipeline') || '';
const runSel = document.getElementById('run-select');
runSel.onchange = () => selectRun(runSel.value || 'auto', false);
document.getElementById('back-live-btn').onclick = () => selectRun('auto', false);

async function refresh() {
  try {
    const q = selectedRun && selectedRun !== 'auto' ? `?run=${encodeURIComponent(selectedRun)}` : '';
    const res = await fetch('/api/status' + q);
    const d = await res.json();
    const avail = d.available_runs || [];
    const liveLbl = d.live_run ? `Auto (Live: ${d.live_run})` : 'Auto (Latest)';
    const optsHtml = `<option value="auto">${esc(liveLbl)}</option>` + avail.map(r => {
      const st = r.steps != null && r.total_steps ? `${r.steps}/${r.total_steps}` : r.state;
      return `<option value="${esc(r.run_name)}">${esc(r.run_name)} [${esc(r.mode)} · ${esc(st)}]</option>`;
    }).join('');
    if (runSel.innerHTML !== optsHtml) {
      runSel.innerHTML = optsHtml;
      runSel.value = selectedRun;
    }
    const hb = document.getElementById('hist-banner');
    if (d.viewing_history) {
      hb.style.display = 'block';
      document.getElementById('hist-banner-txt').textContent =
        `Viewing historical round: ${d.selected_run} (Live active round: ${d.live_run || 'idle'} — live GPU cards below remain real-time)`;
    } else {
      hb.style.display = 'none';
    }
    const e = d.energy;
    document.getElementById('hdr-meta').textContent =
      `${d.topology.name} | Updated ${d.local_time} | Metered ${e.metered_hours.toFixed(2)}h (${e.sample_count} samples)`;
    const mp = document.getElementById('meter-pill');
    mp.textContent = e.meter_active ? `METER ON (PID ${e.meter_pid})` : 'METER ATTACHED';
    mp.className = 'pill ' + (e.meter_active ? 'on' : '');

    document.getElementById('live-w').textContent = `${e.live_cluster_w.toFixed(1)} W`;
    document.getElementById('pwr-sub').textContent = `Avg ${e.avg_power_w.toFixed(1)} W | Peak ${e.peak_power_w.toFixed(1)} W`;

    document.getElementById('cum-kwh').textContent = `${e.total_kwh.toFixed(4)} kWh`;
    let cumSub = `${e.total_wh.toFixed(1)} Wh total | Today ${e.today_wh.toFixed(1)} Wh | Session ${e.session_wh.toFixed(1)} Wh`;
    if (e.kwh_rate > 0) cumSub += ` | ~${Math.round(e.total_kwh * e.kwh_rate).toLocaleString()} ${e.currency}`;
    if (e.inferred_active_wh >= 1) cumSub += ` (+${e.inferred_active_wh.toFixed(0)} Wh pre-attach active run)`;
    document.getElementById('cum-sub').textContent = cumSub;

    const byNode = Object.entries(e.by_node_wh || {}).map(([k, v]) => `${k}: ${v.toFixed(1)} Wh`).join('  |  ');
    document.getElementById('node-wh-sub').textContent = byNode ? `Cumulative by node -- ${byNode}` : '';

    const planMs = d.schedule.plan_makespan_min ?? d.schedule.makespan_min;
    const liveMs = d.schedule.makespan_min;
    const driftMs = d.schedule.drift_min ?? (liveMs - planMs);
    document.getElementById('ms-val').textContent = `${(liveMs / 60).toFixed(2)} h`;
    const driftTxt = Math.abs(driftMs) >= 0.5 ? ` | Drift ${driftMs >= 0 ? '+' : ''}${driftMs.toFixed(1)}m vs initial plan ${(planMs/60).toFixed(2)}h` : ' | On initial plan';
    document.getElementById('ms-sub').textContent =
      `Run: ${d.schedule.run_name} (${d.schedule.status}) | ${liveMs.toFixed(1)}m${driftTxt} | Rebalances: ${d.schedule.rebalance_events.length}`;

    renderChart(d.power_series);
    renderMultiTeacher(d.multi_teacher, (d.train_metrics && d.train_metrics.run_name) || '');
    renderTrainMetrics(d.train_metrics);
    const epStrip = document.getElementById('eval-prog-strip');
    const ep = d.eval_progress || {};
    const slotById = Object.fromEntries((d.schedule.slots || []).map(s => [s.task_id, s]));
    const epKeys = Object.keys(ep);
    epStrip.innerHTML = epKeys.length
      ? '<span class="sub" style="margin-right:4px;">Eval Suites:</span>' + epKeys.map(k => {
          const v = ep[k];
          const sl = slotById[k];
          if (sl && sl.status === 'failed') {
            return `<span class="pill off">${esc(k)}: FAILED (${esc(v.detail || (v.progress_pct + '%'))})</span>`;
          }
          const cls = v.status === 'done' ? 'on' : (v.status === 'running' ? 'crit' : '');
          return `<span class="pill ${cls}">${esc(k)}: ${esc(v.detail || (v.progress_pct + '%'))}</span>`;
        }).join('')
      : '';

    const pipeStrip = document.getElementById('mopd-pipe-strip');
    const mp2 = d.mopd_pipeline || {};
    if (mp2.pipeline_run) {
      const pills = [
        `<span class="pill ${mp2.t1_done ? 'on' : ''}">T1 ${mp2.t1_done ? 'DONE' : '...'}</span>`,
        `<span class="pill ${mp2.t2_done ? 'on' : ''}">T2 ${mp2.t2_done ? 'DONE' : '...'}</span>`,
      ];
      if (mp2.prompts_mopd) {
        pills.push(`<span class="pill ${mp2.rollouts_mopd_r1 >= mp2.prompts_mopd ? 'on' : 'crit'}">MOPD R1 Roll: ${mp2.rollouts_mopd_r1}/${mp2.prompts_mopd}</span>`);
      }
      pills.push(`<span class="pill ${mp2.mopd_r1_done ? 'on' : ''}">MOPD R1 ${mp2.mopd_r1_done ? 'DONE' : '...'}</span>`);
      if (mp2.rollouts_mopd_r2) {
        pills.push(`<span class="pill ${mp2.rollouts_mopd_r2 >= mp2.prompts_mopd ? 'on' : 'crit'}">MOPD R2 Roll: ${mp2.rollouts_mopd_r2}/${mp2.prompts_mopd}</span>`);
      }
      pills.push(`<span class="pill ${mp2.mopd_r2_done ? 'on' : ''}">MOPD R2 ${mp2.mopd_r2_done ? 'DONE' : '...'}</span>`);
      if (mp2.prompts_oapl) {
        pills.push(`<span class="pill ${mp2.rollouts_oapl >= mp2.prompts_oapl ? 'on' : 'crit'}">OAPL Roll: ${mp2.rollouts_oapl}/${mp2.prompts_oapl} (ct ${mp2.oapl_contrast})</span>`);
      }
      pills.push(`<span class="pill ${mp2.oapl_done ? 'on' : ''}">OAPL ${mp2.oapl_done ? 'DONE' : '...'}</span>`);
      pipeStrip.innerHTML = `<span class="sub" style="margin-right:4px;">3-Stage MOPD Pipeline (${esc(mp2.pipeline_run)}):</span>` + pills.join('');
    } else {
      pipeStrip.innerHTML = '';
    }

    const ng = document.getElementById('nodes-grid');
    ng.innerHTML = d.telemetries.map(t => {
      if (!t.online) {
        return `<div class="card"><h2>${esc(t.node_id)} <span class="pill off">OFFLINE</span></h2><div class="sub">${esc(t.label)}<br>${esc(t.error)}</div></div>`;
      }
      const util = t.gpu_util_pct ?? 0;
      const memU = (t.mem_used_mib ?? 0) / 1024;
      const memT = Math.max(0.1, (t.mem_total_mib ?? 1) / 1024);
      const memPct = 100 * memU / memT;
      const pwr = t.power_w ?? 0;
      const plim = Math.max(1, t.power_limit_w ?? 300);
      const svcHtml = t.active_service
        ? `<div class="sub" style="margin-top:8px;">Active Service: <span class="pill crit">${esc(t.active_service)}</span></div>`
        : '';
      const activeEvalSlot = (d.schedule.slots || []).find(
        s => s.node_id === t.node_id && s.status === 'running' && s.role !== 'train'
      );
      let taskHtml = '';
      if (activeEvalSlot) {
        const epInfo = ep[activeEvalSlot.task_id] || {};
        const epPct = activeEvalSlot.progress_pct ?? 0;
        const epPace = activeEvalSlot.live_delta_min ?? 0;
        const paceCls = epPace > 0.5 ? 'off' : 'crit';
        const paceLbl = Math.abs(epPace) >= 0.5 ? ` (${epPace >= 0 ? '+' : ''}${epPace.toFixed(0)}m vs plan)` : '';
        const barCls = epPace > 0.5 ? 'warn' : 'ok';
        const segs = activeEvalSlot.segments || [];
        const migNote = segs.length > 1 ? ` · resumed from ${segs[0].node_id}` : '';
        taskHtml = `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);">
          <div style="font-size:0.82rem;font-weight:600;display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span>Task: <code>${esc(activeEvalSlot.task_id)}</code> (${epPct.toFixed(1)}%${esc(migNote)})</span>
            <span class="pill ${paceCls}">RUNNING${esc(paceLbl)}</span>
          </div>
          <div class="bar ${barCls}"><span style="width:${epPct.toFixed(1)}%"></span></div>
          <div class="sub mono">${esc(epInfo.detail || activeEvalSlot.name)}</div>
        </div>`;
      }
      let trainHtml = '';
      if (t.active_train_run) {
        const stLbl = (t.active_train_state || 'running').toUpperCase();
        if (stLbl === 'COMPLETED') {
          const dispStep = t.active_train_total ?? t.active_train_step ?? '-';
          trainHtml = `<div class="sub mono" style="margin-top:8px;padding-top:8px;border-top:1px solid var(--border);">
            Last train: <code>${esc(t.active_train_run)}</code> <span class="pill on">DONE</span> (${dispStep}/${dispStep} | loss=${t.active_train_loss ?? '-'} | ${t.active_train_tok_s ?? '-'} tok/s)
          </div>`;
        } else {
          const stCls = stLbl === 'PAUSED' ? 'off' : 'crit';
          const stNote = stLbl === 'PAUSED'
            ? `PAUSED ${t.active_train_age_min != null ? t.active_train_age_min.toFixed(0)+'m ago' : ''} (no active PID)`
            : (stLbl === 'RUNNING' && t.active_train_pid ? `RUNNING (PID ${t.active_train_pid})` : stLbl);
          if (t.active_train_step != null && t.active_train_total) {
            const tp = 100 * t.active_train_step / t.active_train_total;
            const barCls = stLbl === 'PAUSED' ? 'warn' : 'ok';
            const etaTxt = stLbl === 'PAUSED'
              ? 'PAUSED / STOPPED'
              : (t.active_train_eta_min != null ? `ETA ${(t.active_train_eta_min/60).toFixed(1)}h` : '-');
            trainHtml = `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);">
              <div style="font-size:0.82rem;font-weight:600;display:flex;justify-content:space-between;align-items:center;">
                <span>Train: <code>${esc(t.active_train_run)}</code> (${t.active_train_step}/${t.active_train_total}, ${tp.toFixed(1)}%)</span>
                <span class="pill ${stCls}">${esc(stNote)}</span>
              </div>
              <div class="bar ${barCls}"><span style="width:${tp.toFixed(1)}%"></span></div>
              <div class="sub mono">loss=${t.active_train_loss ?? '-'} | kl=${t.active_train_kl ?? '-'} | ${t.active_train_tok_s ?? '-'} tok/s | ${etaTxt}</div>
            </div>`;
          } else {
            trainHtml = `<div class="sub" style="margin-top:8px;">Train: <code>${esc(t.active_train_run)}</code> <span class="pill ${stCls}">${esc(stNote)}</span></div>`;
          }
        }
      }
      return `<div class="card">
        <h2>${esc(t.node_id)} <span class="pill on">ONLINE</span></h2>
        <div class="sub">${esc(t.gpu_name || t.label)} | Temp ${t.temp_c != null ? t.temp_c.toFixed(0)+'C' : 'n/a'} | <b>${pwr.toFixed(1)}W</b> / ${plim.toFixed(0)}W</div>
        <div class="sub" style="margin-top:8px;">GPU Util: ${util.toFixed(1)}%</div>
        <div class="bar"><span style="width:${util.toFixed(1)}%"></span></div>
        <div class="sub">Memory: ${memU.toFixed(1)} / ${memT.toFixed(1)} GiB (${memPct.toFixed(0)}%)</div>
        <div class="bar warn"><span style="width:${memPct.toFixed(1)}%"></span></div>
        ${svcHtml}
        ${taskHtml}
        ${trainHtml}
      </div>`;
    }).join('');

    const activeIds = d.nodes_cfg.filter(n => n.enabled !== false).map(n => n.id);
    const segNodeIds = d.schedule.slots.flatMap(s => (s.segments && s.segments.length ? s.segments.map(g => g.node_id) : [s.node_id]));
    const extraIds = [...new Set(segNodeIds.filter(id => !activeIds.includes(id)))].sort();
    const allNodeIds = [...activeIds, ...extraIds];
    // Align single-lane PLAN boxes honestly: when a locked (done/running) task finishes or projects earlier than its
    // launch baseline, CLIP its visual right edge at the next task's start instead of shoving calibrated pending bars
    // far to the right (the green `Saved early` strip below already visualizes the saved slack).
    const packedPlansByNode = {};
    let maxPackedPlanEnd = 1;
    allNodeIds.forEach(nid => {
      const nodeCfg = d.nodes_cfg.find(n => n.id === nid);
      const singleLane = !nodeCfg || (nodeCfg.max_concurrent ?? 1) <= 1;
      const pNsSorted = d.schedule.slots
        .filter(s => (s.planned_node_id || s.node_id) === nid)
        .sort((a, b) => {
          const ap = a.planned_start_min ?? a.start_min;
          const bp = b.planned_start_min ?? b.start_min;
          if (Math.abs(ap - bp) > 0.01) return ap - bp;
          const aPend = a.status === 'pending' ? 1 : 0;
          const bPend = b.status === 'pending' ? 1 : 0;
          if (aPend !== bPend) return aPend - bPend;
          return a.start_min - b.start_min;
        });
      const items = pNsSorted.map(s => {
        const ps = s.planned_start_min ?? s.start_min;
        const origPe = s.planned_end_min ?? s.end_min;
        const pDur = Math.max(0.5, origPe - ps);
        return {slot: s, ps, visPe: origPe, origPe, pDur, clipped: false};
      });
      if (singleLane) {
        for (let i = 0; i < items.length; i++) {
          const cur = items[i];
          const nxt = items[i + 1];
          if (nxt && cur.visPe > nxt.ps + 0.01) {
            if (cur.slot.status !== 'pending') {
              cur.visPe = Math.max(cur.ps, nxt.ps);
              cur.clipped = true;
            } else {
              nxt.ps = cur.visPe;
              nxt.visPe = nxt.ps + nxt.pDur;
            }
          }
          if (cur.visPe > maxPackedPlanEnd) maxPackedPlanEnd = cur.visPe;
        }
      } else {
        items.forEach(it => { if (it.visPe > maxPackedPlanEnd) maxPackedPlanEnd = it.visPe; });
      }
      packedPlansByNode[nid] = items;
    });
    const maxSlotEnd = d.schedule.slots.reduce((m, s) => {
      const pe = s.status === 'pending' ? (s.planned_end_min ?? s.end_min) : s.end_min;
      const se = (s.segments && s.segments.length) ? Math.max(...s.segments.map(g => g.end_min)) : s.end_min;
      return Math.max(m, pe, se);
    }, 1);
    const span = Math.max(1, liveMs, planMs, maxSlotEnd, maxPackedPlanEnd) * 1.03;
    const zoomMode = window._ganttZoom || localStorage.getItem('refinedml_gantt_zoom') || '1x';
    window._ganttZoom = zoomMode;
    document.querySelectorAll('.gantt-zoom button[data-zoom]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.zoom === zoomMode);
    });
    const basePpm = span <= 120 ? 18 : (span <= 240 ? 11 : 7.5);
    const trackPx = zoomMode === 'fit'
      ? 0
      : (zoomMode === '2x'
          ? Math.max(2600, Math.min(6400, Math.round(span * basePpm * 1.9)))
          : Math.max(1500, Math.min(3600, Math.round(span * basePpm))));
    const canvasStyle = trackPx > 0 ? `width:${trackPx + 146}px;` : 'width:100%;';
    const effPx = trackPx > 0 ? trackPx : Math.max(600, (document.getElementById('gantt-scroll')?.clientWidth || 800) - 150);
    const stepCandidates = [2, 5, 10, 15, 20, 30, 60];
    const tickStep = stepCandidates.find(st => (st / span) * effPx >= 85) || 60;
    const ticks = [];
    for (let t = 0; t <= span; t += tickStep) ticks.push(t);
    const axisTicks = ticks.map(t => `<div class="gantt-tick mono" style="left:${((t / span) * 100).toFixed(2)}%;">${t}m</div>`).join('');
    const gridLines = ticks.map(t => `<div class="gantt-gridline" style="left:${((t / span) * 100).toFixed(2)}%;"></div>`).join('');

    const nowMin = d.schedule.live_now_min;
    const nowLine = nowMin != null && nowMin > 0
      ? `<div class="gantt-now" style="left:${Math.min(99.6, (nowMin / span) * 100).toFixed(2)}%;" title="NOW: ${nowMin.toFixed(1)}m"></div>`
      : '';
    const planEndLine = Math.abs(liveMs - planMs) > 1.0
      ? `<div class="gantt-plan-end${liveMs < planMs ? ' early' : ''}" style="left:${Math.min(99.2, (planMs / span) * 100).toFixed(2)}%;" title="Launch plan makespan: ${planMs.toFixed(1)}m (live ${liveMs.toFixed(1)}m, ${(liveMs - planMs) >= 0 ? '+' : ''}${(liveMs - planMs).toFixed(1)}m)"></div>`
      : '';
    const ganttScroll = document.getElementById('gantt-scroll');
    const prevScroll = ganttScroll ? ganttScroll.scrollLeft : 0;
    const rowsHtml = allNodeIds.map(nid => {
      // Expand each slot into its per-node execution segments so migrated tasks show truthfully across lanes!
      const laneItems = d.schedule.slots.flatMap(s => {
        const segs = (s.segments && s.segments.length)
          ? s.segments.map((g, idx) => ({slot: s, seg: g, segIdx: idx, segCount: s.segments.length}))
          : [{slot: s, seg: {node_id: s.node_id, start_min: s.start_min, end_min: s.end_min, status: s.status, progress_pct: s.progress_pct, detail: ''}, segIdx: 0, segCount: 1}];
        return segs.filter(x => x.seg.node_id === nid);
      });
      const busy = laneItems.reduce((a, x) => a + (x.seg.end_min - x.seg.start_min), 0);
      const planItems = packedPlansByNode[nid] || [];
      const planGhosts = planItems.map(({slot: s, ps, visPe, origPe, pDur, clipped}, idx) => {
        const left = (ps / span) * 100;
        const wPct = Math.min(Math.max(0, ((visPe - ps) / span) * 100), Math.max(0, 100 - left));
        if (clipped && wPct < 0.15) return '';
        const isPending = s.status === 'pending';
        const nxt = planItems[idx + 1];
        const sameLaneLiveEnd = (!isPending && (!s.segments || !s.segments.length) && s.node_id === nid) ? s.end_min : null;
        const ovEnd = (!clipped && sameLaneLiveEnd != null && sameLaneLiveEnd > visPe + 0.25)
          ? (nxt ? Math.min(sameLaneLiveEnd, nxt.ps) : sameLaneLiveEnd)
          : null;
        const hasOv = ovEnd != null && ovEnd > visPe + 0.2;
        const pCls = isPending
          ? 'gantt-plan replan'
          : (clipped ? 'gantt-plan clipped' : (hasOv ? 'gantt-plan has-ov' : 'gantt-plan'));
        const pKind = isPending ? 'Calibrated plan' : 'Locked plan';
        const wStyle = hasOv
          ? `max(4px, ${wPct.toFixed(3)}%)`
          : (clipped ? `calc(${wPct.toFixed(3)}% - 2px)` : `max(6px, calc(${wPct.toFixed(3)}% - 2px))`);
        const clipNote = clipped ? ` · ahead of plan (-${(origPe - visPe).toFixed(1)}m, clipped at ${visPe.toFixed(1)}m)` : '';
        const ovNote = hasOv ? ` · overrun +${(sameLaneLiveEnd - origPe).toFixed(1)}m (live ends ${sameLaneLiveEnd.toFixed(1)}m)` : '';
        let ovHtml = '';
        if (hasOv) {
          const ovLeft = (visPe / span) * 100;
          const ovW = Math.min(Math.max(0, ((ovEnd - visPe) / span) * 100), Math.max(0, 100 - ovLeft));
          if (ovW > 0.12) {
            ovHtml = `<div class="gantt-plan-ov" style="left:${ovLeft.toFixed(3)}%;width:calc(${ovW.toFixed(3)}% - 2px);" title="${esc(s.task_id)} overrun +${(sameLaneLiveEnd - origPe).toFixed(1)}m (${origPe.toFixed(1)}->${sameLaneLiveEnd.toFixed(1)}m)"></div>`;
          }
        }
        return `<div class="${pCls}" style="left:${left.toFixed(3)}%;width:${wStyle};" title="${pKind} ${esc(s.task_id)}: ${ps.toFixed(1)}->${origPe.toFixed(1)}m (${pDur.toFixed(1)}m)${clipNote}${ovNote}"><span class="plbl">${esc(s.task_id)}</span></div>${ovHtml}`;
      }).join('');
      const bars = laneItems.map(({slot: s, seg, segIdx, segCount}) => {
        const left = (seg.start_min / span) * 100;
        const rawW = Math.min(((seg.end_min - seg.start_min) / span) * 100, Math.max(0, 100 - left));
        const cls = seg.status === 'pending' && s.on_critical_path ? 'crit' : seg.status;
        const segDur = Math.max(0.5, seg.end_min - seg.start_min);
        const pct = seg.progress_pct ?? (seg.status === 'done' ? 100 : 0);
        // On a time-axis Gantt chart, a running bar's green elapsed fill must end exactly at the red NOW cursor.
        const barPct = (seg.status === 'running' && nowMin != null && segIdx === segCount - 1)
          ? Math.max(0, Math.min(100, ((nowMin - seg.start_min) / segDur) * 100))
          : pct;
        const progDiv = (seg.status === 'running' || seg.status === 'paused') && barPct > 0 ? `<div class="prog" style="width:${barPct.toFixed(1)}%;"></div>` : '';
        const ps = s.planned_start_min ?? s.start_min;
        const pe = s.planned_end_min ?? s.end_min;
        const planDur = Math.max(0.5, pe - ps);
        const liveDur = Math.max(0.5, s.end_min - s.start_min);
        const ownPlanEnd = s.start_min + planDur;
        const sameN = segCount === 1 && (s.planned_node_id || s.node_id) === nid;
        // Render own-step overrun hatch strictly INSIDE the bar underneath `.lbl` so it can never hide labels or overlap neighbors!
        let ovInside = '';
        let earlyCap = '';
        if (seg.status !== 'pending' && segIdx === segCount - 1 && liveDur > planDur + 0.5) {
          const ovStart = Math.max(seg.start_min, Math.min(seg.end_min, ownPlanEnd));
          const inLeft = ((ovStart - seg.start_min) / segDur) * 100;
          const inW = Math.max(0, ((seg.end_min - ovStart) / segDur) * 100);
          if (inW > 0.5) {
            ovInside = `<div class="ov-cap" style="left:${inLeft.toFixed(1)}%;width:${inW.toFixed(1)}%;"></div>`;
          }
        } else if (seg.status !== 'pending' && sameN && liveDur + 0.5 < planDur) {
          const svLeft = (s.end_min / span) * 100;
          const svW = Math.min(((ownPlanEnd - s.end_min) / span) * 100, Math.max(0, 100 - svLeft));
          if (svW > 0.3) {
            earlyCap = `<div class="gantt-early" style="left:${svLeft.toFixed(3)}%;width:calc(${svW.toFixed(3)}% - 2px);" title="Step faster than plan -${(planDur - liveDur).toFixed(1)}m (${liveDur.toFixed(1)}m vs ${planDur.toFixed(1)}m)"></div>`;
          }
        }
        const segTag = segCount > 1
          ? (segIdx === 0 ? ` [${segIdx+1}/${segCount} -> ${s.segments[1].node_id}]` : ` [${segIdx+1}/${segCount} <- ${s.segments[0].node_id}]`)
          : '';
        const durTag = segDur >= 3 ? ` (${segDur.toFixed(0)}m)` : '';
        const tip = `${esc(s.task_id)}${esc(segTag)} (${seg.status}, ${pct.toFixed(1)}%) | Slice: ${seg.start_min.toFixed(1)}->${seg.end_min.toFixed(1)}m (${segDur.toFixed(1)}m) | Total: ${liveDur.toFixed(1)}m vs plan ${planDur.toFixed(1)}m${seg.detail ? ' | ' + esc(seg.detail) : ''}`;
        return `<div class="gantt-slot ${cls}" style="left:${left.toFixed(3)}%;width:max(8px, calc(${rawW.toFixed(3)}% - 2px));" title="${tip}">${progDiv}${ovInside}<span class="lbl">${esc(s.task_id)}${esc(segTag)}${esc(durTag)}</span></div>${earlyCap}`;
      }).join('');
      const lbl = extraIds.includes(nid) ? `${nid}*` : nid;
      return `<div class="gantt-row">
        <div class="gantt-hdr">
          <div class="gantt-hdr-id"><div class="mono gantt-node">${esc(lbl)}</div><div class="mono gantt-busy">${busy.toFixed(0)}m</div></div>
          <div class="gantt-subtags mono"><span class="st-plan">Plan</span><span class="st-live">Live</span></div>
        </div>
        <div class="gantt-lanes">
          ${gridLines}
          <div class="gantt-sub plan">${planGhosts}</div>
          <div class="gantt-sub live">${bars}</div>
          ${planEndLine}${nowLine}
        </div>
      </div>`;
    }).join('');
    document.getElementById('gantt-box').innerHTML = `<div class="gantt-canvas" style="${canvasStyle}">
      <div class="gantt-axis-row">
        <div class="gantt-axis-corner mono"><span>Node</span><span>${span.toFixed(0)}m</span></div>
        <div class="gantt-axis">${axisTicks}${planEndLine}${nowLine}</div>
      </div>
      ${rowsHtml}
    </div>`;
    if (ganttScroll) {
      const focusKey = `${d.schedule.run_name || ''}:${zoomMode}`;
      if (nowMin != null && nowMin > 0 && trackPx > 0 && window._ganttFocusedKey !== focusKey) {
        const visTrack = Math.max(200, ganttScroll.clientWidth - 146);
        const nowPx = (nowMin / span) * trackPx;
        const maxSc = Math.max(0, ganttScroll.scrollWidth - ganttScroll.clientWidth);
        ganttScroll.scrollLeft = Math.max(0, Math.min(maxSc, Math.round(nowPx - visTrack * 0.62)));
        window._ganttFocusedKey = focusKey;
      } else {
        ganttScroll.scrollLeft = prevScroll;
      }
    }

    document.getElementById('tasks-body').innerHTML = d.schedule.slots.map(s => {
      const pct = s.progress_pct ?? (s.status === 'done' ? 100 : 0);
      const ps = s.planned_start_min ?? s.start_min;
      const pe = s.planned_end_min ?? s.end_min;
      const planDur = pe - ps;
      const liveDur = s.end_min - s.start_min;
      const notStarted = s.status === 'pending' || s.status === 'skipped' || s.status === 'failed';
      const dm = s.live_delta_min ?? (liveDur - planDur);
      const dStyle = notStarted ? 'color:var(--muted);' : (dm > 0.5 ? 'color:var(--bad);font-weight:600;' : (dm < -0.5 ? 'color:var(--ok);font-weight:600;' : 'color:var(--muted);'));
      const dStr = notStarted ? '&#8212;' : (Math.abs(dm) >= 0.5 ? `${dm >= 0 ? '+' : ''}${dm.toFixed(1)}m` : 'on-pace');
      const segs = s.segments || [];
      const nodeCol = segs.length > 1 ? segs.map(g => g.node_id).join(' -> ') : s.node_id;
      const segNote = segs.length > 1
        ? ` [${segs.map(g => `${g.node_id} ${(g.end_min - g.start_min).toFixed(0)}m`).join(' + ')}]`
        : '';
      return `<tr>
        <td class="mono">${esc(s.task_id)} ${s.on_critical_path ? '<span class="pill crit">CRIT</span>' : ''}</td>
        <td class="mono">${esc(nodeCol)}</td>
        <td>${s.status === 'failed' ? '<span class="pill off">failed</span>' : esc(s.status)}</td>
        <td class="mono">${pct.toFixed(pct >= 10 ? 0 : 1)}%</td>
        <td class="mono">${s.start_min.toFixed(1)} -> ${s.end_min.toFixed(1)} (${liveDur.toFixed(0)}m${esc(segNote)})</td>
        <td class="mono sub">${ps.toFixed(1)} -> ${pe.toFixed(1)} (${planDur.toFixed(0)}m${s.status === 'pending' ? ' cal' : ''})</td>
        <td class="mono" style="${dStyle}">${dStr}</td>
        <td>${esc(s.workload)}</td>
      </tr>`;
    }).join('');

    const rebals = d.schedule.rebalance_events || [];
    document.getElementById('rebal-box').innerHTML = rebals.length
      ? rebals.map(ev => `<div>Rebalance @ ${esc(ev.at_utc)}: <b>${esc(ev.trigger_task)}</b> (${ev.est_min}m -> ${ev.actual_min}m, ${ev.drift_pct >= 0 ? '+' : ''}${ev.drift_pct}%) | makespan ${ev.old_makespan_min}m -> ${ev.new_makespan_min}m | moved=${ev.migrations.length}</div>`).join('')
      : 'No rebalance events yet.';

    document.getElementById('hist-body').innerHTML = (d.history || []).map(h => `<tr>
      <td class="mono">${esc(h.at_utc)}</td>
      <td class="mono">${esc(h.task_id)}</td>
      <td class="mono">${esc(h.node_id)}</td>
      <td class="mono">${h.est_min.toFixed(1)}m</td>
      <td class="mono">${h.actual_min.toFixed(1)}m</td>
      <td class="mono">${h.drift_pct >= 0 ? '+' : ''}${h.drift_pct.toFixed(1)}%</td>
      <td class="mono">${h.exit_code}</td>
    </tr>`).join('') || '<tr><td colspan="7" class="sub">No completed history records yet.</td></tr>';
  } catch (err) {
    document.getElementById('hdr-meta').textContent = 'Refresh error: ' + err;
  }
}
document.querySelectorAll('.gantt-zoom button[data-zoom]').forEach(btn => {
  btn.addEventListener('click', () => {
    window._ganttZoom = btn.dataset.zoom;
    window._ganttFocusedKey = null;
    try { localStorage.setItem('refinedml_gantt_zoom', btn.dataset.zoom); } catch (_) {}
    refresh();
  });
});
document.getElementById('gantt-now-btn')?.addEventListener('click', () => {
  window._ganttFocusedKey = null;
  refresh();
});
refresh();
setInterval(refresh, __REFRESH_MS__);
</script>
</body>
</html>
"""


def run_web_dashboard(
    cfg: MultiNodeTopologyConfig,
    *,
    topology_path: Path | None = None,
    run_name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    interval_s: float = 5.0,
    record_energy: bool = True,
    kwh_rate: float = 0.0,
    currency: str = "KRW",
) -> None:
    """Serve live self-contained Web dashboard over HTTP (`GET /` and `GET /api/status`) with topology hot-reload."""
    from refinedml.scheduler import load_multi_topology

    meter = EnergyMeter()
    session_start = time.time()
    cache_lock = threading.Lock()
    last_mtime = topology_path.stat().st_mtime if topology_path and topology_path.is_file() else 0.0
    cache: dict[str, Any] = {"cfg": cfg, "mtime": last_mtime, "by_run": {}}
    html_bytes = _WEB_HTML.replace("__REFRESH_MS__", str(int(max(1.0, interval_s) * 1000))).encode("utf-8")

    def _get_snapshot(req_run: str | None = None) -> dict[str, Any]:
        eff_req = (req_run or "").strip() or (run_name or "")
        if eff_req.lower() in ("auto", "live"):
            eff_req = ""
        with cache_lock:
            now = time.time()
            if topology_path and topology_path.is_file():
                try:
                    mt = topology_path.stat().st_mtime
                    if mt != cache["mtime"]:
                        cache["cfg"] = load_multi_topology(topology_path)
                        cache["mtime"] = mt
                        cache["by_run"].clear()
                except Exception:
                    pass
            ent = cache["by_run"].get(eff_req)
            if ent is not None and now - float(ent["ts"]) < max(1.0, interval_s * 0.6):
                return ent["data"]
            data = collect_dashboard_snapshot(
                cache["cfg"],
                meter=meter,
                run_name=eff_req or None,
                record_energy=record_energy if not eff_req else False,
                session_start_ts=session_start,
                kwh_rate=kwh_rate,
                currency=currency,
            )
            cache["by_run"][eff_req] = {"ts": now, "data": data}
            return data

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if parsed.path == "/api/status":
                qs = urllib.parse.parse_qs(parsed.query)
                req_run = (qs.get("run") or [""])[0]
                try:
                    payload = json.dumps(_get_snapshot(req_run), ensure_ascii=False).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                except Exception as exc:
                    payload = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False).encode("utf-8")
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if parsed.path == "/api/peer":
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                    raw = self.rfile.read(max(0, min(length, 512_000)))
                    data = json.loads(raw.decode("utf-8"))
                    save_peer_state(data)
                    with cache_lock:
                        cache["by_run"].clear()
                    payload = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                except Exception as exc:
                    payload = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/meter":
                if meter_status() is not None:
                    stop_meter_daemon()
                    msg = "Background energy meter stopped"
                elif topology_path is not None:
                    pid = start_meter_daemon(topology_path, interval_s=10.0)
                    msg = f"Background energy meter started (PID {pid})"
                else:
                    msg = "No topology path for meter"
                with cache_lock:
                    cache["by_run"].clear()
                payload = json.dumps({"ok": True, "message": msg}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/rebalance":
                try:
                    msg = _trigger_live_probe_rebalance(cache["cfg"], run_name)
                    ok = True
                except Exception as exc:
                    msg = str(exc)
                    ok = False
                with cache_lock:
                    cache["by_run"].clear()
                payload = json.dumps({"ok": ok, "message": msg}).encode("utf-8")
                self.send_response(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/api/peer":
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                    raw = self.rfile.read(max(0, min(length, 512_000)))
                    data = json.loads(raw.decode("utf-8"))
                    save_peer_state(data)
                    with cache_lock:
                        cache["by_run"].clear()
                    payload = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                except Exception as exc:
                    payload = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    class _QuietThreadingHTTPServer(ThreadingHTTPServer):
        def handle_error(self, request: Any, client_address: Any) -> None:
            exc = sys.exc_info()[1]
            if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                return
            super().handle_error(request, client_address)

    server = _QuietThreadingHTTPServer((host, port), _Handler)
    typer.echo(f"[dashboard] Web UI listening at http://{host}:{port}/  (Ctrl+C to detach; jobs keep running)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("\n[dashboard] Web UI stopped cleanly.")
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# Standalone CLI entry (`refinedml-dashboard` and detached `meter-worker`)
# ---------------------------------------------------------------------------

cli_app = typer.Typer(add_completion=False, help="Live attachable cluster dashboard & continuous energy meter.")


@cli_app.command("watch")
def watch_cmd(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    run_name: Annotated[str | None, typer.Option("--run-name")] = None,
    interval: Annotated[float, typer.Option("--interval", min=1.0)] = 5.0,
    once: Annotated[bool, typer.Option("--once", help="Print a single snapshot and exit.")] = False,
    web: Annotated[bool, typer.Option("--web", help="Serve live web UI instead of terminal TUI.")] = False,
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8765,
    kwh_rate: Annotated[float | None, typer.Option("--kwh-rate", min=0.0)] = None,
    currency: Annotated[str | None, typer.Option("--currency")] = None,
    record_energy: Annotated[bool, typer.Option("--record-energy/--no-record-energy")] = True,
) -> None:
    """Attach live TUI or Web dashboard to observe cluster node status and cumulative power."""
    from refinedml.scheduler import load_multi_topology, resolve_topology_path

    s = get_settings()
    rate = s.energy_kwh_rate if kwh_rate is None else kwh_rate
    curr = s.energy_currency if currency is None else currency
    topo_path = resolve_topology_path(topology, run_name=run_name)
    cfg = load_multi_topology(topo_path)
    if web:
        run_web_dashboard(
            cfg,
            topology_path=topo_path,
            run_name=run_name,
            host=host,
            port=port,
            interval_s=interval,
            record_energy=record_energy,
            kwh_rate=rate,
            currency=curr,
        )
    else:
        run_tui_dashboard(
            cfg,
            topology_path=topo_path,
            run_name=run_name,
            interval_s=interval,
            once=once,
            record_energy=record_energy,
            kwh_rate=rate,
            currency=curr,
        )


@cli_app.command("meter-worker", hidden=True)
def meter_worker_cmd(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    interval: Annotated[float, typer.Option("--interval", min=2.0)] = 10.0,
) -> None:
    """Background worker loop launched by `refinedml-schedule meter start`."""
    from refinedml.scheduler import load_multi_topology, resolve_topology_path

    topo_path = resolve_topology_path(topology)
    cfg = load_multi_topology(topo_path)
    last_mtime = topo_path.stat().st_mtime if topo_path.is_file() else 0.0
    meter = EnergyMeter()
    while True:
        try:
            if topo_path.is_file():
                mt = topo_path.stat().st_mtime
                if mt != last_mtime:
                    cfg = load_multi_topology(topo_path)
                    last_mtime = mt
            tels = probe_all_nodes(cfg, timeout_s=min(5.0, interval))
            active_run = next((t.active_train_run for t in tels if t.active_train_run), "") or ""
            meter.record(tels, run_name=active_run)
        except Exception:
            pass
        time.sleep(max(2.0, interval))


def main() -> None:
    # Allow `refinedml-dashboard --once` or `refinedml-dashboard --web` without typing `watch`
    if len(sys.argv) == 1 or (
        len(sys.argv) > 1 and sys.argv[1].startswith("-") and sys.argv[1] not in ("-h", "--help")
    ):
        sys.argv.insert(1, "watch")
    cli_app()


if __name__ == "__main__":
    main()
