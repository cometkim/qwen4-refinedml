"""Standalone Basalt v2 server lifecycle helper (Typer + `RefinedMLSettings`)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import psutil
import typer

from refinedml.models.settings import RefinedMLSettings

PID_FILE = Path("runs/engines/basalt.pid")
LOG_FILE = Path("runs/engines/basalt.log")


class EngineAction(StrEnum):
    start = "start"
    ensure = "ensure"
    stop = "stop"
    status = "status"
    health = "health"


app = typer.Typer(
    add_completion=False, help="Standalone Basalt server manager (single-model teacher or multi-model router)."
)


def _health(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(body)
                return bool(data.get("loaded") is True), body
            except Exception:
                return ('"loaded": true' in body), body
    except Exception:
        pass
    try:
        with opener.open(url.rstrip("/") + "/v1/models", timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return ('"value": "loaded"' in body), body
    except Exception:
        return False, f"unreachable: {url}"


def _stop(pid_file: Path) -> int:
    if not pid_file.is_file():
        typer.echo(f"[basalt] No PID file at {pid_file}.")
        return 0
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        proc = psutil.Process(pid)
        cmd = " ".join(proc.cmdline())
        if "basalt" not in cmd.lower():
            typer.echo(
                f"[basalt] Refusing to kill PID {pid}: command does not look like basalt ({cmd[:120]})", err=True
            )
            return 1
        children = proc.children(recursive=True)
        for p in [*children, proc]:
            with contextlib.suppress(psutil.Error):
                p.terminate()
        _, alive = psutil.wait_procs([*children, proc], timeout=10)
        for p in alive:
            with contextlib.suppress(psutil.Error):
                p.kill()
        typer.echo(f"[basalt] Stopped PID {pid} cleanly.")
    except (ValueError, psutil.NoSuchProcess):
        typer.echo("[basalt] Process already exited.")
    finally:
        pid_file.unlink(missing_ok=True)
        pid_file.with_suffix(pid_file.suffix + ".cfgsha").unlink(missing_ok=True)
    return 0


@app.command()
def manage(
    action: Annotated[EngineAction, typer.Argument(help="Lifecycle action: start, stop, status, or health.")],
    config: Annotated[Path | None, typer.Option("--config", help="Basalt JSON config path.")] = None,
    basalt_bin: Annotated[str | None, typer.Option("--bin", help="Basalt executable.")] = None,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory for Basalt.")] = None,
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    timeout: Annotated[int, typer.Option("--timeout", min=5)] = 600,
    pid_file: Annotated[Path, typer.Option("--pid-file")] = PID_FILE,
    log_file: Annotated[Path, typer.Option("--log-file")] = LOG_FILE,
) -> None:
    """Start, stop, or health-check an independent Basalt server."""
    s = RefinedMLSettings()
    pid_file = s.resolve(pid_file)
    log_file = s.resolve(log_file)
    cfg_path = s.resolve(config or s.basalt_config).resolve()
    cfg_port: int | None = None
    if cfg_path.is_file():
        with contextlib.suppress(Exception):
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_port = int((raw_cfg.get("server") or {}).get("port") or 0) or None
    eff_port = port if port is not None else (cfg_port or s.basalt_port)
    health_url = f"http://127.0.0.1:{eff_port}"

    if action == EngineAction.stop:
        raise typer.Exit(code=_stop(pid_file))
    if action in (EngineAction.status, EngineAction.health):
        ok, body = _health(health_url)
        typer.echo(f"[basalt] {health_url}: {'READY' if ok else 'DOWN'} | {body[:240]}")
        raise typer.Exit(code=0 if ok else 1)

    if not cfg_path.is_file():
        typer.echo(f"[basalt] Missing config: {cfg_path}", err=True)
        raise typer.Exit(code=1)

    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:16]
    sha_file = pid_file.with_suffix(pid_file.suffix + ".cfgsha")
    if action == EngineAction.ensure:
        ok, body = _health(health_url)
        if ok:
            if not pid_file.is_file():
                typer.echo(f"[basalt] Already warm on {health_url} | {body[:160]}")
                return
            try:
                pid = int(pid_file.read_text(encoding="utf-8").strip())
                cmd_str = " ".join(psutil.Process(pid).cmdline())
                prev_sha = sha_file.read_text(encoding="utf-8").strip() if sha_file.is_file() else ""
                if cfg_path.name.lower() in cmd_str.lower() and (not prev_sha or prev_sha == cfg_sha):
                    typer.echo(f"[basalt] Already warm on {health_url} with {cfg_path.name} (PID {pid}).")
                    return
                if prev_sha and prev_sha != cfg_sha:
                    typer.echo(f"[basalt] Config {cfg_path.name} changed ({prev_sha} -> {cfg_sha}); restarting.")
            except Exception:
                pass

    _stop(pid_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)

    raw_bin = basalt_bin or s.basalt_bin
    exe = shutil.which(raw_bin) or raw_bin
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
    env = os.environ.copy()
    eff_cwd = Path(cwd or s.basalt_dir).expanduser().resolve()
    venv_py: Path | None = None
    for venv_dir in [*sorted(eff_cwd.glob("venv*")), *sorted(eff_cwd.glob(".venv*"))]:
        scripts = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        py_cand = scripts / ("python.exe" if os.name == "nt" else "python")
        if py_cand.is_file():
            env["PATH"] = f"{scripts}{os.pathsep}{env.get('PATH', '')}"
            venv_py = py_cand
            break
    cmd = (["cmd.exe", "/c", exe] if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")) else [exe]) + [
        "serve",
        "--config",
        str(cfg_path),
    ]
    if venv_py is not None:
        cmd += ["--python", str(venv_py)]
    with log_file.open("wb") as fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(eff_cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    sha_file.write_text(cfg_sha, encoding="utf-8")
    typer.echo(f"[basalt] Launched PID {proc.pid} (log={log_file}), waiting for readiness on :{eff_port}...")

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            typer.echo(f"[basalt] Exited early (code {proc.returncode}). Check {log_file}", err=True)
            raise typer.Exit(code=1)
        ok, body = _health(health_url)
        if ok:
            typer.echo(f"[basalt] READY after {time.time() - t0:.1f}s -> {health_url}/v1 | {body[:200]}")
            return
        time.sleep(2)
    typer.echo(f"[basalt] Timed out after {timeout}s. Stopping.", err=True)
    _stop(pid_file)
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
