"""Standalone Strata OpenAI-compatible server lifecycle helper (Typer + `RefinedMLSettings`)."""

from __future__ import annotations

import contextlib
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

PID_FILE = Path("runs/engines/strata.pid")
LOG_FILE = Path("runs/engines/strata.log")


class EngineAction(StrEnum):
    start = "start"
    ensure = "ensure"
    stop = "stop"
    status = "status"
    health = "health"


class AccessMode(StrEnum):
    local = "local"
    lan = "lan"


app = typer.Typer(add_completion=False, help="Standalone Strata server manager (decoupled from eval scripts).")


def _health(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return ('"loaded": true' in body or '"status": "ok"' in body), body
    except Exception as exc:
        return False, str(exc)


def _stop(pid_file: Path) -> int:
    if not pid_file.is_file():
        typer.echo(f"[strata] No PID file at {pid_file}.")
        return 0
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        proc = psutil.Process(pid)
        cmd = " ".join(proc.cmdline())
        if "strata" not in cmd.lower():
            typer.echo(
                f"[strata] Refusing to kill PID {pid}: command does not look like strata ({cmd[:120]})", err=True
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
        typer.echo(f"[strata] Stopped PID {pid} cleanly.")
    except (ValueError, psutil.NoSuchProcess):
        typer.echo("[strata] Process already exited.")
    finally:
        pid_file.unlink(missing_ok=True)
    return 0


@app.command()
def manage(
    action: Annotated[EngineAction, typer.Argument(help="Lifecycle action: start, stop, status, or health.")],
    config: Annotated[Path | None, typer.Option("--config", help="Strata JSON config path.")] = None,
    strata_bin: Annotated[str | None, typer.Option("--bin", help="Strata executable.")] = None,
    port: Annotated[int | None, typer.Option("--port", min=1, max=65535)] = None,
    parallel: Annotated[int, typer.Option("--parallel", min=1)] = 1,
    access: Annotated[AccessMode, typer.Option("--access")] = AccessMode.local,
    timeout: Annotated[int, typer.Option("--timeout", min=5)] = 300,
    pid_file: Annotated[Path, typer.Option("--pid-file")] = PID_FILE,
    log_file: Annotated[Path, typer.Option("--log-file")] = LOG_FILE,
) -> None:
    """Start, stop, or health-check an independent Strata server."""
    s = RefinedMLSettings()
    pid_file = s.resolve(pid_file)
    log_file = s.resolve(log_file)
    cfg_path = s.resolve(config or s.strata_config).resolve()
    cfg_port: int | None = None
    if cfg_path.is_file():
        with contextlib.suppress(Exception):
            cfg_port = int(json.loads(cfg_path.read_text(encoding="utf-8")).get("port") or 0) or None
    eff_port = port if port is not None else (cfg_port or s.strata_port)
    health_url = f"http://127.0.0.1:{eff_port}"

    if action == EngineAction.stop:
        raise typer.Exit(code=_stop(pid_file))
    if action in (EngineAction.status, EngineAction.health):
        ok, body = _health(health_url)
        typer.echo(f"[strata] {health_url}: {'READY' if ok else 'DOWN'} | {body[:240]}")
        raise typer.Exit(code=0 if ok else 1)

    if not cfg_path.is_file():
        typer.echo(f"[strata] Missing config: {cfg_path}", err=True)
        raise typer.Exit(code=1)

    if action == EngineAction.ensure:
        ok, body = _health(health_url)
        if ok and pid_file.is_file():
            try:
                pid = int(pid_file.read_text(encoding="utf-8").strip())
                cmd_str = " ".join(psutil.Process(pid).cmdline())
                if cfg_path.name.lower() in cmd_str.lower():
                    typer.echo(f"[strata] Already warm on {health_url} with {cfg_path.name} (PID {pid}).")
                    return
            except Exception:
                pass

    _stop(pid_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)

    raw_bin = strata_bin or s.strata_bin
    exe = shutil.which(raw_bin) or raw_bin
    cmd = (["cmd.exe", "/c", exe] if os.name == "nt" else [exe]) + ["serve", "--config", str(cfg_path)]
    if parallel > 1:
        cmd += ["--parallel", str(parallel)]
    if access == AccessMode.lan:
        cmd += ["--host", "0.0.0.0"]

    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with log_file.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags)
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    typer.echo(f"[strata] Launched PID {proc.pid} (log={log_file}), waiting for /health on :{eff_port}...")

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            typer.echo(f"[strata] Exited early (code {proc.returncode}). Check {log_file}", err=True)
            raise typer.Exit(code=1)
        ok, body = _health(health_url)
        if ok:
            typer.echo(f"[strata] READY after {time.time() - t0:.1f}s -> {health_url}/v1 | {body[:200]}")
            return
        time.sleep(2)
    typer.echo(f"[strata] Timed out after {timeout}s. Stopping.", err=True)
    _stop(pid_file)
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
