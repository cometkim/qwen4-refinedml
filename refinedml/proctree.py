"""Captured subprocess calls that end at their deadline even when the child leaves grandchildren behind."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time

# Seconds allowed for the pipes to reach EOF once the child has exited / its tree has been terminated.
_DRAIN_S = 5.0


_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def kill_tree(proc: subprocess.Popen) -> None:
    """Terminate `proc` together with every descendant it spawned."""
    if os.name == "nt":
        # `/T` follows the parent-PID links, so it also reaches grandchildren whose parent already exited.
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WIN,
                timeout=15.0,
                check=False,
            )
    else:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


def run_capture(
    cmd: list[str] | str,
    *,
    timeout_s: float,
    text: bool = False,
    check: bool = False,
    cwd: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
) -> subprocess.CompletedProcess:
    """`subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=check)` that honours its deadline.

    A timed-out `subprocess.run` kills the direct child only. An `ssh`/`scp` that reaches its host through a
    `ProxyCommand` helper has spawned that helper as a child; on Windows it survives the kill with the captured
    pipe handles still open, so the drain that follows the kill waits for an EOF that never comes. Here the
    pipes are read by daemon threads, the whole child tree is terminated on expiry, and every wait is bounded.
    """
    if os.name == "nt":
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            shell=shell,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WIN,
        )
    else:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            shell=shell,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    readers: list[tuple[threading.Thread, list[bytes]]] = []
    for pipe in (proc.stdout, proc.stderr):
        buf: list[bytes] = []
        thread = threading.Thread(target=lambda p=pipe, b=buf: b.append(p.read()), daemon=True)
        thread.start()
        readers.append((thread, buf))

    def join_all(budget_s: float) -> bool:
        deadline = time.monotonic() + budget_s
        for thread, _ in readers:
            thread.join(max(0.0, deadline - time.monotonic()))
        return all(not thread.is_alive() for thread, _ in readers)

    timed_out = not join_all(timeout_s)
    if not timed_out:
        # EOF on both pipes: the child itself has to be gone by now as well.
        try:
            proc.wait(timeout=_DRAIN_S)
        except subprocess.TimeoutExpired:
            timed_out = True
    if timed_out:
        kill_tree(proc)
        join_all(_DRAIN_S)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_DRAIN_S)
    out = b"".join(readers[0][1])
    err = b"".join(readers[1][1])
    if text:
        # ssh/scp output from the Linux peers is UTF-8; decoding with the controller's locale code page
        # (e.g. cp949 on a Korean Windows, when the process has no PYTHONUTF8) fails on any non-ASCII byte.
        out_text = out.decode("utf-8", errors="replace")
        err_text = err.decode("utf-8", errors="replace")
    else:
        out_text, err_text = out, err
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=out_text, stderr=err_text)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, out_text, err_text)
    return subprocess.CompletedProcess(cmd, proc.returncode, out_text, err_text)
