"""Unit tests for deadline-bound captured subprocess calls (`refinedml.proctree`)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

import psutil
import pytest

from refinedml import result_sync
from refinedml.proctree import run_capture

# A child that leaves a grandchild behind which inherits the captured pipes -- the shape of an `ssh` that
# reaches its host through a `ProxyCommand` helper.
_CHILD_WITH_GRANDCHILD = textwrap.dedent(
    """
    import subprocess, sys, time
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], close_fds=False)
    print(grandchild.pid, file=sys.stderr, flush=True)
    time.sleep(120)
    """
)


def test_capture_returns_output_and_status() -> None:
    cmd = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"]
    cp = run_capture(cmd, timeout_s=60.0)
    assert cp.returncode == 3
    assert cp.stdout.split() == [b"out"]
    assert cp.stderr.split() == [b"err"]
    cp_text = run_capture(cmd, timeout_s=60.0, text=True)
    assert cp_text.stdout.split() == ["out"]
    assert cp_text.stderr.split() == ["err"]
    # Text mode decodes as UTF-8 whatever the controller's locale code page is (ssh peers are UTF-8).
    cp_utf8 = run_capture(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write('\\u2192 \\ubcc0\\ud658'.encode()); sys.stdout.flush()"],
        timeout_s=60.0,
        text=True,
    )
    assert cp_utf8.stdout == "\u2192 \ubcc0\ud658"


def test_check_raises_for_nonzero_exit() -> None:
    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        run_capture([sys.executable, "-c", "print('bad'); raise SystemExit(2)"], timeout_s=60.0, check=True)
    assert excinfo.value.returncode == 2
    assert excinfo.value.output.split() == [b"bad"]


def test_timeout_ends_even_when_a_grandchild_holds_the_pipes() -> None:
    started = time.monotonic()
    # `subprocess.run(..., timeout=4)` never returns here: it kills the child, then waits for an EOF that the
    # surviving grandchild keeps withholding.
    with pytest.raises(subprocess.TimeoutExpired) as excinfo:
        run_capture([sys.executable, "-c", _CHILD_WITH_GRANDCHILD], timeout_s=4.0)
    assert time.monotonic() - started < 30.0
    # The partial capture still carries what was written before the deadline, and the tree is really gone.
    digits = b"".join(excinfo.value.stderr.split())
    if digits.isdigit():
        grandchild_pid = int(digits)
        for _ in range(50):
            if not psutil.pid_exists(grandchild_pid):
                break
            time.sleep(0.1)
        assert not psutil.pid_exists(grandchild_pid)


def test_ssh_capture_retries_a_stalled_connection_once(monkeypatch) -> None:
    calls: list[int] = []

    def fake_run_capture(cmd, *, timeout_s, **_):
        calls.append(timeout_s)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, timeout_s, output=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, b'{"ok": true}\n', b"")

    monkeypatch.setattr(result_sync, "run_capture", fake_run_capture)
    monkeypatch.setattr(result_sync.time, "sleep", lambda _s: None)
    out = result_sync._ssh_capture("ssh", "spark", "print(1)", timeout_s=120)
    assert out == '{"ok": true}\n'
    assert calls == [120, 120]

    def always_stalled(cmd, *, timeout_s, **_):
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=b"", stderr=b"")

    monkeypatch.setattr(result_sync, "run_capture", always_stalled)
    with pytest.raises(RuntimeError, match="timed out after 120s"):
        result_sync._ssh_capture("ssh", "spark", "print(1)", timeout_s=120)


def test_ssh_capture_fails_fast_on_nonzero_exit(monkeypatch) -> None:
    def failing(cmd, *, timeout_s, **_):
        return subprocess.CompletedProcess(cmd, 255, b"", b"Permission denied")

    monkeypatch.setattr(result_sync, "run_capture", failing)
    with pytest.raises(RuntimeError, match=r"ssh spark failed \(rc=255\): Permission denied"):
        result_sync._ssh_capture("ssh", "spark", "print(1)", timeout_s=120)
