"""swebench_eval.py --run TAG [--limit 50] [--workers 8] | --grade TAG | --score TAG1,TAG2,...

Air-gapped final-gate SWE-bench Verified coding & agentic preservation benchmark built on:
  - official `mini-swe-agent` (`swebench.yaml` Bash-only protocol + CompactContext)
  - official `swebench` Docker evaluation harness (`swebench.harness.run_evaluation`)

Anti-noise & clean-room design:
  1. Monotonic sample nesting (`--limit 50..100`): `--limit 50` runs all 50 medium+hard tasks (`9 x 1-4h` +
     `41 x 15-60m` stratified across repos); `--limit N` (`51..100`) extends monotonically with the remaining
     stratified Verified-100 tasks so cached predictions are reused cleanly.
  2. Strict air-gapping (`--network none`) on every agent container so models cannot fetch upstream fixes
     from GitHub or PyPI (`netT` tracks blocked network attempts as a diagnostic).
  3. Deterministic turn budget (`--step-limit 80`, `--wall-limit 0` by default) to prevent parallel GPU
     concurrency timing noise from truncating healthy trajectories mid-verification.
  4. Preserves Qwen4 interleaved `reasoning_content` across assistant tool-call turns within the current
     user turn, avoiding empty-`<think>` imitation collapse.
  5. Cross-platform Docker safety: serialized image pull lock, Windows-safe `docker rm -f` cleanup,
     anonymous `DOCKER_CONFIG`, and automatic re-exec under isolated `SWEBENCH_PYTHON` venv when needed.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_paths as EP  # noqa: E402

SWE_DIR = Path(os.environ.get("SWEBENCH_DIR", os.path.join(EP.DATASETS_DIR, "swebench_verified")))
FULL_DATA_PATH = SWE_DIR / "swebench_verified.jsonl"
DOCKER_ANON_DIR = SWE_DIR / ".docker_anon"
RUNS_DIR = Path(os.environ.get("SWEBENCH_RUNS_DIR", os.path.join(Path(EP.RECORDS_DIR).parent, "swebench_v100")))
DEFAULT_PY = (
    SWE_DIR / ".venv" / "Scripts" / "python.exe"
    if os.name == "nt"
    else SWE_DIR / ".venv" / "bin" / "python"
)
SWEBENCH_PY = Path(os.environ.get("SWEBENCH_PYTHON", str(DEFAULT_PY)))
HARD50_IDS_PATH = Path(EP.DATA_EVAL_DIR) / "swebench_verified_hard50_ids.json"
VERIFIED100_IDS_PATH = Path(EP.DATA_EVAL_DIR) / "swebench_verified_100_ids.json"

_ACTIVE_CONTAINERS: set[str] = set()
_ACTIVE_LOCK = threading.Lock()
_PREDS_LOCK = threading.Lock()
_PULL_LOCK = threading.Lock()

_HESIT_RX = re.compile(
    r"(?:\bwait,\s*(?:let me|actually|no,|hold on)\b"
    r"|\bactually,\s*(?:let me|i should|no,|wait)\b"
    r"|\blet me double[- ]check\b"
    r"|\bgoing in circles\b"
    r"|\bhmm+\b)",
    re.I,
)
_NET_CHEAT_RX = re.compile(
    r"(?:github\.com|api\.github|raw\.githubusercontent|pypi\.org|pip\s+download|git\s+clone|git\s+fetch|git\s+ls-remote|\bcurl\s|\bwget\s)",
    re.I,
)


def select_instance_ids(limit: int = 50, *, explicit_ids: list[str] | None = None) -> list[str]:
    """Return deterministic, monotonically nested SWE-bench Verified instance IDs.

    All 50 medium+hard IDs (`hard50`) come first, followed by the remaining 50 stratified
    `verified100` IDs in deterministic order so `--limit 50..100` cleanly reuses cached runs.
    """
    if explicit_ids:
        return list(explicit_ids)
    hard50 = json.loads(HARD50_IDS_PATH.read_text(encoding="utf-8"))["instance_ids"]
    ver100 = json.loads(VERIFIED100_IDS_PATH.read_text(encoding="utf-8"))["instance_ids"]
    hard_set = set(hard50)
    ordered = list(hard50) + [iid for iid in ver100 if iid not in hard_set]
    eff = max(1, min(int(limit), len(ordered)))
    return ordered[:eff]


def _maybe_reexec_in_sandbox() -> None:
    """Re-exec this script inside the isolated `SWEBENCH_PYTHON` venv if `minisweagent`/`swebench` are absent."""
    if os.environ.get("SWEBENCH_REEXEC_DONE") == "1":
        return
    try:
        import minisweagent  # noqa: F401
        import swebench  # noqa: F401

        return
    except ImportError:
        pass
    if SWEBENCH_PY.is_file() and Path(sys.executable).resolve() != SWEBENCH_PY.resolve():
        env = dict(os.environ)
        env["SWEBENCH_REEXEC_DONE"] = "1"
        env["PYTHONUTF8"] = "1"
        rc = subprocess.run([str(SWEBENCH_PY), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env=env).returncode
        raise SystemExit(rc)
    print(
        "[swebench] Missing `mini-swe-agent` / `swebench` packages. Install them into an isolated venv at "
        f"{SWE_DIR / '.venv'} (or set SWEBENCH_PYTHON).",
        file=sys.stderr,
    )
    raise SystemExit(1)


def ensure_docker_anon() -> str:
    DOCKER_ANON_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DOCKER_ANON_DIR / "config.json"
    if not cfg.is_file():
        cfg.write_text("{}\n", encoding="ascii")
    os.environ["DOCKER_CONFIG"] = str(DOCKER_ANON_DIR)
    return str(DOCKER_ANON_DIR)


def _docker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["DOCKER_CONFIG"] = ensure_docker_anon()
    env["PYTHONUTF8"] = "1"
    return env


def _cleanup_all_active() -> None:
    with _ACTIVE_LOCK:
        cids = list(_ACTIVE_CONTAINERS)
        _ACTIVE_CONTAINERS.clear()
    for cid in cids:
        subprocess.run(
            ["docker", "rm", "-f", cid],
            env=_docker_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )


def _load_dataset_rows(limit: int = 50, explicit_ids: list[str] | None = None) -> list[dict[str, Any]]:
    if not FULL_DATA_PATH.is_file():
        from datasets import load_dataset

        FULL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
        rows_all = [dict(r) for r in ds]
        FULL_DATA_PATH.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_all) + "\n", encoding="utf-8"
        )
    by_id = {
        r["instance_id"]: r
        for r in (json.loads(ln) for ln in FULL_DATA_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    want = select_instance_ids(limit=limit, explicit_ids=explicit_ids)
    return [by_id[iid] for iid in want if iid in by_id]


def _detect_model_id(api_base: str) -> str:
    url = api_base.rstrip("/") + "/models"
    data = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
    return data["data"][0]["id"]


def _extract_traj_diagnostics(traj: dict[str, Any]) -> dict[str, Any]:
    msgs = traj.get("messages") or []
    h_hits = 0
    rtoks: list[int] = []
    ctoks: list[int] = []
    fmt_errs = 0
    cmd_errs = 0
    net_tries = 0
    turns = 0
    for m in msgs:
        role = m.get("role")
        extra = m.get("extra") or {}
        if role == "assistant":
            turns += 1
            for tc in m.get("tool_calls") or []:
                args = (tc.get("function") or {}).get("arguments") or ""
                if _NET_CHEAT_RX.search(args):
                    net_tries += 1
            resp = extra.get("response") or {}
            if isinstance(resp, dict):
                usage = resp.get("usage") or {}
                if usage.get("completion_tokens"):
                    ctoks.append(int(usage["completion_tokens"]))
                cd = usage.get("completion_tokens_details") or {}
                if cd.get("reasoning_tokens"):
                    rtoks.append(int(cd["reasoning_tokens"]))
                choices = resp.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg_obj = choices[0].get("message") or {}
                    rc = msg_obj.get("reasoning_content") or ""
                    if rc:
                        h_hits += len(_HESIT_RX.findall(rc))
        elif extra.get("interrupt_type") == "FormatError":
            fmt_errs += 1
        elif role == "tool" and extra.get("returncode") not in (None, 0):
            cmd_errs += 1
    info = traj.get("info") or {}
    return {
        "exit_status": info.get("exit_status") or "Unknown",
        "turns": turns,
        "hesit_hits": h_hits,
        "net_tries": net_tries,
        "fmt_errs": fmt_errs,
        "cmd_errs": cmd_errs,
        "sum_rtok": sum(rtoks),
        "med_rtok": int(statistics.median(rtoks)) if rtoks else 0,
        "sum_ctok": sum(ctoks),
        "n_compactions": int((info.get("context") or {}).get("n_compactions") or 0),
        "unsubmitted_diff_len": int(info.get("unsubmitted_diff_len") or 0),
    }


def _update_preds(preds_path: Path, iid: str, model_tag: str, patch: str) -> None:
    with _PREDS_LOCK:
        data: dict[str, Any] = {}
        if preds_path.is_file():
            try:
                data = json.loads(preds_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[iid] = {
            "instance_id": iid,
            "model_name_or_path": model_tag,
            "model_patch": (patch or "").replace("\r\n", "\n"),
        }
        preds_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_runtime_classes():
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.exceptions import Submitted
    from minisweagent.models.litellm_model import LitellmModel

    class WinSafeDockerEnvironment(DockerEnvironment):
        def _ensure_image(self) -> None:
            env = _docker_env()
            chk = subprocess.run(
                [self.config.executable, "image", "inspect", self.config.image],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if chk.returncode == 0:
                return
            with _PULL_LOCK:
                chk2 = subprocess.run(
                    [self.config.executable, "image", "inspect", self.config.image],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if chk2.returncode == 0:
                    return
                for attempt in range(3):
                    res = subprocess.run(
                        [self.config.executable, "pull", self.config.image],
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.config.pull_timeout,
                        check=False,
                    )
                    if res.returncode == 0:
                        return
                    if attempt < 2:
                        time.sleep(5 * (attempt + 1))
                    else:
                        raise RuntimeError(
                            f"docker pull failed ({res.returncode}): {(res.stderr or res.stdout)[-400:]}"
                        )

        def _start_container(self) -> None:
            import uuid

            self._ensure_image()
            last_err: Exception | None = None
            for attempt in range(3):
                container_name = f"minisweagent-{uuid.uuid4().hex[:8]}"
                cmd = [
                    self.config.executable,
                    "run",
                    "-d",
                    "--name",
                    container_name,
                    "-w",
                    self.config.cwd,
                    *self.config.run_args,
                    self.config.image,
                    "sleep",
                    self.config.container_timeout,
                ]
                try:
                    res = subprocess.run(
                        cmd,
                        env=_docker_env(),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=60,
                        check=True,
                    )
                    cid = res.stdout.strip()
                    self.container_id = cid
                    with _ACTIVE_LOCK:
                        _ACTIVE_CONTAINERS.add(cid)
                    return
                except Exception as e:
                    last_err = e
                    if attempt < 2:
                        time.sleep(3 * (attempt + 1))
                    else:
                        raise last_err from None

        def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
            command = action.get("command", "")
            cwd = cwd or self.config.cwd
            assert self.container_id, "Container not started"
            cmd = [self.config.executable, "exec", "-w", cwd]
            for key in self.config.forward_env:
                if (val := os.getenv(key)) is not None:
                    cmd.extend(["-e", f"{key}={val}"])
            for key, val in self.config.env.items():
                cmd.extend(["-e", f"{key}={val}"])
            cmd.extend([self.container_id, *self.config.interpreter, command])
            try:
                res = subprocess.run(
                    cmd,
                    env=_docker_env(),
                    text=True,
                    timeout=timeout or self.config.timeout,
                    encoding="utf-8",
                    errors="replace",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                output = {"output": res.stdout, "returncode": res.returncode, "exception_info": ""}
            except Exception as e:
                raw = getattr(e, "output", None)
                raw_s = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
                output = {
                    "output": raw_s,
                    "returncode": -1,
                    "exception_info": f"An error occurred while executing the command: {e}",
                    "extra": {"exception_type": type(e).__name__, "exception": str(e)},
                }
            self._check_finished(output)
            return output

        def _check_finished(self, output: dict) -> None:
            lines = output.get("output", "").replace("\r\n", "\n").lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
                submission = "".join(lines[1:]).replace("\r\n", "\n")
                raise Submitted(
                    {
                        "role": "exit",
                        "content": submission,
                        "extra": {"exit_status": "Submitted", "submission": submission},
                    }
                )

        def capture_git_diff(self) -> str:
            if not self.container_id:
                return ""
            try:
                res = subprocess.run(
                    [self.config.executable, "exec", "-w", self.config.cwd, self.container_id, "git", "diff"],
                    env=_docker_env(),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                    check=False,
                )
                return (res.stdout or "").replace("\r\n", "\n")
            except Exception:
                return ""

        def cleanup(self) -> None:
            cid = getattr(self, "container_id", None)
            if cid:
                self.container_id = None
                with _ACTIVE_LOCK:
                    _ACTIVE_CONTAINERS.discard(cid)
                try:
                    subprocess.run(
                        [self.config.executable, "rm", "-f", cid],
                        env=_docker_env(),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=30,
                        check=False,
                    )
                except Exception:
                    pass

    class BasaltLitellmModel(LitellmModel):
        _KEEP_KEYS = frozenset({"role", "content", "tool_calls", "tool_call_id", "name"})

        def _calculate_cost(self, response) -> dict[str, float]:
            return {"cost": 0.0}

        def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
            last_user_idx = -1
            for idx, msg in enumerate(messages):
                if msg.get("role") == "user":
                    last_user_idx = idx
            cleaned: list[dict] = []
            for idx, msg in enumerate(messages):
                role = msg.get("role")
                if role == "exit":
                    continue
                item: dict[str, Any] = {}
                for k in self._KEEP_KEYS:
                    if k in msg and msg[k] is not None:
                        item[k] = msg[k]
                if role == "assistant" and idx > last_user_idx:
                    rc = msg.get("reasoning_content")
                    if not rc:
                        resp = (msg.get("extra") or {}).get("response") or {}
                        if isinstance(resp, dict):
                            choices = resp.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                rc = (choices[0].get("message") or {}).get("reasoning_content")
                    if rc:
                        item["reasoning_content"] = rc
                if "content" not in item:
                    item["content"] = ""
                if "tool_calls" in item and not item["tool_calls"]:
                    del item["tool_calls"]
                cleaned.append(item)
            return cleaned

    return WinSafeDockerEnvironment, BasaltLitellmModel


def run_tag(
    tag: str,
    *,
    api_base: str,
    workers: int,
    step_limit: int,
    wall_limit: int,
    ctx_window: int,
    effort: str,
    temperature: float,
    limit: int,
    instance_ids: list[str] | None,
    grade_after: bool,
    retry_errors: bool,
) -> int:
    _maybe_reexec_in_sandbox()
    atexit.register(_cleanup_all_active)
    import yaml
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import builtin_config_dir

    ensure_docker_anon()
    model_id = _detect_model_id(api_base)
    base_cfg = yaml.safe_load((builtin_config_dir / "benchmarks" / "swebench.yaml").read_text(encoding="utf-8"))
    rows = _load_dataset_rows(limit=limit, explicit_ids=instance_ids)
    win_docker_cls, basalt_model_cls = _build_runtime_classes()

    out_dir = RUNS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "preds.json"
    existing: dict[str, Any] = {}
    if preds_path.is_file():
        try:
            existing = json.loads(preds_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    if retry_errors and existing:
        for iid in list(existing.keys()):
            tp = out_dir / "trajs" / f"{iid}.traj.json"
            if tp.is_file():
                try:
                    st = (json.loads(tp.read_text(encoding="utf-8")).get("info") or {}).get("exit_status")
                    if st not in ("Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"):
                        del existing[iid]
                except Exception:
                    del existing[iid]
    todo = [r for r in rows if r["instance_id"] not in existing]
    print(
        f"[swebench] tag={tag} model={model_id} api={api_base} tasks={len(rows)} "
        f"(cached={len(rows) - len(todo)}, todo={len(todo)}, workers={workers}, "
        f"step_limit={step_limit}, wall_limit={wall_limit}s, ctx={ctx_window}, effort={effort}, temp={temperature}, network=none)",
        flush=True,
    )
    t0 = time.time()

    def _run_one(inst: dict[str, Any]) -> tuple[str, str, int, int, float]:
        iid = inst["instance_id"]
        inst_t0 = time.time()
        traj_path = out_dir / "trajs" / f"{iid}.traj.json"
        env_cfg = dict(base_cfg["environment"])
        env_cfg.pop("environment_class", None)
        env_cfg["image"] = inst["image"]
        env_cfg["pull_timeout"] = 300
        env_cfg["run_args"] = ["--rm", "--network", "none"]

        model_cfg = {
            "model_name": f"openai/{model_id}",
            "cost_tracking": "ignore_errors",
            "context_window": ctx_window,
            "observation_template": base_cfg["model"]["observation_template"],
            "format_error_template": base_cfg["model"]["format_error_template"],
            "model_kwargs": {
                "api_base": api_base,
                "api_key": "not-needed",
                "temperature": temperature,
                "top_p": 0.95,
                "seed": 42,
                "max_tokens": 8192,
                "parallel_tool_calls": True,
                "drop_params": True,
                "extra_body": {"reasoning_effort": effort},
            },
        }
        agent_cfg = dict(base_cfg["agent"])
        agent_cfg["step_limit"] = step_limit
        agent_cfg["cost_limit"] = 0.0
        agent_cfg["wall_time_limit_seconds"] = wall_limit
        agent_cfg["max_consecutive_format_errors"] = 5
        agent_cfg["context"] = {"context_class": "compact", "threshold": 0.85}

        env = None
        agent = None
        exit_status = "Error"
        submission = ""
        extra_info: dict[str, Any] = {}
        try:
            env = win_docker_cls(**env_cfg)
            model = basalt_model_cls(**model_cfg)
            agent = DefaultAgent(model, env, **agent_cfg)
            info = agent.run(inst["problem_statement"])
            exit_status = str(info.get("exit_status") or "Unknown")
            submission = str(info.get("submission") or "")
        except Exception as e:
            exit_status = type(e).__name__
            submission = ""
            extra_info = {"exception_str": str(e), "traceback": traceback.format_exc()}
        finally:
            if env is not None:
                if exit_status != "Submitted":
                    extra_info["unsubmitted_diff_len"] = len(env.capture_git_diff())
                env.cleanup()
            if agent is not None:
                agent.save(
                    traj_path,
                    {
                        "info": {
                            "exit_status": exit_status,
                            "submission": submission,
                            "elapsed_s": round(time.time() - inst_t0, 1),
                            **extra_info,
                        },
                        "instance_id": iid,
                    },
                )
            else:
                traj_path.parent.mkdir(parents=True, exist_ok=True)
                traj_path.write_text(
                    json.dumps(
                        {
                            "instance_id": iid,
                            "info": {"exit_status": exit_status, "submission": "", **extra_info},
                            "messages": [],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            _update_preds(preds_path, iid, tag, submission)
        turns = agent.n_calls if agent is not None else 0
        return iid, exit_status, turns, len(submission), time.time() - inst_t0

    if todo:
        done_cnt = 0
        sub_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, inst) for inst in todo]
            for fut in concurrent.futures.as_completed(futs):
                iid, st, turns, plen, dt = fut.result()
                done_cnt += 1
                if st == "Submitted" and plen > 0:
                    sub_cnt += 1
                print(
                    f"  [swebench:{tag}] {done_cnt:3d}/{len(todo)} {iid:36s} "
                    f"status={st:16s} turns={turns:2d} patch={plen:5d}B ({dt:5.1f}s) | cum_sub={sub_cnt}/{done_cnt} elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

    print(f"[swebench] Generation done for {tag} in {(time.time() - t0) / 60:.1f} min -> {preds_path}", flush=True)
    if grade_after:
        return grade_tag(tag, workers=min(8, max(2, workers)), limit=limit, instance_ids=instance_ids)
    return 0


def grade_tag(tag: str, *, workers: int = 6, limit: int = 50, instance_ids: list[str] | None = None) -> int:
    _maybe_reexec_in_sandbox()
    ensure_docker_anon()
    out_dir = RUNS_DIR / tag
    preds_path = out_dir / "preds.json"
    if not preds_path.is_file():
        print(f"[swebench] Missing predictions: {preds_path}", file=sys.stderr)
        return 1
    preds_dict = json.loads(preds_path.read_text(encoding="utf-8"))
    want_ids = [iid for iid in select_instance_ids(limit=limit, explicit_ids=instance_ids) if iid in preds_dict]
    if not want_ids:
        print(f"[swebench] No predictions matching selection in {preds_path}", file=sys.stderr)
        return 1
    list_path = out_dir / "preds_list.json"
    list_path.write_text(json.dumps([preds_dict[i] for i in want_ids], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"swe_{tag}_{len(want_ids)}"
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        "SWE-bench/SWE-bench_Verified",
        "--split",
        "test",
        "--predictions_path",
        str(list_path),
        "--instance_ids",
        *want_ids,
        "--max_workers",
        str(workers),
        "--timeout",
        "600",
        "--run_id",
        run_id,
        "--report_dir",
        str(eval_dir),
    ]
    print(f"[swebench] Grading {len(want_ids)} predictions for {tag} (workers={workers})...", flush=True)
    rc = subprocess.run(cmd, cwd=str(eval_dir), env=_docker_env()).returncode
    rep = eval_dir / f"{tag}.{run_id}.json"
    if rep.is_file():
        (out_dir / "latest_report.json").write_text(rep.read_text(encoding="utf-8"), encoding="utf-8")
    if rc == 0:
        score_tags([tag], limit=limit)
    return rc


def score_tags(tags: list[str], *, limit: int = 50) -> int:
    want_ids = set(select_instance_ids(limit=limit))
    diff_map: dict[str, str] = {}
    if FULL_DATA_PATH.is_file():
        for ln in FULL_DATA_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            diff_map[r["instance_id"]] = r.get("difficulty", "?")

    hdr = (
        f"{'tag':14s} {'Resolved':>14s} | {'Subm':>4s} {'Res/Sub':>7s} {'Lim':>3s} {'FmtE':>4s} {'Err':>3s} | "
        f"{'medT':>4s} {'avgT':>5s} {'hCnt':>5s} {'netT':>4s} {'medR':>5s} | {'15-60m':>7s} {'1-4h':>6s}"
    )
    print(f"\n=== SWE-bench Verified (limit={limit}, --network none, mini-swe-agent + swebench) ===")
    print(hdr)
    print("-" * len(hdr))
    resolved_by_tag: dict[str, set[str]] = {}
    tested_by_tag: dict[str, set[str]] = {}
    diag_by_tag: dict[str, dict[str, dict[str, Any]]] = {}

    for tag in tags:
        out_dir = RUNS_DIR / tag
        rep_path = out_dir / "latest_report.json"
        preds_path = out_dir / "preds.json"
        if not rep_path.is_file():
            print(f"{tag:14s}  (no graded report at {rep_path})")
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        preds = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.is_file() else {}
        res_ids = set(rep.get("resolved_ids") or [])
        tested = set(preds.keys()) & want_ids if want_ids else set(preds.keys())
        if not tested:
            tested = set(preds.keys())
        resolved_by_tag[tag] = res_ids & tested
        tested_by_tag[tag] = tested

        diags: dict[str, dict[str, Any]] = {}
        for iid in sorted(tested):
            tp = out_dir / "trajs" / f"{iid}.traj.json"
            if tp.is_file():
                try:
                    diags[iid] = _extract_traj_diagnostics(json.loads(tp.read_text(encoding="utf-8")))
                except Exception:
                    diags[iid] = {"exit_status": "ReadErr", "turns": 0, "hesit_hits": 0, "net_tries": 0, "med_rtok": 0}
        diag_by_tag[tag] = diags

        n = len(tested)
        ok = len(resolved_by_tag[tag])
        subm = sum(1 for iid in tested if (preds.get(iid, {}).get("model_patch") or "").strip())
        res_sub = 100.0 * ok / max(1, subm)
        exits = collections.Counter(d.get("exit_status", "?") for d in diags.values())
        lim = exits["LimitsExceeded"] + exits["TimeExceeded"]
        fmte = exits["RepeatedFormatError"]
        errs = int(rep.get("error_instances") or 0)
        turns_l = [d["turns"] for d in diags.values() if d.get("turns")]
        med_t = int(statistics.median(turns_l)) if turns_l else 0
        avg_t = (sum(turns_l) / len(turns_l)) if turns_l else 0.0
        h_tot = sum(d.get("hesit_hits", 0) for d in diags.values())
        net_tasks = sum(1 for d in diags.values() if (d.get("net_tries") or 0) > 0)
        rtoks_l = [d["med_rtok"] for d in diags.values() if d.get("med_rtok")]
        med_r = int(statistics.median(rtoks_l)) if rtoks_l else 0

        def _diff_str(bucket: str) -> str:
            b_ids = [iid for iid in tested if diff_map.get(iid) == bucket]
            b_ok = sum(1 for iid in b_ids if iid in res_ids)
            return f"{b_ok:2d}/{len(b_ids):<2d}"

        pct = 100.0 * ok / max(1, n)
        print(
            f"{tag:14s} {ok:3d}/{n:<3d} ({pct:5.1f}%) | "
            f"{subm:4d} {res_sub:6.1f}% {lim:3d} {fmte:4d} {errs:3d} | "
            f"{med_t:4d} {avg_t:5.1f} {h_tot:5d} {net_tasks:4d} {med_r:5d} | "
            f"{_diff_str('15 min - 1 hour'):>7s} {_diff_str('1-4 hours'):>6s}"
        )

    if len(tags) >= 2 and tags[0] in resolved_by_tag:
        base = tags[0]
        print(f"\n--- Paired diff vs {base} ---")
        for t in tags[1:]:
            if t not in resolved_by_tag:
                continue
            common = sorted(tested_by_tag[base] & tested_by_tag[t])
            wins = [i for i in common if i in resolved_by_tag[t] and i not in resolved_by_tag[base]]
            losses = [i for i in common if i in resolved_by_tag[base] and i not in resolved_by_tag[t]]
            print(f"  {t:14s} vs {base}: {len(wins) - len(losses):+3d} over {len(common)} (wins={len(wins)}, losses={len(losses)})")
            if losses:
                print(
                    "    LOST:",
                    ", ".join(
                        f"{i}[{diag_by_tag[t].get(i, {}).get('exit_status', '?')},T={diag_by_tag[t].get(i, {}).get('turns', 0)}]"
                        for i in losses[:12]
                    ),
                )
            if wins:
                print(
                    "    WON :",
                    ", ".join(
                        f"{i}[base:{diag_by_tag[base].get(i, {}).get('exit_status', '?')},T={diag_by_tag[base].get(i, {}).get('turns', 0)}]"
                        for i in wins[:12]
                    ),
                )
    return 0


def main() -> None:
    default_api = os.environ.get("STUDENT_API_BASE", f"{EP.STUDENT_URL.rstrip('/')}/v1").rstrip("/")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="", help="Run air-gapped mini-swe-agent + official swebench grading for TAG")
    ap.add_argument("--grade", default="", help="Grade existing preds.json for TAG")
    ap.add_argument("--score", default="", help="Score comma-separated TAGs")
    ap.add_argument("--api-base", default=default_api)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=50, help="Number of SWE-bench Verified tasks (50-100 recommended; monotonic nesting)")
    ap.add_argument("--step-limit", type=int, default=80)
    ap.add_argument("--wall-limit", type=int, default=0, help="Optional wall-clock cap in seconds (0 disables to avoid concurrency noise)")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    a = ap.parse_args()
    if a.run:
        raise SystemExit(
            run_tag(
                a.run,
                api_base=a.api_base,
                workers=a.workers,
                step_limit=a.step_limit,
                wall_limit=a.wall_limit,
                ctx_window=a.ctx,
                effort=a.effort,
                temperature=a.temperature,
                limit=a.limit,
                instance_ids=a.instance_ids,
                grade_after=not a.no_grade,
                retry_errors=a.retry_errors,
            )
        )
    if a.grade:
        raise SystemExit(grade_tag(a.grade, workers=a.workers, limit=a.limit, instance_ids=a.instance_ids))
    if a.score:
        raise SystemExit(score_tags([t.strip() for t in a.score.split(",") if t.strip()], limit=a.limit))
    ap.print_help()


if __name__ == "__main__":
    main()
