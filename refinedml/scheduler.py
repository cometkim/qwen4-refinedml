"""`refinedml-schedule`: Multi-node DAG scheduler, placement auditor, ETA planner, live rebalancer, and timeline CLI.

Supports both:
  - Multi-node heterogeneous DAG topologies (`[[nodes]]` + `[[tasks]]`, any mix of local/remote GPU nodes)
  - Legacy single-node sequential topologies (`[[stages]]`, automatically adapted to a 1-node DAG)

Subcommands:
  - `plan`      : Preview optimized or preferred-node placement, per-node ASCII Gantt chart, and wall-clock ETA.
  - `audit`     : Observe placement optimality across active nodes, detect suboptimal assignments & skew.
  - `rebalance` : Re-align pending tasks automatically on duration drift or topology changes (node add/drop/offline).
  - `run`       : Execute multi-node DAG concurrently with live drift detection, topology hot-reload & auto-rebalancing.
  - `nodes`     : Inspect controller-agnostic transport resolution (`LOCAL` / `SSH` / `OFFLINE`) & live hardware.
  - `dashboard` : Attach live interactive TUI or Web UI anytime (status, training progress, Gantt, cumulative kWh).
  - `meter`     : Manage continuous background cumulative energy meter (`start` / `stop` / `status` / `report`).
  - `timeline`  : View active/saved run Gantt timeline + unified training & schedule timeline.
  - `history`   : View empirical execution history, est-vs-actual drift %, and per-node speed calibration.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.config import REPO_ROOT, RefinedMLSettings, get_settings, load_typed_toml, resolve_path
from refinedml.dashboard import (
    EnergyMeter,
    EnergyMeterThread,
    meter_pid_path,
    meter_status,
    probe_all_nodes,
    push_peer_state,
    resolve_node_transport,
    resolve_ssh_bin,
    run_tui_dashboard,
    run_web_dashboard,
    start_meter_daemon,
    stop_meter_daemon,
)
from refinedml.models.config import TopologyFileConfig
from refinedml.models.scheduler import (
    BUILTIN_NODE_TYPES,
    DagTaskConfig,
    HistoryRecord,
    MultiNodeTopologyConfig,
    MultiNodeTopologyMeta,
    NodeProfile,
    PlacementFinding,
    RebalanceEvent,
    ScheduledSlot,
    ScheduleRunState,
)
from refinedml.proctree import kill_tree, run_capture

app = typer.Typer(
    add_completion=False,
    help="Multi-node DAG scheduler, placement auditor, adaptive rebalancer, and timeline CLI.",
)


# ---------------------------------------------------------------------------
# Topology loading & backward-compatible legacy adapter
# ---------------------------------------------------------------------------


def load_multi_topology(path: Path) -> MultiNodeTopologyConfig:
    """Load either a multi-node DAG topology or adapt a legacy sequential `[[stages]]` topology."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if "nodes" in raw and "tasks" in raw:
        return MultiNodeTopologyConfig.model_validate(raw)

    legacy = load_typed_toml(path, TopologyFileConfig)
    node = NodeProfile(
        id="local",
        label=f"Local Node (GPU {legacy.topology.gpu_index})",
        mem_gib=128.0,
        bw_gbs=215.0,
        compute_speed=1.0,
        memory_path_speed=1.0,
        max_concurrent=1,
        capabilities=["all"],
        transport="local",
        gpu_index=legacy.topology.gpu_index,
        gpu_idle_mib=legacy.topology.gpu_idle_mib,
    )
    tasks: list[DagTaskConfig] = []
    prev_id: str | None = None
    for st in legacy.stages:
        tasks.append(
            DagTaskConfig(
                id=st.name,
                name=st.name,
                role=st.role,
                workload="train" if st.role == "train" else ("io_cpu" if not st.gpu_exclusive else "compute_heavy"),
                est_minutes=st.est_minutes,
                depends_on=[prev_id] if prev_id else [],
                requires=["all"],
                preferred_node="local",
                movable=False,
                allow_fail=st.allow_fail,
                cmd=st.cmd,
                env=st.env,
            )
        )
        prev_id = st.name
    return MultiNodeTopologyConfig(
        topology=MultiNodeTopologyMeta(
            name=legacy.topology.name,
            mode="sequential",
            description=legacy.topology.description,
            max_hours=legacy.topology.max_hours,
        ),
        vars=legacy.vars,
        nodes=[node],
        tasks=tasks,
    )


def _schedule_dir() -> Path:
    return resolve_path("runs/schedule")


def _state_path(run_name: str) -> Path:
    return _schedule_dir() / f"{run_name}.state.json"


def _history_path() -> Path:
    return _schedule_dir() / "history.jsonl"


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def apply_skip_tasks(state: ScheduleRunState, skip_tasks: list[str] | set[str] | None) -> set[str]:
    """Mark requested task ids skipped (treated as satisfied dependencies) without executing them.

    For example, when an upstream stage (such as training) is already satisfied outside the scheduler,
    the same DAG can be reused with ``--skip-tasks <task_id>``. Unknown ids are rejected so typos
    cannot silently run unwanted work.
    """
    requested = set(skip_tasks or [])
    if not requested:
        return set()
    known = {s.task_id for s in state.slots}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"unknown task id(s) for --skip-tasks: {', '.join(unknown)}")
    now = _utc_now()
    skipped: set[str] = set()
    for slot in state.slots:
        if slot.task_id in requested and slot.status in ("pending", "failed"):
            slot.status = "skipped"
            slot.exit_code = 0
            slot.actual_min = 0.0
            slot.start_min = 0.0
            slot.end_min = 0.0
            slot.planned_start_min = 0.0
            slot.planned_end_min = 0.0
            slot.planned_node_id = slot.node_id
            slot.on_critical_path = False
            slot.started_at = slot.started_at or now
            slot.finished_at = now
            skipped.add(slot.task_id)
    return skipped


def _format_cmd(template: str, variables: dict[str, str]) -> str:
    out = template
    for _ in range(3):
        prev = out
        for k, v in variables.items():
            out = out.replace("{" + k + "}", str(v))
        if out == prev:
            break
    return out


def node_runtime_vars(node: NodeProfile, variables: dict[str, str]) -> dict[str, str]:
    """Compute per-worker isolated template vars so multi-GPU single-host & cloud workers never collide."""
    base_port = str(node.vars.get("basalt_port", 8095 + node.gpu_index))
    defaults = {
        "node_id": node.id,
        "gpu_index": str(node.gpu_index),
        "basalt_port": base_port,
        "student_api": f"http://127.0.0.1:{base_port}/v1",
        "basalt_cfg": f"runs/engines/basalt-{{tag}}-{node.id}.json",
        "basalt_cfg_96k": f"runs/engines/basalt-{{tag}}-{node.id}-96k.json",
        "basalt_pid": f"runs/engines/basalt-{node.id}.pid",
        "basalt_log": f"runs/engines/basalt-{node.id}.log",
        "vram_reserve_mib": "512",
        "max_running": "12",
        "spec": "0",
        "drafter": "dflash2",
        "student_workers": "12",
        "short_workers": "6",
        "sync_lora_args": "",
    }
    return {**defaults, **variables, **node.vars}


def render_task_cmd(task: DagTaskConfig, node: NodeProfile, variables: dict[str, str]) -> str:
    """Render task command using isolated per-worker vars merged over global `[vars]` (supports nested `{tag}`)."""
    merged = node_runtime_vars(node, variables)
    tpl = task.cmd_by_node.get(node.id, task.cmd)
    return _format_cmd(tpl, merged)


# ---------------------------------------------------------------------------
# Hardware-aware duration model + empirical history calibration
# ---------------------------------------------------------------------------


def _load_history_medians(
    path: Path | None = None,
    *,
    topology_name: str | None = None,
) -> dict[tuple[str, str], float]:
    hp = path or _history_path()
    if not hp.is_file():
        return {}
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for ln in hp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = HistoryRecord.model_validate_json(ln)
            if topology_name and rec.topology != topology_name:
                continue
            if rec.exit_code == 0 and rec.actual_min > 0:
                buckets[(rec.task_id, rec.node_id)].append(rec.actual_min)
        except Exception:
            continue
    return {k: round(statistics.median(v[-5:]), 2) for k, v in buckets.items() if v}


def load_empirical_speed_scales(
    cfg: MultiNodeTopologyConfig,
    path: Path | None = None,
) -> dict[str, float]:
    """Infer live empirical duration multipliers per `(node_id:workload)` & `node_id` from `history.jsonl`.

    Scoped to `cfg.topology.name` so models/workloads with different physics (e.g. 30B dense vs 3B-active MoE)
    do not overwrite each other's cold-start priors.
    """
    hp = path or _history_path()
    if not hp.is_file():
        return {}
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}
    wl_ratios: dict[str, list[float]] = defaultdict(list)
    node_ratios: dict[str, list[float]] = defaultdict(list)
    for ln in hp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = HistoryRecord.model_validate_json(ln)
            if rec.topology != cfg.topology.name:
                continue
            if rec.exit_code != 0 or rec.actual_min <= 0.1:
                continue
            node = nodes.get(rec.node_id)
            if node is None:
                continue
            if rec.work_units and rec.work_units > 0:
                prior = rec.work_units / max(0.05, _workload_speed(node, rec.workload))
            elif rec.task_id in tasks:
                prior = estimate_duration_min(tasks[rec.task_id], node, nodes)
            else:
                prior = rec.est_min
            if prior <= 0.1:
                continue
            # Idempotent `data` tasks (e.g. cached `--ensure` fast-passes) and tiny `io_cpu` checks must NEVER
            # contaminate GPU inference (`compute_heavy`/`memory_heavy`) or `train` speed scales!
            if rec.role == "data" and rec.workload != "io_cpu" and rec.actual_min < 1.0:
                continue
            ratio = min(4.0, max(0.25, rec.actual_min / prior))
            wl_ratios[f"{rec.node_id}:{rec.workload}"].append(ratio)
            if rec.role != "data" and rec.workload in ("compute_heavy", "memory_heavy") and prior >= 2.0:
                node_ratios[rec.node_id].append(ratio)
        except Exception:
            continue
    out: dict[str, float] = {}
    for k, vals in node_ratios.items():
        out[k] = round(statistics.median(vals[-8:]), 3)
    for k, vals in wl_ratios.items():
        out[k] = round(statistics.median(vals[-6:]), 3)
    return out


def _workload_speed(node: NodeProfile, workload: str) -> float:
    if workload == "memory_heavy":
        return node.memory_path_speed
    if workload == "io_cpu":
        return 1.0
    return node.compute_speed


def eligible_nodes(task: DagTaskConfig, nodes: dict[str, NodeProfile]) -> list[NodeProfile]:
    req = set(task.requires)
    out = [n for n in nodes.values() if n.enabled and (req.issubset(set(n.capabilities)) or "all" in n.capabilities)]
    if not out:
        active_ids = [n.id for n in nodes.values() if n.enabled]
        raise ValueError(
            f"Task {task.id!r} requires {task.requires} but no active node in {active_ids} satisfies all capabilities."
        )
    return out


def parse_node_spec(spec: str, node_types: dict[str, Any] | None = None) -> NodeProfile:
    """Parse a CLI `--add-node` key=value spec into a validated `NodeProfile`.

    Supports reusable hardware presets via `type=<node_type>` (e.g. `uma-128g`, `blackwell-32g`,
    `blackwell-16g`, `blackwell-96g`, `hopper-80g`):
      `id=h100,type=hopper-80g,ssh_env=H100_SSH_HOST,workdir=~/qwen4-refinedml`
      `id=local-gpu0,type=blackwell-16g,gpu_index=0,transport=local`
    """
    kv: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid node spec token {item!r}; expected key=value")
        k, v = item.split("=", 1)
        kv[k.strip().lower()] = v.strip()
    nid = kv.get("id", "").strip()
    if not nid:
        raise ValueError("`--add-node` spec requires `id=<node_id>`")

    catalog: dict[str, dict[str, Any]] = {k: dict(v) for k, v in BUILTIN_NODE_TYPES.items()}
    for k, v in (node_types or {}).items():
        catalog[k] = v.model_dump() if hasattr(v, "model_dump") else dict(v)

    nt = kv.get("type", kv.get("node_type", "")).strip() or None
    preset: dict[str, Any] = {}
    if nt is not None:
        if nt not in catalog:
            raise ValueError(f"Unknown node type {nt!r}; available: {sorted(catalog)}")
        preset = dict(catalog[nt])

    if "caps" in kv:
        caps = [c.strip() for c in kv["caps"].replace(";", "+").split("+") if c.strip()]
    else:
        caps = list(preset.get("capabilities") or [
            "eval-short", "eval-medium", "eval-long", "agentic", "teacher", "metricx", "merge", "cpu"
        ])
    transport_raw = kv.get("transport", "auto")
    if transport_raw not in ("auto", "local", "ssh"):
        raise ValueError(f"Unsupported transport {transport_raw!r}")

    node_vars = dict(preset.get("vars") or {})
    if "port" in kv:
        node_vars["basalt_port"] = kv["port"]
    if "workers" in kv:
        node_vars["student_workers"] = kv["workers"]
    if "short_workers" in kv:
        node_vars["short_workers"] = kv["short_workers"]
    if "vram_reserve_mib" in kv or "reserve" in kv:
        node_vars["vram_reserve_mib"] = kv.get("vram_reserve_mib", kv.get("reserve", "512"))
    if "max_running" in kv:
        node_vars["max_running"] = kv["max_running"]
    if "spec" in kv:
        node_vars["spec"] = kv["spec"]
    if "drafter" in kv:
        node_vars["drafter"] = kv["drafter"]
    if "sync_lora_env" in kv:
        node_vars["sync_lora_args"] = f"--sync-lora-from-env {kv['sync_lora_env']}"

    return NodeProfile(
        id=nid,
        node_type=nt,
        label=kv.get("label", str(preset.get("label") or f"Dynamic Node ({nid})")),
        mem_gib=float(kv.get("mem", preset.get("mem_gib", 32.0))),
        bw_gbs=float(kv.get("bw", preset.get("bw_gbs", 900.0))),
        tdp_w=float(kv.get("tdp", preset.get("tdp_w", 350.0))),
        compute_speed=float(kv.get("compute", preset.get("compute_speed", 1.5))),
        memory_path_speed=float(kv.get("mem_speed", preset.get("memory_path_speed", 1.0))),
        max_concurrent=int(kv.get("max_concurrent", preset.get("max_concurrent", 1))),
        capabilities=caps,
        transport=transport_raw,  # type: ignore[arg-type]
        match_gpu=kv.get("match_gpu", ""),
        ssh_host_env=kv.get("ssh_env", ""),
        remote_workdir=kv.get("workdir", ""),
        gpu_index=int(kv.get("gpu_index", "0")),
        enabled=True,
        optional=True,
        vars=node_vars,
    )


def apply_topology_overrides(
    cfg: MultiNodeTopologyConfig,
    *,
    drop_nodes: list[str] | None = None,
    add_nodes: list[str] | None = None,
    node_vars: list[str] | None = None,
    topo_vars: list[str] | None = None,
    enable_tasks: list[str] | None = None,
    probe_live: bool = False,
) -> tuple[MultiNodeTopologyConfig, list[str]]:
    """Return an updated topology reflecting runtime node removals, additions, var overrides, optional tasks, or probes."""
    nodes = [n.model_copy(deep=True) for n in cfg.nodes]
    merged_vars = dict(cfg.vars)
    notes: list[str] = []

    requested_enable = {
        item.strip() for raw in (enable_tasks or []) for item in raw.split(",") if item.strip()
    }
    all_task_ids = {t.id for t in cfg.tasks}
    unknown_enable = sorted(requested_enable - all_task_ids)
    if unknown_enable:
        raise ValueError(f"Unknown task id(s) for --enable-tasks: {', '.join(unknown_enable)}")

    tasks_by_id = {t.id: t for t in cfg.tasks}
    pruned_ids = {t.id for t in cfg.tasks if t.optional and t.id not in requested_enable}
    if pruned_ids:
        def _resolve_deps(deps: list[str]) -> list[str]:
            resolved: list[str] = []
            seen: set[str] = set()
            queue = list(deps)
            while queue:
                dep = queue.pop(0)
                if dep in seen:
                    continue
                seen.add(dep)
                if dep in pruned_ids:
                    queue = list(tasks_by_id[dep].depends_on) + queue
                else:
                    resolved.append(dep)
            return resolved

        kept_tasks: list[DagTaskConfig] = []
        for t in cfg.tasks:
            if t.id in pruned_ids:
                continue
            tc = t.model_copy(deep=True)
            if any(d in pruned_ids for d in tc.depends_on):
                tc.depends_on = _resolve_deps(tc.depends_on)
            kept_tasks.append(tc)
        if not kept_tasks:
            raise ValueError("No active tasks remain in topology after filtering optional tasks.")
        notes.append(f"omitted optional task(s): {', '.join(sorted(pruned_ids))} (enable via --enable-tasks)")
    else:
        kept_tasks = [t.model_copy(deep=True) for t in cfg.tasks]

    enabled_opt = sorted(t.id for t in kept_tasks if t.optional and t.id in requested_enable)
    if enabled_opt:
        notes.append(f"enabled optional task(s): {', '.join(enabled_opt)}")

    if topo_vars:
        for expr in topo_vars:
            expr = expr.strip()
            if not expr:
                continue
            if "=" not in expr:
                raise ValueError(f"Invalid --var {expr!r}; expected KEY=VALUE (e.g. eval_pack=models/foo.basalt)")
            k, v = expr.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k:
                raise ValueError(f"Invalid --var {expr!r}; empty key")
            merged_vars[k] = v
            notes.append(f"var `{k}={v}`")

    if add_nodes:
        by_id = {n.id: i for i, n in enumerate(nodes)}
        for spec in add_nodes:
            new_n = parse_node_spec(spec, cfg.node_types)
            if new_n.id in by_id:
                nodes[by_id[new_n.id]] = new_n
                notes.append(f"updated node `{new_n.id}`")
            else:
                nodes.append(new_n)
                by_id[new_n.id] = len(nodes) - 1
                notes.append(
                    f"added node `{new_n.id}` (compute={new_n.compute_speed}x, mem={new_n.memory_path_speed}x)"
                )

    if node_vars:
        for expr in node_vars:
            expr = expr.strip()
            if not expr:
                continue
            if ":" not in expr or "=" not in expr.split(":", 1)[1]:
                raise ValueError(
                    f"Invalid --node-var {expr!r}; expected NODE:KEY=VALUE (e.g. worker1:vram_reserve_mib=256)"
                )
            target_nid, kv_part = expr.split(":", 1)
            k, v = kv_part.split("=", 1)
            target_nid, k, v = target_nid.strip(), k.strip(), v.strip()
            matched = False
            for n in nodes:
                if target_nid in ("*", "all") or n.id == target_nid:
                    n.vars[k] = v
                    matched = True
            if not matched:
                raise ValueError(f"--node-var target node {target_nid!r} not found in {[n.id for n in nodes]}")
            notes.append(f"override `{target_nid}.{k}={v}`")

    drop_set = {d.strip() for d in (drop_nodes or []) if d.strip()}
    if drop_set:
        for n in nodes:
            if n.id in drop_set and n.enabled:
                n.enabled = False
                notes.append(f"dropped node `{n.id}`")

    updated_cfg = cfg.model_copy(update={"nodes": nodes, "tasks": kept_tasks, "vars": merged_vars})

    if probe_live:
        tels = probe_all_nodes(updated_cfg, timeout_s=4.0)
        for t in tels:
            if not t.online:
                for n in updated_cfg.nodes:
                    if n.id == t.node_id and n.enabled:
                        n.enabled = False
                        notes.append(f"auto-excluded offline node `{n.id}` ({t.error})")

    if not any(n.enabled for n in updated_cfg.nodes):
        raise ValueError("No enabled/online nodes remain in topology.")
    return updated_cfg, notes


def estimate_duration_min(
    task: DagTaskConfig,
    node: NodeProfile,
    nodes: dict[str, NodeProfile],
    speed_scale: dict[str, float] | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
) -> float:
    """Estimate task runtime in minutes on `node`, accounting for workload physics, live EWMA drift, and history.

    When `task.work_units` is declared (hardware-independent reference minutes on a 1.0x node), duration scales
    purely as `work_units / node_speed(workload)` without any dependence on `preferred_node`.
    """
    cand_spd = _workload_speed(node, task.workload)
    if task.work_units is not None:
        base_est = task.work_units / max(0.05, cand_spd)
    else:
        ref_node = (
            nodes[task.preferred_node]
            if task.preferred_node and task.preferred_node in nodes
            else eligible_nodes(task, nodes)[0]
        )
        ref_spd = _workload_speed(ref_node, task.workload)
        base_est = task.est_minutes * (ref_spd / max(0.05, cand_spd))
    if history_medians and (task.id, node.id) in history_medians:
        base_est = 0.60 * history_medians[(task.id, node.id)] + 0.40 * base_est
    wl_key = f"{node.id}:{task.workload}"
    # Isolate `train` and `io_cpu` from generic node inference scale so fast CPU checks never warp GPU training plans.
    if task.workload in ("train", "io_cpu"):
        scale = (speed_scale or {}).get(wl_key, 1.0)
    else:
        scale = (speed_scale or {}).get(wl_key, (speed_scale or {}).get(node.id, 1.0))
    return round(max(0.1, base_est * scale), 2)


# ---------------------------------------------------------------------------
# HEFT Multi-Node DAG Scheduler & Critical-Path Solver
# ---------------------------------------------------------------------------


def _topological_order(tasks: list[DagTaskConfig]) -> list[str]:
    indeg: dict[str, int] = {t.id: len(t.depends_on) for t in tasks}
    children: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        for d in t.depends_on:
            children[d].append(t.id)
    ready = [t.id for t in tasks if indeg[t.id] == 0]
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)
    if len(order) != len(tasks):
        raise ValueError("Cycle detected in topology task dependencies!")
    return order


def _upward_ranks(
    tasks: dict[str, DagTaskConfig],
    nodes: dict[str, NodeProfile],
    speed_scale: dict[str, float] | None,
    history_medians: dict[tuple[str, str], float] | None,
) -> dict[str, float]:
    order = _topological_order(list(tasks.values()))
    children: dict[str, list[str]] = defaultdict(list)
    for t in tasks.values():
        for d in t.depends_on:
            children[d].append(t.id)
    ranks: dict[str, float] = {}
    for tid in reversed(order):
        t = tasks[tid]
        el = eligible_nodes(t, nodes)
        mean_w = sum(estimate_duration_min(t, n, nodes, speed_scale, history_medians) for n in el) / len(el)
        child_max = max((ranks[c] for c in children[tid]), default=0.0)
        ranks[tid] = mean_w + child_max + (t.priority * 1e-3)
    return ranks


def _child_max_ranks(
    tasks: dict[str, DagTaskConfig],
    ranks: dict[str, float],
) -> dict[str, float]:
    """Return the maximum upward rank among direct downstream dependents of each task."""
    children: dict[str, list[str]] = defaultdict(list)
    for t in tasks.values():
        for d in t.depends_on:
            children[d].append(t.id)
    return {tid: max((ranks[c] for c in children[tid]), default=0.0) for tid in tasks}


def _is_node_exclusive(task: DagTaskConfig, nodes: dict[str, NodeProfile]) -> bool:
    """True when `task` can only run on one active node (or is marked non-movable)."""
    return (not task.movable) or len(eligible_nodes(task, nodes)) <= 1


def compute_schedule(
    cfg: MultiNodeTopologyConfig,
    *,
    optimize: bool = True,
    speed_scale: dict[str, float] | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
    fixed_slots: dict[str, ScheduledSlot] | None = None,
    now_min: float = 0.0,
    preserve_pending_nodes: bool = False,
) -> tuple[list[ScheduledSlot], float]:
    """Compute a multi-node schedule using HEFT (optimize=True) or preferred-node placement (optimize=False).

    `fixed_slots` preserves already `done`/`running`/`failed`/`skipped` slots (and their locked launch `planned_*`
    baseline) so live rebalancing only re-places `pending` tasks from current node availability (`>= now_min`).
    Not-yet-started `pending` tasks roll their `planned_start_min` / `planned_end_min` / `planned_node_id` forward
    to the latest empirically-calibrated forecast; the baseline locks the moment a task actually starts.
    """
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}
    ranks = _upward_ranks(tasks, nodes, speed_scale, history_medians)
    child_max = _child_max_ranks(tasks, ranks)
    node_exclusive = {tid: _is_node_exclusive(tasks[tid], nodes) for tid in tasks}

    # Track per-node concurrency lanes only for enabled nodes (historical detached nodes handled safely)
    lanes: dict[str, list[float]] = {n.id: [now_min] * n.max_concurrent for n in cfg.nodes if n.enabled}
    result: dict[str, ScheduledSlot] = {}

    if fixed_slots:
        for tid, sl in fixed_slots.items():
            if sl.status != "pending":
                copied = sl.model_copy(deep=True)
                if copied.planned_start_min is None:
                    copied.planned_start_min = copied.start_min
                if copied.planned_end_min is None:
                    copied.planned_end_min = copied.end_min
                if copied.planned_node_id is None:
                    copied.planned_node_id = copied.node_id
                result[tid] = copied
                if sl.status in ("running", "paused"):
                    est_end = max(now_min + 0.5, sl.end_min)
                    copied.end_min = round(est_end, 2)
                    if copied.planned_end_min is not None and copied.planned_start_min is not None:
                        copied.live_delta_min = round(
                            (copied.end_min - copied.start_min) - (copied.planned_end_min - copied.planned_start_min),
                            1,
                        )
                    if copied.segments:
                        for seg in copied.segments:
                            if seg.node_id in lanes:
                                nl = lanes[seg.node_id]
                                idx = nl.index(min(nl))
                                nl[idx] = max(nl[idx], seg.end_min)
                    elif sl.node_id in lanes:
                        node_lanes = lanes[sl.node_id]
                        idx = node_lanes.index(min(node_lanes))
                        node_lanes[idx] = max(node_lanes[idx], est_end)
                elif sl.status in ("done", "failed", "skipped"):
                    if sl.status == "done" and copied.progress_pct is None:
                        copied.progress_pct = 100.0
                    if copied.planned_end_min is not None and copied.planned_start_min is not None:
                        copied.live_delta_min = round(
                            (copied.end_min - copied.start_min) - (copied.planned_end_min - copied.planned_start_min),
                            1,
                        )
                    if copied.segments:
                        for seg in copied.segments:
                            if seg.node_id in lanes:
                                nl = lanes[seg.node_id]
                                idx = nl.index(min(nl))
                                nl[idx] = max(nl[idx], seg.end_min)
                    elif sl.node_id in lanes:
                        node_lanes = lanes[sl.node_id]
                        idx = node_lanes.index(min(node_lanes))
                        node_lanes[idx] = max(node_lanes[idx], sl.end_min)

    pending_ids = [tid for tid in tasks if tid not in result]
    base_lanes = {nid: list(lv) for nid, lv in lanes.items()}
    base_result = {tid: sl.model_copy(deep=True) for tid, sl in result.items()}

    def _earliest_insertion_slot(
        busy: list[tuple[float, float]], floor_min: float, dep_ready: float, dur: float
    ) -> tuple[float, float]:
        """Find the earliest non-overlapping `[start, start + dur]` slot on a lane at or after `max(floor_min, dep_ready)`."""
        cur = max(floor_min, dep_ready)
        for b_start, b_end in busy:
            if b_end <= cur + 1e-9:
                continue
            if cur + dur <= b_start + 1e-6:
                return cur, cur + dur
            if b_end > cur:
                cur = b_end
        return cur, cur + dur

    def _make_pending_slot(t: DagTaskConfig, chosen_node: str, start: float, eft: float, dur: float) -> ScheduledSlot:
        # Pending (not-yet-started) tasks continuously recalibrate their planned start/end/node directly
        # to the live forecast (`r_start -> r_end`) so ahead-of-schedule runs pull pending PLAN bars forward
        # instead of leaving them stranded behind an upstream task's stale locked launch tail.
        r_start = round(start, 2)
        r_end = round(eft, 2)
        return ScheduledSlot(
            task_id=t.id,
            name=t.name,
            role=t.role,
            workload=t.workload,
            node_id=chosen_node,
            start_min=r_start,
            end_min=r_end,
            est_min=round(dur, 2),
            planned_start_min=r_start,
            planned_end_min=r_end,
            planned_node_id=chosen_node,
            progress_pct=0.0,
            live_delta_min=0.0,
            status="pending",
        )

    def _simulate_heft_assign(forced_nodes: dict[str, str] | None) -> dict[str, str]:
        """Assign pending tasks to nodes via insertion-based HEFT (backfilling earlier lane gaps)."""
        sim_busy: dict[str, list[list[tuple[float, float]]]] = {
            nid: [[] for _ in lv] for nid, lv in base_lanes.items()
        }
        sim_res = {tid: sl.model_copy(deep=True) for tid, sl in base_result.items()}
        assign: dict[str, str] = {}
        rem = set(pending_ids)
        while rem:
            ready = [tid for tid in rem if all(dep in sim_res for dep in tasks[tid].depends_on)]
            if not ready:
                raise ValueError("Unable to resolve DAG dependencies during scheduling.")
            ready.sort(key=lambda tid: (-ranks[tid], -tasks[tid].priority, tid))
            tid = ready[0]
            rem.remove(tid)

            t = tasks[tid]
            dep_ready = max((sim_res[d].end_min for d in t.depends_on), default=now_min)
            cands = eligible_nodes(t, nodes)

            if forced_nodes and tid in forced_nodes and forced_nodes[tid] in {n.id for n in cands}:
                cands = [nodes[forced_nodes[tid]]]
            elif (not optimize or not t.movable) and t.preferred_node and t.preferred_node in {n.id for n in cands}:
                cands = [nodes[t.preferred_node]]

            best_key: tuple[float, float, str, int] | None = None
            best_choice: tuple[float, float, str, int, float] | None = None
            for n in cands:
                dur = estimate_duration_min(t, n, nodes, speed_scale, history_medians)
                for lane_idx, floor_min in enumerate(base_lanes[n.id]):
                    start, eft = _earliest_insertion_slot(sim_busy[n.id][lane_idx], floor_min, dep_ready, dur)
                    pref_tie = 0.0 if n.id == t.preferred_node else 1e-4
                    cand_key = (eft + pref_tie, start, n.id, lane_idx)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_choice = (eft, start, n.id, lane_idx, dur)

            assert best_choice is not None
            eft, start, chosen_node, lane_idx, dur = best_choice
            lane_iv = sim_busy[chosen_node][lane_idx]
            lane_iv.append((start, eft))
            lane_iv.sort()
            assign[tid] = chosen_node
            sim_res[tid] = _make_pending_slot(t, chosen_node, start, eft, dur)
        return assign

    def _simulate_work_conserving(assign: dict[str, str]) -> tuple[float, float, dict[str, ScheduledSlot]]:
        """Simulate a fixed node placement with work-conserving event-driven dispatch matching `run()`.

        Whenever any node frees up and has at least one dependency-ready task assigned to it, that node
        immediately dispatches the highest-rank ready task instead of sitting idle for a higher-rank task
        whose cross-node dependency has not finished yet.
        """
        sim_lanes = {nid: list(lv) for nid, lv in base_lanes.items()}
        sim_res = {tid: sl.model_copy(deep=True) for tid, sl in base_result.items()}
        rem = set(pending_ids)
        while rem:
            ready = [tid for tid in rem if all(dep in sim_res for dep in tasks[tid].depends_on)]
            if not ready:
                raise ValueError("Unable to resolve DAG dependencies during scheduling.")
            best_tid: str | None = None
            best_key: tuple[float, int, int, float, int, str] | None = None
            best_info: tuple[str, int, float, float, float] | None = None
            for tid in ready:
                t = tasks[tid]
                chosen_node = assign[tid]
                n = nodes[chosen_node]
                dur = estimate_duration_min(t, n, nodes, speed_scale, history_medians)
                dep_ready = max((sim_res[d].end_min for d in t.depends_on), default=now_min)
                lane_idx = sim_lanes[chosen_node].index(min(sim_lanes[chosen_node]))
                start = max(dep_ready, sim_lanes[chosen_node][lane_idx])
                eft = start + dur
                # Advance to the earliest moment any node can start any ready task. Among tasks ready at the
                # same timestamp, prioritize deeper downstream fan-out chains first, then node-exclusive tasks
                # ahead of movable multi-node tasks (keeping movable tasks available for work-stealing by faster
                # peers), then highest upward rank.
                cand_key = (
                    round(start, 4),
                    -int(child_max[tid] // 1.0),
                    0 if node_exclusive[tid] else 1,
                    -ranks[tid],
                    -t.priority,
                    tid,
                )
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_tid = tid
                    best_info = (chosen_node, lane_idx, start, eft, dur)

            assert best_tid is not None and best_info is not None
            rem.remove(best_tid)
            t = tasks[best_tid]
            chosen_node, lane_idx, start, eft, dur = best_info
            sim_lanes[chosen_node][lane_idx] = eft
            sim_res[best_tid] = _make_pending_slot(t, chosen_node, start, eft, dur)

        ms_val = round(max((s.end_min for s in sim_res.values()), default=0.0), 2)
        node_ends = [max(v) for v in sim_lanes.values() if v]
        skew_val = round((max(node_ends) - min(node_ends)) if len(node_ends) > 1 else 0.0, 2)
        return ms_val, skew_val, sim_res

    def _simulate(forced_nodes: dict[str, str] | None) -> tuple[float, float, dict[str, ScheduledSlot]]:
        if forced_nodes is not None and all(
            tid in forced_nodes and forced_nodes[tid] in {n.id for n in eligible_nodes(tasks[tid], nodes)}
            for tid in pending_ids
        ):
            return _simulate_work_conserving(forced_nodes)
        chosen_assign = _simulate_heft_assign(forced_nodes)
        return _simulate_work_conserving(chosen_assign)

    pinned_pending: dict[str, str] | None = None
    if preserve_pending_nodes and fixed_slots:
        pinned_pending = {tid: fixed_slots[tid].node_id for tid in pending_ids if tid in fixed_slots}
    best_ms, best_skew, result = _simulate(pinned_pending)

    # Polish greedy HEFT with fast 1-move & 2-swap local search so heterogeneous tasks never get stuck in a local min
    has_auto_tasks = any(tasks[tid].movable and not tasks[tid].preferred_node for tid in pending_ids)
    if not preserve_pending_nodes and (optimize or has_auto_tasks) and len(pending_ids) >= 2:
        movable_pending = [
            tid
            for tid in pending_ids
            if tasks[tid].movable
            and (optimize or not tasks[tid].preferred_node)
            and len(eligible_nodes(tasks[tid], nodes)) > 1
        ]
        if movable_pending:
            elig_map = {tid: [n.id for n in eligible_nodes(tasks[tid], nodes)] for tid in movable_pending}
            best_assign = {tid: result[tid].node_id for tid in pending_ids}

            def _obj(ms_v: float, sk_v: float, assign: dict[str, str]) -> tuple[float, float, int]:
                non_pref = sum(1 for k, nid in assign.items() if tasks[k].preferred_node and nid != tasks[k].preferred_node)
                return (ms_v, sk_v, non_pref)

            best_score = _obj(best_ms, best_skew, best_assign)
            # Also seed with preferred_node placement and existing fixed_slots pending placement so
            # local search is guaranteed never to regress makespan vs keeping the prior placement.
            extra_seeds: list[dict[str, str]] = []
            pref_seed: dict[str, str] = {}
            for tid in pending_ids:
                pref_n = tasks[tid].preferred_node
                elig_ids = {n.id for n in eligible_nodes(tasks[tid], nodes)}
                pref_seed[tid] = pref_n if (pref_n is not None and pref_n in elig_ids) else best_assign[tid]
            extra_seeds.append(pref_seed)
            if fixed_slots:
                prev_seed: dict[str, str] = {}
                for tid in pending_ids:
                    elig_ids = {n.id for n in eligible_nodes(tasks[tid], nodes)}
                    prev_n = fixed_slots[tid].node_id if tid in fixed_slots else None
                    prev_seed[tid] = prev_n if (prev_n is not None and prev_n in elig_ids) else best_assign[tid]
                extra_seeds.append(prev_seed)
            for seed in extra_seeds:
                if seed != best_assign:
                    p_ms, p_sk, p_res = _simulate(seed)
                    p_sc = _obj(p_ms, p_sk, seed)
                    if p_sc < best_score:
                        best_ms, best_skew, result, best_assign, best_score = p_ms, p_sk, p_res, seed, p_sc

            for _ in range(3):
                improved = False
                # Single-task moves
                for tid in movable_pending:
                    cur_n = best_assign[tid]
                    for cand_n in elig_map[tid]:
                        if cand_n == cur_n:
                            continue
                        trial = dict(best_assign)
                        trial[tid] = cand_n
                        t_ms, t_sk, t_res = _simulate(trial)
                        t_sc = _obj(t_ms, t_sk, trial)
                        if t_sc < best_score:
                            best_ms, best_skew, result, best_assign, best_score = t_ms, t_sk, t_res, trial, t_sc
                            improved = True
                # Pairwise node swaps
                for i in range(len(movable_pending)):
                    t1 = movable_pending[i]
                    for j in range(i + 1, len(movable_pending)):
                        t2 = movable_pending[j]
                        n1, n2 = best_assign[t1], best_assign[t2]
                        if n1 == n2 or n2 not in elig_map[t1] or n1 not in elig_map[t2]:
                            continue
                        trial = dict(best_assign)
                        trial[t1], trial[t2] = n2, n1
                        t_ms, t_sk, t_res = _simulate(trial)
                        t_sc = _obj(t_ms, t_sk, trial)
                        if t_sc < best_score:
                            best_ms, best_skew, result, best_assign, best_score = t_ms, t_sk, t_res, trial, t_sc
                            improved = True
                if not improved:
                    break

    slots = sorted(result.values(), key=lambda s: (s.start_min, s.end_min, s.task_id))
    makespan = best_ms

    # Reset stale critical-path flags (from copied fixed_slots) and trace ONLY the true live critical path
    for s in slots:
        s.on_critical_path = False
    slot_map = {s.task_id: s for s in slots}
    if slots:
        # Visited guard: skipped / already-done tasks sit at 0.0->0.0 and are mutual tight predecessors on
        # their node, so a walk that may step between them would otherwise circle forever (two or more per node).
        cur = max(slots, key=lambda s: s.end_min)
        seen: set[str] = set()
        while cur is not None and cur.task_id not in seen:
            seen.add(cur.task_id)
            cur.on_critical_path = True
            t = tasks[cur.task_id]
            pred_cands: list[ScheduledSlot] = [slot_map[d] for d in t.depends_on if d in slot_map]
            # Also include preceding slot on the same node if it directly constrained cur.start_min
            same_node = [
                s
                for s in slots
                if s.node_id == cur.node_id and s.task_id != cur.task_id and s.end_min <= cur.start_min + 0.05
            ]
            if same_node:
                pred_cands.append(max(same_node, key=lambda s: s.end_min))
            tight = [p for p in pred_cands if abs(p.end_min - cur.start_min) <= 0.15]
            cur = max(tight, key=lambda s: s.end_min) if tight else None

    return slots, makespan


# ---------------------------------------------------------------------------
# Placement Audit & Adaptive Rebalancer
# ---------------------------------------------------------------------------


def audit_placement(
    cfg: MultiNodeTopologyConfig,
    *,
    speed_scale: dict[str, float] | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    """Compare configured (preferred_node) placement vs HEFT optimal placement across active nodes."""
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}
    cur_slots, cur_ms = compute_schedule(cfg, optimize=False, speed_scale=speed_scale, history_medians=history_medians)
    opt_slots, opt_ms = compute_schedule(cfg, optimize=True, speed_scale=speed_scale, history_medians=history_medians)

    cur_map = {s.task_id: s for s in cur_slots}
    opt_map = {s.task_id: s for s in opt_slots}
    findings: list[PlacementFinding] = []
    for t in cfg.tasks:
        cs, os_ = cur_map[t.id], opt_map[t.id]
        el = eligible_nodes(t, nodes)
        if not t.movable or len(el) == 1:
            verdict = "PINNED"
            reason = f"Pinned to {cs.node_id} (requires={t.requires}, movable={t.movable})"
        elif not t.preferred_node:
            verdict = "AUTO"
            reason = f"Dynamic HEFT -> {os_.node_id} ({os_.est_min:.1f}m, {t.workload})"
        elif cs.node_id == os_.node_id:
            verdict = "OPTIMAL"
            reason = f"Best EFT on {cs.node_id} ({cs.est_min:.1f}m, {t.workload})"
        else:
            verdict = "SUBOPTIMAL"
            delta_end = cs.end_min - os_.end_min
            reason = (
                f"Move {cs.node_id} ({cs.est_min:.1f}m, ends {cs.end_min:.1f}m) -> "
                f"{os_.node_id} ({os_.est_min:.1f}m, ends {os_.end_min:.1f}m; "
                f"{'saves ' + f'{delta_end:.1f}m finish' if delta_end > 0 else 'unblocks critical path on ' + cs.node_id})"
            )
        findings.append(
            PlacementFinding(
                task_id=t.id,
                current_node=cs.node_id,
                optimal_node=os_.node_id,
                current_est_min=cs.est_min,
                optimal_est_min=os_.est_min,
                verdict=verdict,
                reason=reason,
            )
        )

    def _node_stats(slots: list[ScheduledSlot], ms: float) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for nid in nodes:
            ns = [s for s in slots if s.node_id == nid]
            busy = sum(s.end_min - s.start_min for s in ns)
            end = max((s.end_min for s in ns), default=0.0)
            out[nid] = {
                "tasks": float(len(ns)),
                "busy_min": round(busy, 1),
                "end_min": round(end, 1),
                "util_pct": round(100.0 * busy / max(1e-6, ms), 1),
            }
        return out

    cur_ns = _node_stats(cur_slots, cur_ms)
    opt_ns = _node_stats(opt_slots, opt_ms)
    cur_ends = [v["end_min"] for v in cur_ns.values() if v["tasks"] > 0]
    opt_ends = [v["end_min"] for v in opt_ns.values() if v["tasks"] > 0]
    return {
        "current_makespan_min": cur_ms,
        "optimal_makespan_min": opt_ms,
        "saved_min": round(cur_ms - opt_ms, 2),
        "current_skew_min": round((max(cur_ends) - min(cur_ends)) if len(cur_ends) > 1 else 0.0, 1),
        "optimal_skew_min": round((max(opt_ends) - min(opt_ends)) if len(opt_ends) > 1 else 0.0, 1),
        "current_nodes": cur_ns,
        "optimal_nodes": opt_ns,
        "findings": findings,
        "current_slots": cur_slots,
        "optimal_slots": opt_slots,
        "tasks": tasks,
    }


def _descendant_ids(cfg: MultiNodeTopologyConfig, target_id: str) -> set[str]:
    children: dict[str, list[str]] = defaultdict(list)
    for t in cfg.tasks:
        for d in t.depends_on:
            children[d].append(t.id)
    seen: set[str] = set()
    stack = list(children[target_id])
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(children[cur])
    return seen


def _ancestor_ids(cfg: MultiNodeTopologyConfig, target_id: str) -> set[str]:
    tasks = {t.id: t for t in cfg.tasks}
    target = tasks.get(target_id)
    if target is None:
        return set()
    seen: set[str] = set()
    stack = list(target.depends_on)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        ct = tasks.get(cur)
        if ct is not None:
            stack.extend(ct.depends_on)
    return seen


def _update_ewma_speed_scales(
    scales: dict[str, float],
    wl_scales: dict[str, float],
    node_id: str,
    workload: str,
    orig_est: float,
    actual_min: float,
    *,
    role: str = "",
) -> float:
    """Update per-node & per-(node,workload) EWMA drift multipliers with single-task outlier clamping.

    Keeps `io_cpu`, `train`, and cached `data` fast-passes isolated so a 3-second file verification or
    cache-hit shard check can never distort GPU training or inference speed scales.
    """
    raw_ratio = actual_min / max(0.1, orig_est)
    drift_pct = round(100.0 * (raw_ratio - 1.0), 1)
    # Ignore cached idempotent `data` fast-passes on GPU workloads so they never crush GPU eval scales.
    if role == "data" and workload != "io_cpu" and actual_min < 1.0:
        return drift_pct
    # Clamp single-task outlier ratios so one mis-sized benchmark cannot explode node_workload_scale and ping-pong tasks.
    clamped_ratio = min(2.25, max(0.40, raw_ratio))
    wl_key = f"{node_id}:{workload}"
    prev_wl = wl_scales.get(wl_key, 1.0 if workload in ("train", "io_cpu") else scales.get(node_id, 1.0))
    prev_node = scales.get(node_id, 1.0)
    if orig_est >= 1.0:
        new_wl = 0.50 * prev_wl + 0.50 * (prev_wl * clamped_ratio)
        wl_scales[wl_key] = round(min(4.0, max(0.25, new_wl)), 3)
        if role != "data" and workload in ("compute_heavy", "memory_heavy") and orig_est >= 2.0:
            new_node = 0.65 * prev_node + 0.35 * (prev_node * clamped_ratio)
            scales[node_id] = round(min(4.0, max(0.25, new_node)), 3)
    return drift_pct


def rebalance_schedule(
    cfg: MultiNodeTopologyConfig,
    state: ScheduleRunState,
    *,
    trigger_task: str | None = None,
    actual_min: float | None = None,
    now_min: float | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
    auto_advance_past: bool = False,
    reason: str = "drift",
) -> tuple[ScheduleRunState, RebalanceEvent]:
    """Recalibrate node speed from observed duration and/or re-optimize pending tasks across updated topology."""
    old_map = {s.task_id: s.model_copy(deep=True) for s in state.slots}
    old_ms = state.makespan_min
    init_ms = (
        state.initial_makespan_min
        if state.initial_makespan_min is not None
        else (state.rebalance_events[0].old_makespan_min if state.rebalance_events else old_ms)
    )
    scales = dict(state.node_speed_scale)
    wl_scales = dict(state.node_workload_scale)
    for n in cfg.nodes:
        scales.setdefault(n.id, 1.0)
    combined_scales = {**scales, **wl_scales}

    if trigger_task is not None:
        if trigger_task not in old_map:
            raise ValueError(f"Unknown task {trigger_task!r} in schedule state.")
        if actual_min is None:
            raise ValueError("`actual_min` is required when `trigger_task` is specified.")

        trig = old_map[trigger_task]
        orig_est = max(0.1, trig.est_min)

        trig.status = "done"
        trig.actual_min = round(actual_min, 2)
        trig.end_min = round(trig.start_min + actual_min, 2)
        trig.progress_pct = 100.0
        if trig.planned_end_min is None:
            trig.planned_end_min = round(trig.start_min + orig_est, 2)
        if trig.planned_start_min is None:
            trig.planned_start_min = trig.start_min
        if trig.planned_node_id is None:
            trig.planned_node_id = trig.node_id
        trig.live_delta_min = round((trig.end_min - trig.start_min) - (trig.planned_end_min - trig.planned_start_min), 1)
        trig.exit_code = 0 if trig.exit_code is None else trig.exit_code
        trig.finished_at = trig.finished_at or _utc_now()
        eff_now = trig.end_min if now_min is None else now_min

        if auto_advance_past:
            ancestors = _ancestor_ids(cfg, trigger_task)
            descendants = _descendant_ids(cfg, trigger_task)
            for tid in ancestors:
                sl = old_map[tid]
                if sl.status == "pending":
                    sl.status = "done"
                    sl.actual_min = sl.est_min
                    sl.exit_code = 0
            tasks = {t.id: t for t in cfg.tasks}
            changed = True
            while changed:
                changed = False
                for tid, sl in old_map.items():
                    if sl.status != "pending" or tid in descendants:
                        continue
                    # Tasks queued after `trigger_task` on the same node could not have run while trigger was busy
                    if sl.node_id == trig.node_id and sl.start_min >= trig.start_min - 1e-6:
                        continue
                    if not all(old_map[d].status == "done" for d in tasks[tid].depends_on):
                        continue
                    if sl.end_min <= eff_now + 1e-6:
                        sl.status = "done"
                        sl.actual_min = sl.est_min
                        sl.exit_code = 0
                        changed = True
                    elif sl.start_min < eff_now < sl.end_min:
                        sl.status = "running"

        drift_pct = _update_ewma_speed_scales(
            scales, wl_scales, trig.node_id, trig.workload, orig_est, actual_min, role=trig.role
        )
        wl_key = f"{trig.node_id}:{trig.workload}"
        if wl_key in wl_scales:
            combined_scales[wl_key] = wl_scales[wl_key]
        combined_scales[trig.node_id] = scales[trig.node_id]
        ev_trigger = trigger_task
        ev_est = round(orig_est, 2)
        ev_act = round(actual_min, 2)
    else:
        # Pure topology change (node added / dropped / went offline): re-pack all pending tasks
        done_or_run = [s for s in old_map.values() if s.status != "pending"]
        eff_now = (
            max((s.end_min for s in done_or_run if s.status == "done"), default=0.0) if now_min is None else now_min
        )
        drift_pct = 0.0
        ev_trigger = "<topology>"
        ev_est = round(old_ms, 2)
        ev_act = round(old_ms, 2)

    new_slots, new_ms = compute_schedule(
        cfg,
        optimize=True,
        speed_scale=combined_scales,
        history_medians=history_medians,
        fixed_slots=old_map,
        now_min=eff_now,
    )

    migrations: list[str] = []
    new_map = {s.task_id: s for s in new_slots}
    for tid, ns in new_map.items():
        os_ = old_map.get(tid)
        if os_ and os_.status == "pending" and os_.node_id != ns.node_id:
            migrations.append(f"{tid}: {os_.node_id} -> {ns.node_id} (end {os_.end_min:.1f}m -> {ns.end_min:.1f}m)")

    ev_reason = (
        reason
        if reason in ("drift", "work_steal", "peer_overrun", "topology_change", "node_offline", "manual")
        else "manual"
    )
    ev = RebalanceEvent(
        at_utc=_utc_now(),
        trigger_task=ev_trigger,
        reason=ev_reason,  # type: ignore[arg-type]
        est_min=ev_est,
        actual_min=ev_act,
        drift_pct=drift_pct,
        migrations=migrations,
        old_makespan_min=old_ms,
        new_makespan_min=new_ms,
    )
    updated = state.model_copy(
        update={
            "updated_utc": _utc_now(),
            "topology_name": cfg.topology.name,
            "node_speed_scale": scales,
            "node_workload_scale": wl_scales,
            "slots": new_slots,
            "rebalance_events": [*state.rebalance_events, ev],
            "makespan_min": new_ms,
            "initial_makespan_min": init_ms,
        }
    )
    return updated, ev


def maybe_rebalance_after_completion(
    cfg: MultiNodeTopologyConfig,
    state: ScheduleRunState,
    *,
    trigger_task: str,
    actual_min: float,
    now_min: float,
    history_medians: dict[tuple[str, str], float] | None = None,
    auto_rebalance: bool = True,
) -> tuple[ScheduleRunState, RebalanceEvent | None]:
    """Update EWMA scales after `trigger_task` finishes and rebalance pending tasks whenever beneficial.

    Triggers live HEFT migration on:
      1. Classic single-task drift (`abs(drift_pct) >= rebalance_drift_pct` and `abs(delta) >= rebalance_min_delta_min`),
      2. Active peer overrun (`now_min > running_slot.end_min + 0.5`) or cumulative multi-task drift whenever
         migrating pending tasks strictly reduces makespan by at least `min(1.0, rebalance_min_delta_min)` min.
    When migration is disabled or does not meaningfully improve makespan, preserves pending node assignments
    while still rolling pending planned windows forward with updated EWMA scales.
    """
    if not any(s.status == "pending" for s in state.slots):
        return state, None

    slot_map = {s.task_id: s for s in state.slots}
    sl = slot_map.get(trigger_task)
    if sl is None:
        return state, None

    orig_est = max(0.1, sl.est_min)
    drift_pct = round(100.0 * ((actual_min / orig_est) - 1.0), 1)

    scales = dict(state.node_speed_scale)
    wl_scales = dict(state.node_workload_scale)
    _update_ewma_speed_scales(
        scales,
        wl_scales,
        sl.node_id,
        sl.workload,
        orig_est,
        actual_min,
        role=sl.role,
    )
    combined = {**scales, **wl_scales}
    fixed_map = {s.task_id: s for s in state.slots}
    keep_slots, keep_ms = compute_schedule(
        cfg,
        optimize=False,
        speed_scale=combined,
        history_medians=history_medians,
        fixed_slots=fixed_map,
        now_min=now_min,
        preserve_pending_nodes=True,
    )
    keep_state = state.model_copy(
        update={
            "updated_utc": _utc_now(),
            "node_speed_scale": scales,
            "node_workload_scale": wl_scales,
            "slots": keep_slots,
            "makespan_min": keep_ms,
        }
    )
    if not auto_rebalance:
        return keep_state, None

    drift_triggered = (
        abs(drift_pct) / 100.0 >= cfg.topology.rebalance_drift_pct
        and abs(actual_min - orig_est) >= cfg.topology.rebalance_min_delta_min
    )
    peer_overrun = any(s.status == "running" and now_min > s.end_min + 0.5 for s in state.slots)
    reason = "drift" if drift_triggered else ("peer_overrun" if peer_overrun else "drift")

    cand_state, cand_ev = rebalance_schedule(
        cfg,
        state,
        trigger_task=trigger_task,
        actual_min=actual_min,
        now_min=now_min,
        history_medians=history_medians,
        reason=reason,
    )
    min_improve = min(1.0, cfg.topology.rebalance_min_delta_min) if cfg.topology.rebalance_min_delta_min > 0 else 0.5
    saved_vs_keep = keep_ms - cand_ev.new_makespan_min
    if drift_triggered or (cand_ev.migrations and saved_vs_keep >= min_improve):
        if not drift_triggered:
            cand_ev = cand_ev.model_copy(update={"old_makespan_min": keep_ms})
            cand_state = cand_state.model_copy(
                update={"rebalance_events": [*cand_state.rebalance_events[:-1], cand_ev]}
            )
        return cand_state, cand_ev
    return keep_state, None


def select_work_steal_candidate(
    cfg: MultiNodeTopologyConfig,
    state: ScheduleRunState,
    *,
    idle_node_id: str,
    done_ids: set[str],
    active_by_node: dict[str, int],
    now_min: float,
    speed_scale: dict[str, float] | None = None,
    history_medians: dict[tuple[str, str], float] | None = None,
    min_gain_min: float = 0.25,
) -> tuple[ScheduledSlot, float, float, float] | None:
    """Pick the best movable dependency-ready pending task for an idle node to steal from a busy/offline peer.

    Returns `(slot, est_on_idle, eft_on_idle, eft_on_other)` only when running `slot` right now on `idle_node_id`
    finishes strictly earlier (by at least `min_gain_min`) than waiting for its currently assigned node.
    This prevents slow nodes from sabotaging short tasks queued on an almost-free fast GPU while allowing idle
    fast GPUs (or idle slow GPUs facing a large fast-GPU backlog) to eliminate stranded idle gaps.
    """
    nodes = {n.id: n for n in cfg.nodes}
    if idle_node_id not in nodes or not nodes[idle_node_id].enabled:
        return None
    idle_node = nodes[idle_node_id]
    if active_by_node.get(idle_node_id, 0) >= idle_node.max_concurrent:
        return None

    tasks = {t.id: t for t in cfg.tasks}
    ranks = _upward_ranks(tasks, nodes, speed_scale, history_medians)
    child_max = _child_max_ranks(tasks, ranks)

    best_key: tuple[int, float, float, str] | None = None
    best_res: tuple[ScheduledSlot, float, float, float] | None = None
    for sl in state.slots:
        if sl.status != "pending" or sl.node_id == idle_node_id:
            continue
        t = tasks.get(sl.task_id)
        if t is None or not t.movable:
            continue
        if not all(d in done_ids for d in t.depends_on):
            continue
        if idle_node_id not in {n.id for n in eligible_nodes(t, nodes)}:
            continue

        other_nid = sl.node_id
        other_enabled = other_nid in nodes and nodes[other_nid].enabled
        if other_enabled and active_by_node.get(other_nid, 0) < nodes[other_nid].max_concurrent:
            # Peer is also idle right now; only steal if `idle_node_id` itself is strictly faster.
            other_free_at = now_min
        elif other_enabled:
            running_ends = [
                max(now_min + 0.5, s.end_min)
                for s in state.slots
                if s.status == "running" and s.node_id == other_nid
            ]
            other_free_at = min(running_ends) if running_ends else (now_min + 0.5)
        else:
            other_free_at = float("inf")

        est_idle = estimate_duration_min(t, idle_node, nodes, speed_scale, history_medians)
        eft_idle = round(now_min + est_idle, 2)
        if not other_enabled:
            eft_other = float("inf")
            gain = float("inf")
        else:
            est_other = estimate_duration_min(t, nodes[other_nid], nodes, speed_scale, history_medians)
            other_start = max(other_free_at, sl.start_min)
            eft_other = round(other_start + est_other, 2)
            gain = eft_other - eft_idle

        if gain < min_gain_min:
            continue
        cand_key = (-int(child_max[t.id] // 1.0), -gain, -ranks[t.id], t.id)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_res = (sl, est_idle, eft_idle, eft_other)
    return best_res


# ---------------------------------------------------------------------------
# Rendering helpers (ASCII Gantt, Wall-Clock ETA, Audit, Timeline & History)
# ---------------------------------------------------------------------------


def _render_gantt(cfg: MultiNodeTopologyConfig, slots: list[ScheduledSlot], makespan: float, width: int = 54) -> str:
    plan_ms = max((s.planned_end_min if s.planned_end_min is not None else s.end_min for s in slots), default=makespan)
    span = max(1.0, makespan, plan_ms)
    drift_ms = round(makespan - plan_ms, 1)
    drift_tag = f" (drift {drift_ms:+.1f}m vs plan {plan_ms:.0f}m)" if abs(drift_ms) >= 0.5 else ""
    lines = [f" Plan vs Live Progress Overlap Gantt (0m -> {span:.0f}m / {span / 60:.2f}h){drift_tag}:"]
    active_ids = [n.id for n in cfg.nodes if n.enabled]
    extra_ids = sorted({s.node_id for s in slots if s.node_id not in active_ids})
    has_drift_or_prog = any(
        s.status in ("done", "running")
        or (s.live_delta_min is not None and abs(s.live_delta_min) >= 0.5)
        or (s.planned_node_id is not None and s.planned_node_id != s.node_id)
        for s in slots
    )
    for nid in [*active_ids, *extra_ids]:
        lbl = f"{nid}*" if nid in extra_ids else nid
        # 1) Baseline plan track (if any progress or drift exists)
        if has_drift_or_prog:
            p_ns = [s for s in slots if (s.planned_node_id or s.node_id) == nid]
            p_bar = [" "] * width
            for s in p_ns:
                ps = s.planned_start_min if s.planned_start_min is not None else s.start_min
                pe = s.planned_end_min if s.planned_end_min is not None else s.end_min
                lo = min(width - 1, max(0, int((ps / span) * width)))
                hi = min(width, max(lo + 1, int((pe / span) * width)))
                for i in range(lo, hi):
                    p_bar[i] = "."
            p_busy = sum((s.planned_end_min or s.end_min) - (s.planned_start_min or s.start_min) for s in p_ns)
            lines.append(f"  {lbl:9s} plan|{''.join(p_bar)}| {p_busy:5.0f}m")

        # 2) Live / actual progress overlap track
        ns = sorted((s for s in slots if s.node_id == nid), key=lambda s: s.start_min)
        bar = [" "] * width
        for s in ns:
            lo = min(width - 1, max(0, int((s.start_min / span) * width)))
            hi = min(width, max(lo + 1, int((s.end_min / span) * width)))
            p_end = s.planned_end_min if s.planned_end_min is not None else s.end_min
            p_hi = min(width, max(lo + 1, int((p_end / span) * width)))
            # Mark saved/early slack with ':' if task finished/projects earlier than planned on same node
            if (s.planned_node_id or s.node_id) == nid and s.end_min + 0.5 < p_end:
                for i in range(hi, p_hi):
                    if bar[i] == " ":
                        bar[i] = ":"
            if s.status == "done":
                for i in range(lo, hi):
                    bar[i] = (
                        "!"
                        if ((s.planned_node_id or s.node_id) == nid and i >= p_hi and s.end_min > p_end + 0.5)
                        else "#"
                    )
            elif s.status == "running":
                pct = s.progress_pct if s.progress_pct is not None else 0.0
                prog_end = s.start_min + (s.end_min - s.start_min) * (pct / 100.0)
                mid = min(hi, max(lo, int((prog_end / span) * width)))
                for i in range(lo, mid):
                    bar[i] = "#"
                if mid < hi:
                    bar[mid] = ">"
                for i in range(mid + 1, hi):
                    bar[i] = (
                        "!"
                        if ((s.planned_node_id or s.node_id) == nid and i >= p_hi and s.end_min > p_end + 0.5)
                        else "="
                    )
            elif s.status == "failed":
                for i in range(lo, hi):
                    bar[i] = "X"
            else:
                ch = "*" if s.on_critical_path else "="
                ms_hi = min(width, max(0, int((plan_ms / span) * width)))
                for i in range(lo, hi):
                    bar[i] = "!" if (i >= ms_hi and makespan > plan_ms + 0.5) else ch
        busy = sum(s.end_min - s.start_min for s in ns)
        util = 100.0 * busy / span
        row_tag = f"{lbl:9s} live" if has_drift_or_prog else f"{lbl:14s}"
        lines.append(f"  {row_tag}|{''.join(bar)}| {busy:5.0f}m ({util:3.0f}%)")
    lines.append("  Legend: [.]plan [#]done/elapsed [>]now [*=]remaining [!]overrun [:]early-saved [X]fail")
    return "\n".join(lines)


def _print_schedule_view(
    cfg: MultiNodeTopologyConfig,
    slots: list[ScheduledSlot],
    makespan: float,
    *,
    title: str,
    speed_scale: dict[str, float] | None = None,
) -> None:
    now = datetime.now()
    eta_wall = now + timedelta(minutes=makespan)
    budget_min = cfg.topology.max_hours * 60.0
    typer.echo("================================================================================")
    typer.echo(f" {title}: {cfg.topology.name} ({cfg.topology.mode})")
    typer.echo("================================================================================")
    for n in cfg.nodes:
        sc = (speed_scale or {}).get(n.id, 1.0)
        state_lbl = "ACTIVE" if n.enabled else "DISABLED"
        typer.echo(
            f" Node {n.id:10s} [{state_lbl:8s}]: {n.label} | {n.mem_gib:.0f} GiB, {n.bw_gbs:.0f} GB/s | "
            f"compute={n.compute_speed:.2f}x mem={n.memory_path_speed:.2f}x drift_scale={sc:.2f}x"
        )
    typer.echo("--------------------------------------------------------------------------------")
    typer.echo(
        f" {'task_id':18s} | {'node':10s} | {'status':7s} | {'window (m)':15s} | {'wall ETA':11s} | {'dur':6s} | notes"
    )
    typer.echo("--------------------------------------------------------------------------------")
    for s in sorted(slots, key=lambda x: (x.start_min, x.task_id)):
        t_lo = (now + timedelta(minutes=s.start_min)).strftime("%H:%M")
        t_hi = (now + timedelta(minutes=s.end_min)).strftime("%H:%M")
        dur_str = f"{s.actual_min:.1f}m" if s.actual_min is not None else f"{s.est_min:.1f}m"
        crit = "[CRIT]" if s.on_critical_path else "      "
        typer.echo(
            f" {s.task_id:18s} | {s.node_id:10s} | {s.status:7s} | "
            f"{s.start_min:6.1f}->{s.end_min:<6.1f} | {t_lo}->{t_hi} | {dur_str:>6s} | {crit} {s.workload}"
        )
    typer.echo("--------------------------------------------------------------------------------")
    typer.echo(_render_gantt(cfg, slots, makespan))
    typer.echo("--------------------------------------------------------------------------------")
    fits = "FITS" if makespan <= budget_min else "EXCEEDS"
    typer.echo(
        f" Makespan : {makespan:.1f} min ({makespan / 60:.2f} h) -> ETA {eta_wall.strftime('%Y-%m-%d %H:%M')} "
        f"({fits} {cfg.topology.max_hours:.1f}h budget)"
    )
    typer.echo("================================================================================")


# ---------------------------------------------------------------------------
# Node Command Execution (Local or SSH)
# ---------------------------------------------------------------------------


def _abort_active_runs(
    active_runs: dict[str, tuple[subprocess.Popen[Any], str | None, str | None]],
    proc_lock: threading.Lock,
) -> list[str]:
    """Terminate all in-flight local and remote SSH sibling task trees immediately on hard DAG failure."""
    with proc_lock:
        snapshot = list(active_runs.items())
    killed: list[str] = []
    ssh_bin = resolve_ssh_bin()
    for tid, (proc, ssh_host, remote_pid_file) in snapshot:
        killed.append(tid)
        if ssh_host and remote_pid_file:
            kill_cmd = (
                f"bash -c 'if [ -f {remote_pid_file} ]; then "
                f"kt() {{ for c in $(pgrep -P \"$1\" 2>/dev/null); do kt \"$c\"; done; kill -\"$2\" \"$1\" 2>/dev/null || true; }}; "
                f"p=$(cat {remote_pid_file}); kt \"$p\" TERM; sleep 0.5; kt \"$p\" KILL; rm -f {remote_pid_file}; fi'"
            )
            with contextlib.suppress(Exception):
                run_capture([ssh_bin, "-o", "BatchMode=yes", ssh_host, kill_cmd], timeout_s=10.0)
        with contextlib.suppress(Exception):
            kill_tree(proc)
    return killed


def _run_on_node(
    node: NodeProfile,
    cmd_str: str,
    env_extra: dict[str, str],
    *,
    dry_run: bool,
    task_id: str = "",
    run_name: str = "",
    active_runs: dict[str, tuple[subprocess.Popen[Any], str | None, str | None]] | None = None,
    proc_lock: threading.Lock | None = None,
    abort_event: threading.Event | None = None,
) -> int:
    if dry_run:
        return 0
    if abort_event is not None and abort_event.is_set():
        return 130
    mode, detail, _ = resolve_node_transport(node)
    if mode == "offline":
        typer.echo(f"[schedule] Node '{node.id}' is offline/unavailable ({detail}).", err=True)
        return 2
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    ssh_host: str | None = None
    remote_pid_file: str | None = None
    if mode == "ssh":
        ssh_host = detail
        exports = " ".join(f"{k}={json.dumps(v)}" for k, v in env_extra.items())
        inner_sh = (
            f'export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$PATH"; '
            f"export UV_NO_SYNC=1; "
            f"{('export ' + exports + '; ') if exports else ''}"
            f"cd {node.remote_workdir or '.'} && {cmd_str}"
        )
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{run_name}_{task_id}_{os.getpid()}")
        remote_pid_file = f"/tmp/rml_task_{safe_tag}.pid"
        script_body = (
            f"echo $$ > {remote_pid_file}\n"
            f'trap "rm -f {remote_pid_file}" EXIT\n'
            f"{inner_sh}\n"
        )
        b64 = base64.b64encode(script_body.encode("utf-8")).decode("ascii")
        remote_cmd = f"printf '%s' '{b64}' | base64 -d | bash"
        popen_kwargs: dict[str, Any] = {"creationflags": no_win} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen([resolve_ssh_bin(), ssh_host, remote_cmd], **popen_kwargs)
    else:
        env = dict(os.environ)
        env.update(env_extra)
        popen_kwargs = {"creationflags": no_win} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen(cmd_str, shell=True, cwd=str(REPO_ROOT), env=env, **popen_kwargs)
    reg_key = task_id or str(proc.pid)
    if active_runs is not None and proc_lock is not None:
        with proc_lock:
            active_runs[reg_key] = (proc, ssh_host, remote_pid_file)
    try:
        return proc.wait()
    finally:
        if active_runs is not None and proc_lock is not None:
            with proc_lock:
                active_runs.pop(reg_key, None)


def _append_history(rec: HistoryRecord) -> None:
    hp = _history_path()
    hp.parent.mkdir(parents=True, exist_ok=True)
    with hp.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(rec.model_dump_json() + "\n")


def resolve_topology_path(topology: Path | None, *, run_name: str | None = None) -> Path:
    """Resolve a topology TOML path without assuming any hardcoded machine or topology filename.

    Resolution order:
      1. Explicit `--topology <path>` CLI argument.
      2. `REFINEDML_TOPOLOGY` environment / `.env` setting.
      3. If `run_name` refers to a saved state file, match its `topology_name` against `configs/*.toml`.
    """
    if topology is not None:
        return resolve_path(topology)
    env_topo = get_settings().topology
    if env_topo is not None:
        return resolve_path(env_topo)
    if run_name:
        sp = _state_path(run_name)
        if sp.is_file():
            try:
                st = ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8"))
                want = (st.topology_name or "").strip()
                cfg_dir = REPO_ROOT / "configs"
                if want and cfg_dir.is_dir():
                    for cand in sorted(cfg_dir.glob("*.toml")):
                        try:
                            raw = tomllib.loads(cand.read_text(encoding="utf-8"))
                            if isinstance(raw.get("topology"), dict) and raw["topology"].get("name") == want:
                                return cand
                        except Exception:
                            continue
            except Exception:
                pass
    raise typer.BadParameter("Pass --topology <path> (or set REFINEDML_TOPOLOGY).", param_hint="--topology")


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------


@app.command()
def plan(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    run_name: Annotated[str | None, typer.Option("--run-name", help="Run identifier (required with --save-state).")] = None,
    tag: Annotated[str | None, typer.Option("--tag", help="Evaluation tag (defaults to `<run_name>0`).")] = None,
    optimize: Annotated[
        bool, typer.Option("--optimize/--no-optimize", help="Use HEFT multi-node optimization vs preferred_node.")
    ] = True,
    use_history: Annotated[
        bool, typer.Option("--use-history/--no-history", help="Calibrate estimates from runs/schedule/history.jsonl.")
    ] = True,
    drop_node: Annotated[
        list[str] | None, typer.Option("--drop-node", help="Simulate removing node(s) from the cluster (repeatable).")
    ] = None,
    add_node: Annotated[
        list[str] | None,
        typer.Option("--add-node", help="Simulate adding node(s), e.g. `id=h100,type=hopper-80g,reserve=1024` (repeatable)."),
    ] = None,
    node_var: Annotated[
        list[str] | None,
        typer.Option("--node-var", help="Override node var(s), e.g. `worker1:vram_reserve_mib=256` (repeatable)."),
    ] = None,
    var: Annotated[
        list[str] | None,
        typer.Option("--var", help="Override topology [vars] entry, e.g. `eval_pack=models/foo.basalt` (repeatable)."),
    ] = None,
    enable_tasks: Annotated[
        list[str] | None,
        typer.Option(
            "--enable-tasks",
            help="Opt-in optional task id(s) (repeatable or comma-separated), e.g. `--enable-tasks eval-swebench`.",
        ),
    ] = None,
    probe_live: Annotated[
        bool, typer.Option("--probe-live", help="Probe live hardware and auto-exclude offline/detached nodes.")
    ] = False,
    save_state: Annotated[
        bool, typer.Option("--save-state", help="Save initial plan to runs/schedule/<run_name>.state.json.")
    ] = False,
) -> None:
    """Preview multi-node schedule placement, ASCII Gantt timeline, and wall-clock ETA."""
    topo_path = resolve_topology_path(topology, run_name=run_name)
    cfg = load_multi_topology(topo_path)
    cfg, notes = apply_topology_overrides(
        cfg,
        drop_nodes=drop_node,
        add_nodes=add_node,
        node_vars=node_var,
        topo_vars=var,
        enable_tasks=enable_tasks,
        probe_live=probe_live,
    )
    for note in notes:
        typer.echo(f"[topology] {note}")
    hist = _load_history_medians(topology_name=cfg.topology.name) if use_history else {}
    emp_scales = load_empirical_speed_scales(cfg) if use_history else {}
    slots, makespan = compute_schedule(cfg, optimize=optimize, speed_scale=emp_scales, history_medians=hist)
    mode_lbl = "HEFT Optimized Plan" if optimize else "Configured Preferred-Node Plan"
    _print_schedule_view(cfg, slots, makespan, title=f"Qwen4-RefinedML {mode_lbl}", speed_scale=emp_scales)
    if save_state:
        if not run_name:
            raise typer.BadParameter("Pass --run-name when using --save-state.", param_hint="--run-name")
        eff_tag = tag or f"{run_name}0"
        st = ScheduleRunState(
            run_name=run_name,
            topology_name=cfg.topology.name,
            tag=eff_tag,
            created_utc=_utc_now(),
            updated_utc=_utc_now(),
            node_speed_scale={n.id: emp_scales.get(n.id, 1.0) for n in cfg.nodes if n.enabled},
            node_workload_scale={k: v for k, v in emp_scales.items() if ":" in k},
            slots=slots,
            makespan_min=makespan,
            initial_makespan_min=makespan,
            status="planned",
        )
        sp = _state_path(run_name)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(st.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        typer.echo(f"[schedule] Saved planned state -> {sp}")


@app.command()
def nodes(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    probe: Annotated[
        bool, typer.Option("--probe/--no-probe", help="Query live GPU utilization, memory, and wattage per node.")
    ] = True,
) -> None:
    """Inspect portable transport resolution (`LOCAL` / `SSH` / `OFFLINE`) and live cluster nodes from this host."""
    cfg = load_multi_topology(resolve_topology_path(topology))
    tels = {t.node_id: t for t in probe_all_nodes(cfg)} if probe else {}
    typer.echo("================================================================================")
    typer.echo(f" Cluster Nodes ({cfg.topology.name}) -- Controller-Agnostic Resolution")
    typer.echo("================================================================================")
    for n in cfg.nodes:
        mode, detail, gpu_idx = resolve_node_transport(n)
        typer.echo(
            f" {n.id:10s} | {mode.upper():7s} (gpu={gpu_idx}) | {n.label} | "
            f"compute={n.compute_speed:.2f}x mem={n.memory_path_speed:.2f}x | {detail}"
        )
        if probe and n.id in tels:
            t = tels[n.id]
            if t.online:
                mem_u = (t.mem_used_mib or 0.0) / 1024.0
                mem_t = (t.mem_total_mib or 0.0) / 1024.0
                pwr = f"{t.power_w:.1f}W" if t.power_w is not None else "n/a"
                util = f"{t.gpu_util_pct:.0f}%" if t.gpu_util_pct is not None else "n/a"
                typer.echo(f"            live: ONLINE | GPU {util} | MEM {mem_u:.1f}/{mem_t:.1f} GiB | {pwr}")
            else:
                typer.echo(f"            live: OFFLINE ({t.error})")
    typer.echo("================================================================================")


@app.command()
def audit(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    use_history: Annotated[
        bool, typer.Option("--use-history/--no-history", help="Use historical run durations for audit.")
    ] = True,
    drop_node: Annotated[list[str] | None, typer.Option("--drop-node")] = None,
    add_node: Annotated[list[str] | None, typer.Option("--add-node")] = None,
    node_var: Annotated[list[str] | None, typer.Option("--node-var")] = None,
    var: Annotated[list[str] | None, typer.Option("--var")] = None,
    enable_tasks: Annotated[
        list[str] | None,
        typer.Option("--enable-tasks", help="Opt-in optional task id(s), e.g. `--enable-tasks eval-swebench`."),
    ] = None,
    probe: Annotated[
        bool, typer.Option("--probe", help="Also probe live GPU utilization, memory, and power draw per node.")
    ] = False,
    probe_live: Annotated[
        bool, typer.Option("--probe-live", help="Auto-exclude offline/detached nodes before auditing.")
    ] = False,
) -> None:
    """Audit whether each step's multi-node placement is optimal and quantify time savings."""
    cfg = load_multi_topology(resolve_topology_path(topology))
    cfg, notes = apply_topology_overrides(
        cfg,
        drop_nodes=drop_node,
        add_nodes=add_node,
        node_vars=node_var,
        topo_vars=var,
        enable_tasks=enable_tasks,
        probe_live=probe_live,
    )
    for note in notes:
        typer.echo(f"[topology] {note}")
    hist = _load_history_medians(topology_name=cfg.topology.name) if use_history else {}
    emp_scales = load_empirical_speed_scales(cfg) if use_history else {}
    rep = audit_placement(cfg, speed_scale=emp_scales, history_medians=hist)
    delta_lbl = f"SAVES {rep['saved_min']:.1f} min" if rep["saved_min"] > 0.1 else "ALREADY OPTIMAL (0.0 min delta)"
    typer.echo("================================================================================")
    typer.echo(f" Placement Optimization Audit: {cfg.topology.name}")
    typer.echo("================================================================================")
    typer.echo(
        f" Configured placement : makespan {rep['current_makespan_min']:.1f}m "
        f"({rep['current_makespan_min'] / 60:.2f}h) | node skew {rep['current_skew_min']:.1f}m"
    )
    typer.echo(
        f" HEFT optimal         : makespan {rep['optimal_makespan_min']:.1f}m "
        f"({rep['optimal_makespan_min'] / 60:.2f}h) | node skew {rep['optimal_skew_min']:.1f}m"
    )
    typer.echo(f" Optimization delta   : {delta_lbl}")
    typer.echo("--------------------------------------------------------------------------------")
    typer.echo(f" {'task_id':18s} | {'verdict':10s} | {'cur -> opt':23s} | detail")
    typer.echo("--------------------------------------------------------------------------------")
    for f in rep["findings"]:
        arrow = f"{f.current_node} -> {f.optimal_node}" if f.current_node != f.optimal_node else f.current_node
        typer.echo(f" {f.task_id:18s} | {f.verdict:10s} | {arrow:23s} | {f.reason}")
    typer.echo("--------------------------------------------------------------------------------")
    typer.echo(" Node Utilization (Configured -> Optimal):")
    for nid in rep["current_nodes"]:
        c, o = rep["current_nodes"][nid], rep["optimal_nodes"][nid]
        typer.echo(
            f"  {nid:10s}: {c['busy_min']:5.1f}m ({c['util_pct']:4.1f}%, ends {c['end_min']:5.1f}m) "
            f"-> {o['busy_min']:5.1f}m ({o['util_pct']:4.1f}%, ends {o['end_min']:5.1f}m)"
        )
    if probe:
        typer.echo("--------------------------------------------------------------------------------")
        typer.echo(" Live Node Telemetry:")
        for t in probe_all_nodes(cfg):
            if not t.online:
                typer.echo(f"  {t.node_id:10s}: OFFLINE ({t.error})")
            else:
                mem_u = (t.mem_used_mib or 0.0) / 1024.0
                mem_t = (t.mem_total_mib or 0.0) / 1024.0
                pwr = f"{t.power_w:.1f}W" if t.power_w is not None else "n/a"
                util = f"{t.gpu_util_pct:.0f}%" if t.gpu_util_pct is not None else "n/a"
                extra = (
                    f" | train={t.active_train_run} ({t.active_train_step}/{t.active_train_total})"
                    if t.active_train_run
                    else ""
                )
                typer.echo(
                    f"  {t.node_id:10s}: ONLINE | GPU {util:>4s} | MEM {mem_u:5.1f}/{mem_t:5.1f} GiB | {pwr}{extra}"
                )
    typer.echo("================================================================================")


@app.command()
def rebalance(
    run_name: Annotated[str, typer.Option("--run-name", help="Run identifier (loads or creates state).")],
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    actual: Annotated[
        list[str] | None,
        typer.Option("--actual", help="Observed duration override(s) as `task_id=minutes` (repeatable)."),
    ] = None,
    drop_node: Annotated[
        list[str] | None, typer.Option("--drop-node", help="Remove/detach node(s) and re-pack pending tasks.")
    ] = None,
    add_node: Annotated[
        list[str] | None,
        typer.Option("--add-node", help="Add new node(s) mid-run (`id=...,mem=...,compute=...`) and rebalance."),
    ] = None,
    probe_live: Annotated[
        bool, typer.Option("--probe-live", help="Probe nodes and auto-evacuate pending tasks from offline nodes.")
    ] = False,
    apply_changes: Annotated[
        bool, typer.Option("--apply", help="Persist rebalanced schedule to runs/schedule/<run_name>.state.json.")
    ] = False,
) -> None:
    """Re-align remaining tasks dynamically on duration drift OR topology changes (node added/removed/offline)."""
    base_cfg = load_multi_topology(resolve_topology_path(topology, run_name=run_name))
    hist = _load_history_medians(topology_name=base_cfg.topology.name)
    sp = _state_path(run_name)
    opt_ids = {t.id for t in base_cfg.tasks if t.optional}
    if sp.is_file():
        state = ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8"))
        enabled_from_state = [s.task_id for s in state.slots if s.task_id in opt_ids]
    else:
        enabled_from_state = []
        init_cfg, _ = apply_topology_overrides(base_cfg)
        slots, ms = compute_schedule(init_cfg, optimize=True, history_medians=hist)
        state = ScheduleRunState(
            run_name=run_name,
            topology_name=init_cfg.topology.name,
            tag=run_name,
            created_utc=_utc_now(),
            updated_utc=_utc_now(),
            node_speed_scale={n.id: 1.0 for n in init_cfg.nodes if n.enabled},
            slots=slots,
            makespan_min=ms,
            initial_makespan_min=ms,
            status="running",
        )

    cfg, notes = apply_topology_overrides(
        base_cfg,
        drop_nodes=drop_node,
        add_nodes=add_node,
        enable_tasks=enabled_from_state,
        probe_live=probe_live,
    )
    for note in notes:
        typer.echo(f"[topology] {note}")

    if not actual and not notes:
        typer.echo(
            "Pass `--actual task_id=minutes` and/or `--drop-node` / `--add-node` / `--probe-live`.",
            err=True,
        )
        raise typer.Exit(code=1)

    events: list[RebalanceEvent] = []
    if actual:
        for item in actual:
            if "=" not in item:
                typer.echo(f"Invalid --actual format {item!r}; expected task_id=minutes", err=True)
                raise typer.Exit(code=1)
            tid, mins_s = item.split("=", 1)
            state, ev = rebalance_schedule(
                cfg,
                state,
                trigger_task=tid.strip(),
                actual_min=float(mins_s),
                history_medians=hist,
                auto_advance_past=True,
                reason="drift",
            )
            events.append(ev)
    if notes and not actual:
        reason = "node_offline" if probe_live else "topology_change"
        state, ev = rebalance_schedule(
            cfg,
            state,
            trigger_task=None,
            actual_min=None,
            history_medians=hist,
            reason=reason,
        )
        events.append(ev)

    for ev in events:
        if ev.trigger_task == "<topology>":
            typer.echo(
                f"[rebalance:{ev.reason}] Topology changed | "
                f"makespan {ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m"
            )
        else:
            sign = "+" if ev.drift_pct >= 0 else ""
            typer.echo(
                f"[rebalance:{ev.reason}] Trigger `{ev.trigger_task}`: est {ev.est_min:.1f}m -> actual {ev.actual_min:.1f}m "
                f"({sign}{ev.drift_pct:.1f}%) | makespan {ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m"
            )
        if ev.migrations:
            for m in ev.migrations:
                typer.echo(f"  MOVED: {m}")
        else:
            typer.echo("  (no cross-node migration needed; remaining start/ETA windows shifted cleanly)")

    _print_schedule_view(
        cfg,
        state.slots,
        state.makespan_min,
        title=f"Rebalanced Schedule ({run_name})",
        speed_scale=state.node_speed_scale,
    )
    if apply_changes:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        typer.echo(f"[rebalance] Saved updated state -> {sp}")


@app.command()
def run(
    run_name: Annotated[str, typer.Option("--run-name", help="Run identifier.")],
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    tag: Annotated[str | None, typer.Option("--tag", help="Evaluation tag (defaults to `<run_name>0`).")] = None,
    optimize: Annotated[bool, typer.Option("--optimize/--no-optimize")] = True,
    auto_rebalance: Annotated[
        bool, typer.Option("--auto-rebalance/--no-auto-rebalance", help="Auto-rebalance on duration drift.")
    ] = True,
    drop_node: Annotated[list[str] | None, typer.Option("--drop-node")] = None,
    add_node: Annotated[list[str] | None, typer.Option("--add-node")] = None,
    node_var: Annotated[
        list[str] | None,
        typer.Option("--node-var", help="Override node var(s), e.g. `worker1:vram_reserve_mib=256` (repeatable)."),
    ] = None,
    var: Annotated[
        list[str] | None,
        typer.Option("--var", help="Override topology [vars] entry, e.g. `eval_pack=models/foo.basalt` (repeatable)."),
    ] = None,
    enable_tasks: Annotated[
        list[str] | None,
        typer.Option(
            "--enable-tasks",
            help="Opt-in optional task id(s) (repeatable or comma-separated), e.g. `--enable-tasks eval-swebench`.",
        ),
    ] = None,
    skip_tasks: Annotated[
        list[str] | None,
        typer.Option(
            "--skip-tasks",
            help="Task id(s) to mark as already satisfied without executing (repeatable), e.g. `--skip-tasks train-s1`.",
        ),
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Resume from saved state file.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Simulate concurrent multi-node DAG execution without running commands.")
    ] = False,
    max_hours: Annotated[float, typer.Option("--max-hours", min=0.0)] = 0.0,
) -> None:
    """Execute a multi-node DAG pipeline concurrently with live drift detection, topology hot-reload, and auto-rebalancing."""
    topo_path = resolve_topology_path(topology, run_name=run_name if resume else None)
    eff_tag = tag or f"{run_name}0"
    cfg = load_multi_topology(topo_path)
    cfg, notes = apply_topology_overrides(
        cfg,
        drop_nodes=drop_node,
        add_nodes=add_node,
        node_vars=node_var,
        topo_vars=var,
        enable_tasks=enable_tasks,
    )
    for note in notes:
        typer.echo(f"[topology] {note}")
    last_topo_mtime = topo_path.stat().st_mtime if topo_path.is_file() else 0.0
    if max_hours > 0:
        cfg.topology.max_hours = max_hours
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}
    hist = _load_history_medians(topology_name=cfg.topology.name)
    emp_scales = load_empirical_speed_scales(cfg)
    try:
        topo_rel = str(topo_path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        topo_rel = str(topo_path).replace("\\", "/")
    variables = {
        "repo_root": str(REPO_ROOT),
        "python": sys.executable,
        "topology": topo_rel,
        "run_name": run_name,
        "tag": eff_tag,
        **cfg.vars,
    }
    tag = eff_tag

    sp = _state_path(run_name)
    skipped_ids: set[str] = set()
    t_wall0 = time.time()
    deadline = t_wall0 + cfg.topology.max_hours * 3600.0
    if resume and sp.is_file():
        state = ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8"))
        if state.initial_makespan_min is None:
            state.initial_makespan_min = (
                state.rebalance_events[0].old_makespan_min if state.rebalance_events else state.makespan_min
            )
        # Anchor timeline clock to original run creation so resumed slots continue seamlessly after done tasks.
        try:
            created_dt = datetime.strptime(state.created_utc, "%Y-%m-%dT%H:%M:%SZ")
            now_dt = datetime.strptime(_utc_now(), "%Y-%m-%dT%H:%M:%SZ")
            elapsed_since_created = max(0.0, (now_dt - created_dt).total_seconds())
            t_wall0 = time.time() - elapsed_since_created
        except ValueError:
            max_done_end = max((s.end_min for s in state.slots if s.status == "done"), default=0.0)
            t_wall0 = time.time() - max_done_end * 60.0
        resume_now_min = round(max(0.0, (time.time() - t_wall0) / 60.0), 2)
        if skip_tasks:
            try:
                skipped_ids = apply_skip_tasks(state, skip_tasks)
            except ValueError as exc:
                typer.echo(f"[schedule] {exc}", err=True)
                raise typer.Exit(code=2) from exc
        combined = {**emp_scales, **state.node_speed_scale, **state.node_workload_scale}
        # Re-optimize pending/failed tasks on resume; done & skipped slots stay fixed.
        if optimize:
            fixed = {s.task_id: s for s in state.slots if s.status in ("done", "skipped")}
            slots, ms = compute_schedule(
                cfg,
                optimize=True,
                speed_scale=combined,
                history_medians=hist,
                fixed_slots=fixed,
                now_min=resume_now_min,
            )
            state.slots = slots
            state.makespan_min = ms
        state.status = "running"
    else:
        slots, ms = compute_schedule(cfg, optimize=optimize, speed_scale=emp_scales, history_medians=hist)
        state = ScheduleRunState(
            run_name=run_name,
            topology_name=cfg.topology.name,
            tag=tag,
            created_utc=_utc_now(),
            updated_utc=_utc_now(),
            node_speed_scale={n.id: emp_scales.get(n.id, 1.0) for n in cfg.nodes},
            node_workload_scale={k: v for k, v in emp_scales.items() if ":" in k},
            slots=slots,
            makespan_min=ms,
            initial_makespan_min=ms,
            status="running",
        )
        if skip_tasks:
            try:
                skipped_ids = apply_skip_tasks(state, skip_tasks)
            except ValueError as exc:
                typer.echo(f"[schedule] {exc}", err=True)
                raise typer.Exit(code=2) from exc
            if skipped_ids:
                # Recompute the HEFT placement with skipped slots pinned at t=0 so downstream tasks start
                # immediately instead of inheriting the skipped step's 145m window.
                fixed_skip = {s.task_id: s for s in state.slots if s.task_id in skipped_ids}
                slots, ms = compute_schedule(
                    cfg, optimize=optimize, speed_scale=emp_scales, history_medians=hist, fixed_slots=fixed_skip
                )
                state.slots = slots
                state.makespan_min = ms
                state.initial_makespan_min = ms

    if skip_tasks:
        if skipped_ids:
            typer.echo(f"[schedule] SKIP (already satisfied, not executed): {', '.join(sorted(skipped_ids))}")
        else:
            typer.echo(f"[schedule] --skip-tasks {skip_tasks}: no pending/failed slots matched (already done?)")

    _print_schedule_view(
        cfg,
        state.slots,
        state.makespan_min,
        title=f"Launching Schedule ({run_name})",
        speed_scale=state.node_speed_scale,
    )
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")

    lock = threading.Lock()
    sync_lock = threading.Lock()
    proc_lock = threading.Lock()
    abort_event = threading.Event()
    active_runs: dict[str, tuple[subprocess.Popen[Any], str | None, str | None]] = {}
    active_by_node: dict[str, int] = defaultdict(int)
    futures: dict[Future[tuple[str, int, float]], str] = {}

    def _exec_worker(tid: str, nid: str) -> tuple[str, int, float]:
        t = tasks[tid]
        node = nodes[nid]
        node_vars = node_runtime_vars(node, variables)
        cmd_str = render_task_cmd(t, node, variables)
        if not dry_run and not abort_event.is_set() and t.role in ("mopd", "oapl", "rollout"):
            from refinedml.result_sync import sync_pipeline_artifacts

            with sync_lock:
                # Pull pipeline JSONLs from any other SSH peer, then push to target SSH node if remote.
                for other_n in cfg.nodes:
                    if getattr(other_n, "enabled", False) and other_n.id != nid and resolve_node_transport(other_n)[0] == "ssh":
                        try:
                            sync_pipeline_artifacts(
                                cfg, run_name=run_name, node_id=other_n.id, direction="pull", emit=lambda msg: typer.echo(msg)
                            )
                        except Exception as exc:
                            typer.echo(f"[sync-pipeline] WARN pre-pull from `{other_n.id}` failed: {exc}", err=True)
                if resolve_node_transport(node)[0] == "ssh":
                    try:
                        sync_pipeline_artifacts(
                            cfg, run_name=run_name, node_id=nid, direction="push", emit=lambda msg: typer.echo(msg)
                        )
                    except Exception as exc:
                        typer.echo(f"[sync-pipeline] WARN pre-push to `{nid}` failed: {exc}", err=True)
        if not dry_run and not abort_event.is_set() and t.role == "teacher":
            from refinedml.result_sync import push_tag_inputs_to_remote, sync_results_from_remote

            # Always pull upstream eval results from remote SSH nodes first so local teachers see
            # remote eval outputs (e.g., eval-core-s0 on a peer node) and remote teachers get merged inputs.
            has_remote = any(
                getattr(n, "enabled", False) and resolve_node_transport(n)[0] == "ssh" for n in cfg.nodes
            )
            with sync_lock:
                if has_remote:
                    try:
                        sync_results_from_remote(
                            cfg,
                            tag=tag,
                            run_name=run_name,
                            dry_run=False,
                            emit=lambda msg: typer.echo(msg),
                        )
                    except Exception as exc:
                        typer.echo(f"[sync-inputs] WARN pre-dispatch pull for `{tid}` failed: {exc}", err=True)
                if resolve_node_transport(node)[0] == "ssh":
                    extra_tags: list[str] = []
                    m_tags = re.search(r"--tags(?:=|\s+)([^\s\"']+)", cmd_str)
                    if m_tags:
                        extra_tags = [x.strip() for x in m_tags.group(1).split(",") if x.strip() and x.strip() != tag]
                    try:
                        push_tag_inputs_to_remote(
                            cfg,
                            node_id=nid,
                            tag=tag,
                            extra_tags=extra_tags,
                            emit=lambda msg: typer.echo(msg),
                        )
                    except Exception as exc:
                        typer.echo(f"[sync-inputs] WARN pre-dispatch push for `{tid}` -> `{nid}` failed: {exc}", err=True)
        env_extra = {ek: _format_cmd(ev, node_vars) for ek, ev in t.env.items()}
        typer.echo(f"[{time.strftime('%H:%M:%S')}] START `{tid}` on `{nid}`: {cmd_str}")
        t0 = time.time()
        rc = _run_on_node(
            node,
            cmd_str,
            env_extra,
            dry_run=dry_run,
            task_id=tid,
            run_name=run_name,
            active_runs=active_runs,
            proc_lock=proc_lock,
            abort_event=abort_event,
        )
        dry_est = estimate_duration_min(t, node, nodes)
        elapsed_min = max(0.05, (time.time() - t0) / 60.0) if not dry_run else round(dry_est * 0.01, 2)
        if not dry_run and rc == 0 and t.role in ("rollout", "prompts") and resolve_node_transport(node)[0] == "ssh":
            from refinedml.result_sync import sync_pipeline_artifacts

            with sync_lock:
                try:
                    sync_pipeline_artifacts(
                        cfg, run_name=run_name, node_id=nid, direction="pull", emit=lambda msg: typer.echo(msg)
                    )
                except Exception as exc:
                    typer.echo(f"[sync-pipeline] WARN post-pull from `{nid}` failed: {exc}", err=True)
        return tid, rc, round(elapsed_min, 2)

    failed_hard = False
    meter_thread: EnergyMeterThread | None = None
    if not dry_run:
        meter_thread = EnergyMeterThread(cfg, run_name=run_name, interval_s=10.0)
        meter_thread.start()
    pool = ThreadPoolExecutor(max_workers=max(1, sum(n.max_concurrent for n in cfg.nodes)))
    try:
        try:
            while True:
                if time.time() > deadline:
                    typer.echo(f"[schedule] Budget {cfg.topology.max_hours:.1f}h reached; stopping new dispatches.")
                    break

                with lock:
                    # Hot-reload topology TOML if edited mid-run (nodes added/removed/disabled)
                    if topo_path.is_file():
                        cur_mt = topo_path.stat().st_mtime
                        if cur_mt != last_topo_mtime:
                            try:
                                new_cfg = load_multi_topology(topo_path)
                                new_cfg, _ = apply_topology_overrides(
                                    new_cfg,
                                    drop_nodes=drop_node,
                                    add_nodes=add_node,
                                    node_vars=node_var,
                                    topo_vars=var,
                                    enable_tasks=enable_tasks,
                                )
                                if max_hours > 0:
                                    new_cfg.topology.max_hours = max_hours
                                state_ids = {s.task_id for s in state.slots}
                                new_tasks = {t.id: t for t in new_cfg.tasks}
                                missing_state_ids = state_ids - set(new_tasks)
                                unknown_deps = {
                                    d
                                    for s in state.slots
                                    if s.status == "pending" and s.task_id in new_tasks
                                    for d in new_tasks[s.task_id].depends_on
                                    if d not in state_ids
                                }
                                if missing_state_ids or unknown_deps:
                                    last_topo_mtime = cur_mt
                                    typer.echo(
                                        f"[topology-reload] Skipping incompatible task-graph edit to {topo_path.name} "
                                        f"mid-run (missing={sorted(missing_state_ids)[:4]}, "
                                        f"new_deps={sorted(unknown_deps)[:4]})",
                                        err=True,
                                    )
                                    continue
                                cfg = new_cfg
                                nodes = {n.id: n for n in cfg.nodes}
                                tasks = new_tasks
                                last_topo_mtime = cur_mt
                                if meter_thread is not None:
                                    meter_thread.cfg = cfg
                                if auto_rebalance and any(x.status == "pending" for x in state.slots):
                                    now_elapsed = (time.time() - t_wall0) / 60.0
                                    state, ev = rebalance_schedule(
                                        cfg,
                                        state,
                                        trigger_task=None,
                                        now_min=now_elapsed,
                                        history_medians=hist,
                                        reason="topology_change",
                                    )
                                    typer.echo(
                                        f"[topology-reload] Reloaded {topo_path.name} -> makespan "
                                        f"{ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m | moved={len(ev.migrations)}"
                                    )
                                    for m in ev.migrations:
                                        typer.echo(f"  MOVED: {m}")
                            except Exception as exc:
                                typer.echo(f"[topology-reload] Ignoring invalid edit: {exc}", err=True)

                    slot_map = {s.task_id: s for s in state.slots}
                    done_ids = {s.task_id for s in state.slots if s.status in ("done", "skipped")}
                    combined_scales = {**state.node_speed_scale, **state.node_workload_scale}
                    live_ranks = _upward_ranks(tasks, nodes, combined_scales, hist)
                    live_child_max = _child_max_ranks(tasks, live_ranks)

                    def _dispatch_slot(sl: ScheduledSlot, target_node: str, now_start: float) -> None:
                        sl.node_id = target_node
                        sl.status = "running"
                        sl.started_at = _utc_now()
                        sl.start_min = now_start
                        sl.end_min = round(now_start + sl.est_min, 2)
                        # Lock this task's calibrated baseline right at its actual dispatch time so its PLAN
                        # box aligns cleanly with LIVE even when an upstream task finished ahead of schedule.
                        sl.planned_start_min = round(sl.start_min, 2)
                        sl.planned_end_min = round(sl.start_min + sl.est_min, 2)
                        sl.planned_node_id = sl.node_id
                        active_by_node[sl.node_id] += 1
                        if meter_thread is not None:
                            meter_thread.current_task_id = sl.task_id
                        fut = pool.submit(_exec_worker, sl.task_id, sl.node_id)
                        futures[fut] = sl.task_id

                    # Pass 1: dispatch ready tasks on their assigned nodes, preferring deeper downstream chains
                    # and running node-exclusive tasks before movable tasks so movable work stays stealable.
                    pending = sorted(
                        (s for s in state.slots if s.status == "pending"),
                        key=lambda x: (
                            -int(live_child_max[x.task_id] // 1.0),
                            0 if _is_node_exclusive(tasks[x.task_id], nodes) else 1,
                            x.start_min,
                            -live_ranks[x.task_id],
                            x.task_id,
                        ),
                    )
                    for sl in pending:
                        t = tasks[sl.task_id]
                        if not all(d in done_ids for d in t.depends_on):
                            continue
                        if sl.node_id not in nodes or not nodes[sl.node_id].enabled:
                            continue
                        if active_by_node[sl.node_id] >= nodes[sl.node_id].max_concurrent:
                            continue
                        now_start = round(max(0.0, (time.time() - t_wall0) / 60.0), 2)
                        _dispatch_slot(sl, sl.node_id, now_start)

                    # Pass 2: work-stealing for any enabled node that is STILL idle while another busy/offline
                    # node holds a movable, dependency-ready pending task that finishes earlier on the idle node.
                    if auto_rebalance and not dry_run:
                        while True:
                            idle_nodes = sorted(
                                (
                                    n.id
                                    for n in cfg.nodes
                                    if n.enabled and active_by_node[n.id] < n.max_concurrent
                                ),
                                key=lambda nid: (-(nodes[nid].compute_speed + nodes[nid].memory_path_speed), nid),
                            )
                            stole_any = False
                            for idle_nid in idle_nodes:
                                now_start = round(max(0.0, (time.time() - t_wall0) / 60.0), 2)
                                cand = select_work_steal_candidate(
                                    cfg,
                                    state,
                                    idle_node_id=idle_nid,
                                    done_ids=done_ids,
                                    active_by_node=active_by_node,
                                    now_min=now_start,
                                    speed_scale=combined_scales,
                                    history_medians=hist,
                                )
                                if cand is None:
                                    continue
                                steal_sl, new_est, eft_idle, eft_other = cand
                                old_node = steal_sl.node_id
                                old_est = max(0.1, steal_sl.est_min)
                                old_ms = state.makespan_min
                                steal_sl.est_min = new_est
                                _dispatch_slot(steal_sl, idle_nid, now_start)
                                # Roll remaining pending slots forward so makespan & dashboard stay in sync.
                                if any(x.status == "pending" for x in state.slots):
                                    fixed_after = {s.task_id: s for s in state.slots}
                                    new_slots, new_ms = compute_schedule(
                                        cfg,
                                        optimize=False,
                                        speed_scale=combined_scales,
                                        history_medians=hist,
                                        fixed_slots=fixed_after,
                                        now_min=now_start,
                                        preserve_pending_nodes=True,
                                    )
                                    state.slots = new_slots
                                    state.makespan_min = new_ms
                                else:
                                    new_ms = round(max((s.end_min for s in state.slots), default=old_ms), 2)
                                    state.makespan_min = new_ms
                                other_lbl = "offline" if eft_other == float("inf") else f"{eft_other:.1f}m"
                                mig = f"{steal_sl.task_id}: {old_node} -> {idle_nid} (end {other_lbl} -> {eft_idle:.1f}m)"
                                state.rebalance_events.append(
                                    RebalanceEvent(
                                        at_utc=_utc_now(),
                                        trigger_task=steal_sl.task_id,
                                        reason="work_steal",
                                        est_min=round(old_est, 2),
                                        actual_min=round(new_est, 2),
                                        drift_pct=round(100.0 * ((new_est / old_est) - 1.0), 1),
                                        migrations=[mig],
                                        old_makespan_min=old_ms,
                                        new_makespan_min=state.makespan_min,
                                    )
                                )
                                typer.echo(
                                    f"[work-steal] Makespan {old_ms:.1f}m -> {state.makespan_min:.1f}m | MOVED: {mig}"
                                )
                                stole_any = True
                            if not stole_any:
                                break

                    sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")

                if not futures:
                    break

                done_futs, _ = wait(list(futures.keys()), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    tid = futures.pop(fut)
                    try:
                        _, rc, actual_min = fut.result()
                    except Exception as exc:
                        typer.echo(
                            f"[schedule] INTERNAL ERROR in worker `{tid}`: {type(exc).__name__}: {exc}",
                            err=True,
                        )
                        rc = 1
                        actual_min = 0.05
                    with lock:
                        slot_map = {s.task_id: s for s in state.slots}
                        sl = slot_map[tid]
                        active_by_node[sl.node_id] = max(0, active_by_node[sl.node_id] - 1)
                        sl.exit_code = rc
                        sl.actual_min = actual_min
                        sl.finished_at = _utc_now()
                        est_min = max(0.1, sl.est_min)
                        drift_pct = round(100.0 * ((actual_min / est_min) - 1.0), 1)
                        if not dry_run:
                            t_cfg = tasks[tid]
                            wu = t_cfg.work_units
                            eff_spd = round(wu / max(0.05, actual_min), 3) if (wu is not None and wu > 0) else None
                            peers_now = max(1, sum(1 for v in active_by_node.values() if v > 0) + 1)
                            _append_history(
                                HistoryRecord(
                                    at_utc=_utc_now(),
                                    run_name=run_name,
                                    topology=cfg.topology.name,
                                    task_id=tid,
                                    node_id=sl.node_id,
                                    role=sl.role,
                                    workload=sl.workload,
                                    est_min=est_min,
                                    actual_min=actual_min,
                                    drift_pct=drift_pct,
                                    exit_code=rc,
                                    work_units=wu,
                                    effective_speed=eff_spd,
                                    concurrent_peers=peers_now,
                                )
                            )
                        if rc != 0 and not tasks[tid].allow_fail:
                            sl.status = "failed"
                            failed_hard = True
                            typer.echo(
                                f"[schedule] FAILED `{tid}` on `{sl.node_id}` (exit {rc}, {actual_min:.1f}m)", err=True
                            )
                        else:
                            sl.status = "done"
                            sl.end_min = round(sl.start_min + actual_min, 2)
                            sl.progress_pct = 100.0
                            if sl.planned_start_min is not None and sl.planned_end_min is not None:
                                sl.live_delta_min = round(
                                    (sl.end_min - sl.start_min) - (sl.planned_end_min - sl.planned_start_min), 1
                                )
                            typer.echo(
                                f"[{time.strftime('%H:%M:%S')}] DONE `{tid}` on `{sl.node_id}` "
                                f"({actual_min:.1f}m vs est {est_min:.1f}m, drift {drift_pct:+.1f}%)"
                            )
                            now_elapsed = (time.time() - t_wall0) / 60.0
                            hist = _load_history_medians(topology_name=cfg.topology.name)
                            if not dry_run and any(x.status == "pending" for x in state.slots):
                                state, ev = maybe_rebalance_after_completion(
                                    cfg,
                                    state,
                                    trigger_task=tid,
                                    actual_min=actual_min,
                                    now_min=now_elapsed,
                                    history_medians=hist,
                                    auto_rebalance=auto_rebalance,
                                )
                                if ev is not None:
                                    typer.echo(
                                        f"[auto-rebalance:{ev.reason}] Makespan "
                                        f"{ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m | "
                                        f"migrations={len(ev.migrations)}"
                                    )
                                    for m in ev.migrations:
                                        typer.echo(f"  MOVED: {m}")
                        state.updated_utc = _utc_now()
                        sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
                    # Lossless result collection: whenever a remote SSH eval/gate/teacher task completes (including
                    # allow_fail benchmark gates), pull its tag/run-scoped rows & files back before dependent tasks dispatch.
                    if not dry_run and (rc == 0 or tasks[tid].allow_fail) and tid in tasks and tasks[tid].role in ("eval", "gate", "teacher"):
                        done_node = sl.node_id
                        if done_node in nodes and resolve_node_transport(nodes[done_node])[0] == "ssh":
                            try:
                                from refinedml.result_sync import sync_results_from_remote

                                sync_res = sync_results_from_remote(
                                    cfg, tag=tag, run_name=run_name, emit=lambda msg: typer.echo(msg)
                                )
                                typer.echo(
                                    f"[sync-results] auto-collected after `{tid}`: +{sync_res['rows_added']} row(s), "
                                    f"{sync_res['files_copied']} file(s)"
                                )
                            except Exception as exc:
                                typer.echo(
                                    f"[sync-results] WARN auto-collect after `{tid}` failed: {exc}", err=True
                                )
                if failed_hard:
                    abort_event.set()
                    killed_siblings = _abort_active_runs(active_runs, proc_lock)
                    with lock:
                        state.status = "failed"
                        for sib in state.slots:
                            if sib.status == "running":
                                sib.status = "failed"
                                sib.finished_at = _utc_now()
                        state.updated_utc = _utc_now()
                        sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
                    if killed_siblings:
                        typer.echo(
                            f"[schedule] Topology hard-abort: terminated in-flight sibling task(s): {', '.join(killed_siblings)}",
                            err=True,
                        )
                    break
        finally:
            pool.shutdown(wait=not failed_hard, cancel_futures=True)
    finally:
        if meter_thread is not None:
            meter_thread.stop()
            meter_thread.join(timeout=2.0)

    state.status = "failed" if failed_hard else "completed"
    state.updated_utc = _utc_now()
    sp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    typer.echo(
        f"\n[schedule] Finished run `{run_name}` with status={state.status} in {(time.time() - t_wall0) / 60:.1f}m"
    )
    if failed_hard:
        raise typer.Exit(code=1)


@app.command("sync-results")
def sync_results_cmd(
    topology: Annotated[
        Path | None,
        typer.Option("--topology", help="Topology TOML (every enabled SSH node is queried; or set REFINEDML_TOPOLOGY)."),
    ] = None,
    tag: Annotated[
        str, typer.Option("--tag", help="Evaluation tag whose rows/artifacts to collect (exact tag match).")
    ] = "",
    run_name: Annotated[
        str, typer.Option("--run-name", help="Run name, used for runs/train/<run_name>/loop-diag-64k.json.")
    ] = "",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List what would be merged/copied without writing local files.")
    ] = False,
) -> None:
    """Collect tag/run-scoped eval & gate artifacts from all remote SSH nodes into local runs/ losslessly."""
    if not tag.strip():
        typer.echo("[sync-results] --tag is required (an empty tag would match unrelated ledger rows)", err=True)
        raise typer.Exit(code=2)
    cfg = load_multi_topology(resolve_topology_path(topology, run_name=run_name or None))
    from refinedml.result_sync import sync_results_from_remote

    try:
        summary = sync_results_from_remote(cfg, tag=tag, run_name=run_name, dry_run=dry_run, emit=typer.echo)
    except Exception as exc:
        typer.echo(f"[sync-results] FAILED: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"[sync-results] done: tag={tag} run_name={run_name or '-'} "
        f"rows_added={summary['rows_added']} files_copied={summary['files_copied']}"
    )


@app.command()
def timeline(
    run_name: Annotated[
        str | None, typer.Option("--run-name", help="Show detailed Gantt for one scheduled run.")
    ] = None,
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Topology TOML (for node labels; or set REFINEDML_TOPOLOGY).")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", min=1)] = 25,
) -> None:
    """Display active/saved schedule Gantt timeline and unified training+schedule timeline."""
    if run_name:
        sp = _state_path(run_name)
        if not sp.is_file():
            typer.echo(f"[timeline] No state file found at {sp}", err=True)
            raise typer.Exit(code=1)
        state = ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8"))
        cfg = load_multi_topology(resolve_topology_path(topology, run_name=run_name))
        _print_schedule_view(
            cfg,
            state.slots,
            state.makespan_min,
            title=f"Schedule Timeline ({state.run_name} | {state.status})",
            speed_scale=state.node_speed_scale,
        )
        if state.rebalance_events:
            typer.echo(" Rebalance Events:")
            for ev in state.rebalance_events:
                typer.echo(
                    f"  - {ev.at_utc} `{ev.trigger_task}` ({ev.est_min:.1f}m -> {ev.actual_min:.1f}m, {ev.drift_pct:+.1f}%): "
                    f"makespan {ev.old_makespan_min:.1f}m -> {ev.new_makespan_min:.1f}m | migrations={len(ev.migrations)}"
                )
        return

    # Unified chronological timeline merging training runs & scheduled pipeline states
    settings = RefinedMLSettings()
    events: list[tuple[str, str, str, str, str]] = []
    train_tl = settings.resolve(settings.runs_dir) / "train" / "timeline.jsonl"
    if train_tl.is_file():
        for ln in train_tl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            events.append(
                (
                    str(r.get("updated_utc", "-")),
                    "TRAIN",
                    str(r.get("run_id", "-")),
                    "done" if r.get("has_final_adapter") else "in-prog",
                    f"steps={r.get('steps', '-')} own_oth={r.get('diag_own_other_t07', '-')} CE={r.get('diag_ce', '-')}",
                )
            )
    sdir = _schedule_dir()
    if sdir.is_dir():
        for sp in sorted(sdir.glob("*.state.json")):
            try:
                st = ScheduleRunState.model_validate_json(sp.read_text(encoding="utf-8"))
                n_done = sum(1 for s in st.slots if s.status == "done")
                events.append(
                    (
                        st.updated_utc,
                        "SCHED",
                        st.run_name,
                        st.status,
                        f"topo={st.topology_name} tasks={n_done}/{len(st.slots)} makespan={st.makespan_min:.0f}m rebal={len(st.rebalance_events)}",
                    )
                )
            except Exception:
                continue

    events.sort(key=lambda x: x[0])
    typer.echo("================================================================================")
    typer.echo(f" Unified Experiment & Schedule Timeline (showing last {min(limit, len(events))} of {len(events)})")
    typer.echo("================================================================================")
    typer.echo(f" {'UTC':20s} | {'kind':5s} | {'run_id':16s} | {'status':9s} | summary")
    typer.echo("--------------------------------------------------------------------------------")
    for ts, kind, rid, status, summary in events[-limit:]:
        typer.echo(f" {ts:20s} | {kind:5s} | {rid:16s} | {status:9s} | {summary}")
    typer.echo("================================================================================")


@app.command()
def history(
    limit: Annotated[int, typer.Option("--limit", min=1)] = 30,
    node: Annotated[str | None, typer.Option("--node", help="Filter by node id.")] = None,
) -> None:
    """Show empirical task execution history, est-vs-actual drift %, and node calibration stats."""
    hp = _history_path()
    if not hp.is_file():
        typer.echo(f"[history] No schedule execution history yet at {hp}.")
        return
    recs = [
        HistoryRecord.model_validate_json(ln)
        for ln in hp.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if node:
        recs = [r for r in recs if r.node_id == node]
    typer.echo("================================================================================")
    typer.echo(f" Schedule Execution History ({len(recs)} records)")
    typer.echo("================================================================================")
    typer.echo(
        f" {'UTC':20s} | {'run':10s} | {'task_id':18s} | {'node':10s} | {'est':6s} | {'act':6s} | {'drift':7s} | rc"
    )
    typer.echo("--------------------------------------------------------------------------------")
    by_node: dict[str, list[float]] = defaultdict(list)
    for r in recs[-limit:]:
        by_node[r.node_id].append(r.actual_min / max(0.1, r.est_min))
        typer.echo(
            f" {r.at_utc:20s} | {r.run_name:10s} | {r.task_id:18s} | {r.node_id:10s} | "
            f"{r.est_min:5.1f}m | {r.actual_min:5.1f}m | {r.drift_pct:+6.1f}% | {r.exit_code}"
        )
    if by_node:
        typer.echo("--------------------------------------------------------------------------------")
        typer.echo(" Empirical Speed Calibration (median actual / est; <1.0 = faster than est):")
        for nid, ratios in sorted(by_node.items()):
            typer.echo(f"  {nid:10s}: n={len(ratios):3d}  median_ratio={statistics.median(ratios):.2f}x")
    typer.echo("================================================================================")


@app.command()
def dashboard(
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    run_name: Annotated[str | None, typer.Option("--run-name", help="Track a specific saved schedule run.")] = None,
    interval: Annotated[float, typer.Option("--interval", min=1.0, help="Refresh interval in seconds.")] = 5.0,
    once: Annotated[bool, typer.Option("--once", help="Print a single live snapshot and exit.")] = False,
    web: Annotated[bool, typer.Option("--web", help="Launch live browser Web UI instead of terminal TUI.")] = False,
    host: Annotated[str, typer.Option("--host", help="Bind host for --web.")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Bind port for --web.")] = 8765,
    kwh_rate: Annotated[float | None, typer.Option("--kwh-rate", min=0.0, help="Electricity rate per kWh.")] = None,
    currency: Annotated[str | None, typer.Option("--currency", help="Currency symbol/code (e.g. KRW, USD).")] = None,
    record_energy: Annotated[
        bool, typer.Option("--record-energy/--no-record-energy", help="Record live wattage samples into energy.jsonl.")
    ] = True,
) -> None:
    """Attach a live TUI or Web dashboard anytime to observe cluster nodes, active training, schedule, and cumulative kWh."""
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


@app.command()
def meter(
    action: Annotated[str, typer.Argument(help="One of: start, stop, status, report, run")] = "status",
    topology: Annotated[
        Path | None, typer.Option("--topology", help="Path to topology TOML (or set REFINEDML_TOPOLOGY).")
    ] = None,
    interval: Annotated[float, typer.Option("--interval", min=2.0, help="Polling interval in seconds.")] = 10.0,
    kwh_rate: Annotated[float | None, typer.Option("--kwh-rate", min=0.0)] = None,
    currency: Annotated[str | None, typer.Option("--currency")] = None,
    push_url: Annotated[
        str,
        typer.Option("--push-url", help="Optional remote dashboard `/api/peer` URL to push live node & eval status."),
    ] = "",
) -> None:
    """Manage the continuous cumulative energy meter (`start`, `stop`, `status`, `report`, `run`)."""
    act = action.strip().lower()
    if act == "start":
        topo_path = resolve_topology_path(topology)
        pid = start_meter_daemon(topo_path, interval_s=interval)
        typer.echo(
            f"[meter] Background energy meter running (PID {pid}, interval={interval:.0f}s) -> {EnergyMeter().log_path}"
        )
        return
    if act == "run":
        topo_path = resolve_topology_path(topology)
        cfg = load_multi_topology(topo_path)
        last_mt = topo_path.stat().st_mtime if topo_path.is_file() else 0.0
        em = EnergyMeter()
        pp = meter_pid_path()
        pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(f"{os.getpid()}\n", encoding="utf-8")
        typer.echo(
            f"[meter] Foreground energy meter running (PID {os.getpid()}, interval={interval:.0f}s) -> {em.log_path}"
        )
        try:
            while True:
                if topo_path.is_file():
                    mt = topo_path.stat().st_mtime
                    if mt != last_mt:
                        cfg = load_multi_topology(topo_path)
                        last_mt = mt
                tels = probe_all_nodes(cfg, timeout_s=min(5.0, interval))
                active_run = next((t.active_train_run for t in tels if t.active_train_run), "") or ""
                em.record(tels, run_name=active_run)
                if push_url:
                    push_peer_state(push_url, tels, run_name=active_run)
                time.sleep(max(2.0, interval))
        except KeyboardInterrupt:
            typer.echo("\n[meter] Stopped.")
        finally:
            pp.unlink(missing_ok=True)
        return
    if act == "stop":
        stopped = stop_meter_daemon()
        typer.echo("[meter] Stopped background energy meter." if stopped else "[meter] No running background meter.")
        return
    if act in ("status", "report"):
        s = get_settings()
        rate = s.energy_kwh_rate if kwh_rate is None else kwh_rate
        curr = s.energy_currency if currency is None else currency
        cfg = load_multi_topology(resolve_topology_path(topology))
        tels = probe_all_nodes(cfg)
        em = EnergyMeter()
        summary = em.summarize(tels, kwh_rate=rate, currency=curr)
        pid = meter_status()
        typer.echo("================================================================================")
        typer.echo(
            f" Cumulative Energy Report | background meter: {'ACTIVE (PID ' + str(pid) + ')' if pid else 'STOPPED'}"
        )
        typer.echo("================================================================================")
        typer.echo(
            f" Live cluster power : {summary.live_cluster_w:.1f} W "
            f"({', '.join(f'{k}={v:.1f}W' for k, v in summary.by_node_live_w.items()) or 'no online GPUs'})"
        )
        typer.echo(
            f" Cumulative metered : {summary.total_kwh:.4f} kWh ({summary.total_wh:.2f} Wh) | "
            f"Today: {summary.today_wh:.2f} Wh | Metered time: {summary.metered_hours:.3f} h ({summary.sample_count} pts)"
        )
        typer.echo(f" Average / Peak     : avg {summary.avg_power_w:.1f} W | peak {summary.peak_power_w:.1f} W")
        if summary.by_node_wh:
            typer.echo(" By node            : " + "  ".join(f"{k}={v:.2f}Wh" for k, v in summary.by_node_wh.items()))
        if summary.by_run_wh:
            typer.echo(" By run             : " + "  ".join(f"{k}={v:.2f}Wh" for k, v in summary.by_run_wh.items()))
        if summary.kwh_rate > 0:
            typer.echo(
                f" Estimated cost     : {summary.total_kwh * summary.kwh_rate:,.1f} {summary.currency} (@ {summary.kwh_rate:g}/{summary.currency} per kWh)"
            )
        typer.echo(f" Ledger path        : {em.log_path}")
        typer.echo("================================================================================")
        return
    typer.echo(f"[meter] Unknown action {action!r}. Use: start | stop | status | report", err=True)
    raise typer.Exit(code=1)


def wait_gpu_idle(gpu_index: int = 0, threshold_mib: int = 2000, timeout_s: int = 120) -> bool:
    """Wait until local NVIDIA GPU memory usage drops below threshold_mib."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return True
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                timeout=5,
            )
            used = None
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0] == str(gpu_index):
                    used = int(float(parts[1]))
            if used is None or used <= threshold_mib:
                return True
        except Exception:
            return True
        time.sleep(2)
    return False


def main() -> None:
    app()


if __name__ == "__main__":
    main()
