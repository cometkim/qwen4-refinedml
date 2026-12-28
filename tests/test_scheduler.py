"""Unit & integration tests for the dynamic multi-node scheduler, placement auditor, energy meter, and live TUI.

All tests use self-contained synthetic topologies and never load live experiment configs from `configs/`.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from refinedml.dashboard import (
    EnergyMeter,
    _format_viewport_frame,
    _parse_eval_diag_text,
    overlay_live_telemetry_on_schedule,
    parse_train_log_line,
    parse_train_series_lines,
    render_tui_snapshot,
    resolve_node_transport,
)
from refinedml.models.scheduler import (
    DagTaskConfig,
    HistoryRecord,
    MultiNodeTopologyConfig,
    MultiNodeTopologyMeta,
    NodeProfile,
    NodeTelemetry,
    ScheduledSlot,
    ScheduleRunState,
)
from refinedml.models.settings import get_settings
from refinedml.scheduler import (
    _ancestor_ids,
    _update_ewma_speed_scales,
    app,
    apply_skip_tasks,
    apply_topology_overrides,
    audit_placement,
    compute_schedule,
    estimate_duration_min,
    load_empirical_speed_scales,
    load_multi_topology,
    maybe_rebalance_after_completion,
    rebalance_schedule,
    resolve_topology_path,
    select_work_steal_candidate,
)

REPO = Path(__file__).resolve().parents[1]


def _make_dual_topology() -> MultiNodeTopologyConfig:
    """Self-contained synthetic 2-node heterogeneous DAG (high-VRAM big node + fast GPU node)."""
    nodes = [
        NodeProfile(
            id="node_big",
            node_type="uma-128g",
            label="Big UMA Worker (128 GiB)",
            mem_gib=121.0,
            bw_gbs=273.0,
            tdp_w=170.0,
            compute_speed=1.0,
            memory_path_speed=1.0,
            transport="auto",
            match_gpu="GPU-BIG",
            ssh_host_env="BIG_NODE_SSH_HOST",
            gpu_index=0,
            enabled=True,
            optional=False,
            capabilities=[
                "train",
                "eval-short",
                "eval-long",
                "agentic",
                "long-ctx",
                "teacher",
                "metricx",
                "cpu",
                "ext-bench",
            ],
        ),
        NodeProfile(
            id="node_fast",
            node_type="blackwell-32g",
            label="Fast GPU Worker (32 GiB)",
            mem_gib=32.0,
            bw_gbs=1792.0,
            tdp_w=575.0,
            compute_speed=4.20,
            memory_path_speed=3.80,
            transport="auto",
            match_gpu="GPU-FAST",
            ssh_host_env="FAST_NODE_SSH_HOST",
            gpu_index=1,
            enabled=True,
            optional=True,
            capabilities=[
                "eval-short",
                "eval-long",
                "agentic",
                "teacher",
                "metricx",
                "cpu",
                "ext-bench",
            ],
        ),
    ]
    eval_leaves = [
        ("eval-core-s0", "compute_heavy", 117.6, ["eval-short"], 90),
        ("eval-euro6", "memory_heavy", 13.5, ["eval-long"], 85),
        ("eval-toolbatch", "memory_heavy", 6.0, ["eval-long"], 84),
        ("eval-meme", "memory_heavy", 9.5, ["eval-short"], 83),
        ("eval-pfgen-a", "memory_heavy", 41.8, ["ext-bench"], 82),
        ("eval-pfgen-b", "memory_heavy", 41.8, ["ext-bench"], 80),
        ("eval-humaneval", "compute_heavy", 14.5, ["eval-short"], 76),
        ("eval-mmlu", "compute_heavy", 3.5, ["eval-short"], 75),
        ("eval-jaclean-pp15", "memory_heavy", 17.1, ["ext-bench"], 73),
        ("eval-jaclean-pp0", "memory_heavy", 12.5, ["ext-bench"], 72),
        ("eval-insttrans-a", "memory_heavy", 18.2, ["eval-long"], 72),
        ("eval-insttrans-b", "memory_heavy", 18.2, ["eval-long"], 71),
        ("eval-sandglass", "memory_heavy", 26.6, ["eval-long"], 70),
    ]
    tasks: list[DagTaskConfig] = [
        DagTaskConfig(
            id="data-verify",
            name="Verify Data",
            role="data",
            workload="io_cpu",
            work_units=1.0,
            requires=["train"],
            movable=False,
            priority=100,
            cmd="echo verify",
        ),
        DagTaskConfig(
            id="train-s1",
            name="Stage 1 Train",
            role="train",
            workload="train",
            work_units=110.0,
            depends_on=["data-verify"],
            requires=["train"],
            movable=False,
            priority=100,
            cmd="echo train",
        ),
        DagTaskConfig(
            id="diag-loop-64k",
            name="Long-Ctx Diag",
            role="gate",
            workload="memory_heavy",
            work_units=28.0,
            depends_on=["train-s1"],
            requires=["train"],
            movable=False,
            priority=96,
            allow_fail=True,
            cmd="echo diag",
        ),
        DagTaskConfig(
            id="gate-agentic",
            name="Gate Short",
            role="gate",
            workload="compute_heavy",
            work_units=10.0,
            depends_on=["train-s1"],
            requires=["agentic"],
            priority=95,
            cmd="echo gate",
        ),
        DagTaskConfig(
            id="gate-agentic-70k",
            name="Gate Long Ctx",
            role="gate",
            workload="memory_heavy",
            work_units=5.0,
            depends_on=["gate-agentic", "diag-loop-64k"],
            requires=["long-ctx"],
            priority=92,
            cmd="echo gate-long",
        ),
    ]
    for tid, wl, wu, reqs, prio in eval_leaves:
        tasks.append(
            DagTaskConfig(
                id=tid,
                name=tid,
                role="eval",
                workload=wl,
                work_units=wu,
                depends_on=["gate-agentic"],
                requires=reqs,
                priority=prio,
                cmd=f"echo {tid}",
            )
        )
    teacher_tasks = [
        ("eval-qe", "eval", "io_cpu", 3.0, ["eval-core-s0"], ["metricx"], "node_fast", False, 70),
        ("teacher-judge", "teacher", "compute_heavy", 6.3, ["eval-core-s0"], ["teacher"], None, True, 69),
        ("teacher-eye", "teacher", "compute_heavy", 14.7, ["eval-core-s0"], ["teacher"], None, True, 68),
        ("teacher-meme-a", "teacher", "compute_heavy", 37.8, ["eval-meme"], ["teacher"], None, True, 67),
        ("teacher-meme-b", "teacher", "compute_heavy", 37.8, ["eval-meme"], ["teacher"], None, True, 66),
    ]
    for tid, role, wl, wu, deps, reqs, pref, mov, prio in teacher_tasks:
        tasks.append(
            DagTaskConfig(
                id=tid,
                name=tid,
                role=role,
                workload=wl,
                work_units=wu,
                depends_on=deps,
                requires=reqs,
                preferred_node=pref,
                movable=mov,
                priority=prio,
                cmd=f"echo {tid}",
            )
        )
    all_eval_ids = [t[0] for t in eval_leaves] + [
        "gate-agentic-70k",
        "teacher-judge",
        "teacher-eye",
        "teacher-meme-a",
        "teacher-meme-b",
    ]
    tasks.append(
        DagTaskConfig(
            id="stop-big-server",
            name="Stop Big Server",
            role="score",
            workload="io_cpu",
            work_units=0.2,
            depends_on=list(all_eval_ids),
            requires=["long-ctx"],
            movable=False,
            allow_fail=True,
            priority=62,
            cmd="echo stop",
        )
    )
    tasks.append(
        DagTaskConfig(
            id="score-summary",
            name="Unified Scorecard",
            role="score",
            workload="io_cpu",
            work_units=1.5,
            depends_on=[*all_eval_ids, "eval-qe", "stop-big-server"],
            requires=["cpu"],
            preferred_node="node_fast",
            movable=False,
            priority=60,
            cmd="echo score",
        )
    )
    return MultiNodeTopologyConfig(
        topology=MultiNodeTopologyMeta(
            name="synthetic-dual",
            mode="multi-node-dag",
            description="Synthetic heterogeneous 2-node DAG for unit tests",
            max_hours=12.0,
            rebalance_drift_pct=0.15,
            rebalance_min_delta_min=2.0,
        ),
        vars={"eval_pack": "models/Default.basalt", "student_model": "default-model"},
        nodes=nodes,
        tasks=tasks,
    )


def _make_eval_only_topology() -> MultiNodeTopologyConfig:
    """Self-contained synthetic eval-only DAG without training stages."""
    cfg = _make_dual_topology()
    drop = {"data-verify", "train-s1", "diag-loop-64k"}
    new_tasks = []
    for t in cfg.tasks:
        if t.id in drop:
            continue
        deps = [d for d in t.depends_on if d not in drop]
        new_tasks.append(t.model_copy(update={"depends_on": deps}))
    return cfg.model_copy(
        update={
            "topology": cfg.topology.model_copy(update={"name": "synthetic-eval-pack"}),
            "tasks": new_tasks,
        }
    )


def _write_dual_topology_toml(tmp_path: Path) -> Path:
    p = tmp_path / "topo-synthetic.toml"
    p.write_text(
        """
[topology]
name = "synthetic-cli"
mode = "multi-node-dag"
max_hours = 6.0

[vars]
eval_pack = "models/Base.basalt"
student_model = "base-model"

[[nodes]]
id = "node_big"
node_type = "uma-128g"
label = "Big Node"
transport = "local"
capabilities = ["train", "eval", "long-ctx", "cpu"]

[[nodes]]
id = "node_fast"
node_type = "blackwell-32g"
label = "Fast Node"
transport = "local"
optional = true
capabilities = ["eval", "cpu"]

[[tasks]]
id = "train-s1"
name = "Train"
role = "train"
workload = "train"
work_units = 60.0
requires = ["train"]
movable = false
cmd = "echo train"

[[tasks]]
id = "eval-a"
name = "Eval A"
role = "eval"
workload = "compute_heavy"
work_units = 40.0
depends_on = ["train-s1"]
requires = ["eval"]
cmd = "echo eval-a"

[[tasks]]
id = "eval-b"
name = "Eval B"
role = "eval"
workload = "memory_heavy"
work_units = 30.0
depends_on = ["train-s1"]
requires = ["eval"]
cmd = "echo eval-b"

[[tasks]]
id = "score-summary"
name = "Score"
role = "score"
workload = "io_cpu"
work_units = 1.0
depends_on = ["eval-a", "eval-b"]
requires = ["cpu"]
movable = false
preferred_node = "node_fast"
cmd = "echo score"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return p


def test_resolve_topology_path_requires_explicit_or_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scheduler must never silently assume a hardcoded machine topology when `--topology` is omitted."""
    monkeypatch.delenv("REFINEDML_TOPOLOGY", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(typer.BadParameter):
            resolve_topology_path(None)

        topo = _write_dual_topology_toml(tmp_path)
        assert resolve_topology_path(topo) == topo.resolve()

        monkeypatch.setenv("REFINEDML_TOPOLOGY", str(topo))
        get_settings.cache_clear()
        assert resolve_topology_path(None) == topo.resolve()
    finally:
        monkeypatch.delenv("REFINEDML_TOPOLOGY", raising=False)
        get_settings.cache_clear()


def test_load_dual_and_legacy_topologies(tmp_path: Path) -> None:
    topo = _write_dual_topology_toml(tmp_path)
    dual = load_multi_topology(topo)
    assert dual.topology.mode == "multi-node-dag"
    assert [n.id for n in dual.nodes] == ["node_big", "node_fast"]
    assert len(dual.tasks) == 4

    legacy_p = tmp_path / "legacy-seq.toml"
    legacy_p.write_text(
        """
[topology]
name = "legacy-single"
gpu_index = 0
max_hours = 4.0

[[stages]]
name = "s1"
role = "train"
est_minutes = 30.0
cmd = "echo s1"

[[stages]]
name = "s2"
role = "eval"
est_minutes = 10.0
cmd = "echo s2"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    seq = load_multi_topology(legacy_p)
    assert seq.topology.mode == "sequential"
    assert [n.id for n in seq.nodes] == ["local"]
    assert [t.id for t in seq.tasks] == ["s1", "s2"]
    assert seq.tasks[1].depends_on == ["s1"]


def test_audit_detects_suboptimal_placement_and_saves_makespan() -> None:
    cfg = _make_dual_topology()
    # Deliberately force every movable eval task onto node_big so node_fast sits idle
    bad_tasks = [t.model_copy(update={"preferred_node": "node_big"}) if t.role == "eval" else t for t in cfg.tasks]
    bad_cfg = cfg.model_copy(update={"tasks": bad_tasks})
    rep = audit_placement(bad_cfg)
    assert rep["saved_min"] > 30.0
    suboptimal = [f for f in rep["findings"] if f.verdict == "SUBOPTIMAL"]
    assert len(suboptimal) >= 1
    assert rep["optimal_makespan_min"] < rep["current_makespan_min"]


def test_rebalance_on_faster_and_slower_drift() -> None:
    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="test-drift",
        topology_name=cfg.topology.name,
        tag="t0",
        created_utc="2026-12-14T00:00:00Z",
        updated_utc="2026-12-14T00:00:00Z",
        node_speed_scale={n.id: 1.0 for n in cfg.nodes},
        slots=slots,
        makespan_min=ms,
        status="running",
    )

    plan_map = {s.task_id: s for s in slots}
    core_plan = plan_map["eval-core-s0"].est_min
    big_tid = next(s.task_id for s in slots if s.node_id == "node_big" and s.role == "eval")
    big_plan = plan_map[big_tid].est_min
    st_slow, ev_slow = rebalance_schedule(
        cfg,
        state,
        trigger_task="eval-core-s0",
        actual_min=round(core_plan * 2.0, 1),
        auto_advance_past=True,
    )
    assert ev_slow.drift_pct > 50.0
    assert st_slow.node_speed_scale["node_fast"] > 1.15
    assert any(s.task_id == "eval-core-s0" and s.status == "done" for s in st_slow.slots)
    slot_map = {s.task_id: s for s in st_slow.slots}
    assert slot_map["train-s1"].status == "done"
    assert slot_map["gate-agentic"].status == "done"
    assert slot_map["score-summary"].start_min >= slot_map["eval-core-s0"].end_min

    st_fast, ev_fast = rebalance_schedule(
        cfg,
        state,
        trigger_task=big_tid,
        actual_min=round(big_plan * 0.4, 1),
        auto_advance_past=True,
    )
    assert ev_fast.drift_pct < -50.0
    assert st_fast.node_speed_scale["node_big"] < 0.85


def test_dynamic_topology_host_swap_drop_and_add_node(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_dual_topology()
    monkeypatch.delenv("BIG_NODE_SSH_HOST", raising=False)
    monkeypatch.delenv("FAST_NODE_SSH_HOST", raising=False)
    monkeypatch.delenv("REFINEDML_LOCAL_NODE", raising=False)

    big_node = next(n for n in cfg.nodes if n.id == "node_big")
    fast_node = next(n for n in cfg.nodes if n.id == "node_fast")
    s_mode, _, s_gpu = resolve_node_transport(big_node, local_gpus=[(0, "NVIDIA GPU-BIG")])
    e_mode, _, _ = resolve_node_transport(fast_node, local_gpus=[(0, "NVIDIA GPU-BIG")])
    assert s_mode == "local" and s_gpu == 0
    assert e_mode == "offline"

    # Multi-GPU host prefers configured gpu_index=1 when matching `match_gpu`
    e_mode_win, _, e_gpu_win = resolve_node_transport(
        fast_node,
        local_gpus=[(0, "NVIDIA GPU-FAST Laptop"), (1, "NVIDIA GPU-FAST")],
    )
    assert e_mode_win == "local" and e_gpu_win == 1

    # Mid-run removal of node_fast after gate-agentic already completed on node_fast
    slots, ms = compute_schedule(cfg, optimize=True)
    for s in slots:
        if s.task_id in ("data-verify", "train-s1", "gate-agentic"):
            s.status = "done"
            s.actual_min = s.est_min
    state = ScheduleRunState(
        run_name="drop-test",
        topology_name=cfg.topology.name,
        tag="t0",
        created_utc="2026-12-14T00:00:00Z",
        updated_utc="2026-12-14T00:00:00Z",
        node_speed_scale={"node_big": 1.0, "node_fast": 1.0},
        slots=slots,
        makespan_min=ms,
        status="running",
    )
    solo_cfg, notes = apply_topology_overrides(cfg, drop_nodes=["node_fast"])
    assert any("dropped node `node_fast`" in n for n in notes)
    st_solo, ev_solo = rebalance_schedule(solo_cfg, state, trigger_task=None, reason="topology_change")
    assert len(ev_solo.migrations) >= 1
    for s in st_solo.slots:
        if s.status == "pending":
            assert s.node_id == "node_big"
        elif s.task_id == "gate-agentic":
            assert s.node_id == "node_fast"

    # Mid-run addition of a 3rd high-speed GPU node reduces makespan and migrates pending tasks
    tri_cfg, add_notes = apply_topology_overrides(
        cfg,
        add_nodes=["id=gpu3,mem=48,bw=1200,compute=2.5,mem_speed=1.3,transport=local"],
    )
    assert any("added node `gpu3`" in n for n in add_notes)
    st_tri, ev_tri = rebalance_schedule(tri_cfg, state, trigger_task=None, reason="topology_change")
    assert st_tri.makespan_min < state.makespan_min
    assert any(s.node_id == "gpu3" for s in st_tri.slots if s.status == "pending")
    assert len(ev_tri.migrations) >= 1


def test_energy_meter_trapezoidal_integration_gap_cap_and_persistence(tmp_path: Path) -> None:
    log_p = tmp_path / "energy.jsonl"
    meter = EnergyMeter(log_path=log_p, max_gap_s=60.0)
    t0 = 1_700_000_000.0

    def _tel(nid: str, watts: float) -> NodeTelemetry:
        return NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id=nid,
            label=nid,
            online=True,
            power_w=watts,
            gpu_util_pct=90.0,
        )

    s1 = meter.record([_tel("node_big", 100.0), _tel("node_fast", 200.0)], run_name="run1", now_ts=t0)
    assert all(x.energy_wh == 0.0 for x in s1)

    s2 = meter.record([_tel("node_big", 200.0), _tel("node_fast", 400.0)], run_name="run1", now_ts=t0 + 36.0)
    by_id = {x.node_id: x.energy_wh for x in s2}
    assert by_id["node_big"] == pytest.approx(1.5, abs=1e-4)
    assert by_id["node_fast"] == pytest.approx(3.0, abs=1e-4)

    s3 = meter.record([_tel("node_big", 150.0)], run_name="run1", now_ts=t0 + 536.0)
    assert s3[0].energy_wh == 0.0

    meter2 = EnergyMeter(log_path=log_p, max_gap_s=60.0)
    meter2.record([_tel("node_big", 150.0)], run_name="run1", now_ts=t0 + 572.0)
    summary = meter2.summarize([_tel("node_big", 150.0)], kwh_rate=160.0, currency="KRW")
    assert summary.by_node_wh["node_big"] == pytest.approx(3.0, abs=1e-3)
    assert summary.by_node_wh["node_fast"] == pytest.approx(3.0, abs=1e-3)
    assert summary.total_wh == pytest.approx(6.0, abs=1e-3)
    assert summary.total_kwh == pytest.approx(0.006, abs=1e-4)
    assert summary.by_run_wh["run1"] == pytest.approx(6.0, abs=1e-3)
    meter2.record([_tel("node_big", 150.0)], run_name="run1", now_ts=t0 + 572.5)
    summary_dup = meter2.summarize([_tel("node_big", 150.0)])
    assert summary_dup.peak_power_w == pytest.approx(600.0, abs=1e-2)


def test_parse_train_log_line_and_render_all_tui_views() -> None:
    parsed = parse_train_log_line(
        "run1",
        '{"step": 100, "of": 627, "loss": 0.421, "kl": 0.018, "tok_per_s": 135, "min": 60.0}',
    )
    assert parsed["active_train_run"] == "run1"
    assert parsed["active_train_step"] == 100
    assert parsed["active_train_total"] == 627
    assert parsed["active_train_eta_min"] == pytest.approx(316.2, abs=0.2)

    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    snap = {
        "at_utc": "2026-12-14T00:00:00Z",
        "local_time": "2026-12-14 09:00:00",
        "topology": cfg.topology.model_dump(),
        "nodes_cfg": [cfg.nodes[0].model_dump()],  # simulate node_fast detached while historical slot remains
        "telemetries": [
            NodeTelemetry(
                at_utc="2026-12-14T00:00:00Z",
                node_id="node_big",
                label="Big Node",
                online=True,
                gpu_name="GPU-BIG",
                gpu_util_pct=98.0,
                mem_used_mib=82000.0,
                mem_total_mib=124600.0,
                power_w=145.0,
                power_limit_w=170.0,
                temp_c=68.0,
                **parsed,
            ).model_dump()
        ],
        "energy": {
            "total_wh": 420.5,
            "total_kwh": 0.4205,
            "today_wh": 420.5,
            "session_wh": 12.3,
            "live_cluster_w": 145.0,
            "avg_power_w": 140.0,
            "peak_power_w": 165.0,
            "sample_count": 20,
            "metered_hours": 3.0,
            "by_node_wh": {"node_big": 420.5},
            "by_node_live_w": {"node_big": 145.0},
            "by_run_wh": {"run1": 420.5},
            "inferred_active_wh": 0.0,
            "kwh_rate": 160.0,
            "currency": "KRW",
            "meter_pid": 12345,
            "meter_active": True,
        },
        "power_series": [{"at_utc": "2026-12-14T00:00:00Z", "total_w": 145.0, "nodes": {"node_big": 145.0}}],
        "schedule": {
            "saved": True,
            "run_name": "run1",
            "status": "running",
            "makespan_min": ms,
            "node_speed_scale": {"node_big": 1.0},
            "slots": [s.model_dump() for s in slots],
            "rebalance_events": [],
        },
        "audit": {
            "current_makespan_min": ms,
            "optimal_makespan_min": ms,
            "saved_min": 0.0,
            "current_skew_min": 10.0,
            "optimal_skew_min": 10.0,
            "findings": [],
        },
        "history": [],
    }
    for view in ("overview", "audit", "energy", "history"):
        txt = render_tui_snapshot(snap, view=view)
        assert "0.4205 kWh" in txt
        if view == "overview":
            assert "node_fast*" in txt  # detached node rendered safely without crashing
            assert "100/627" in txt
    narrow = render_tui_snapshot(snap, view="overview", term_cols=80)
    wide = render_tui_snapshot(snap, view="overview", term_cols=130)
    assert len(wide.splitlines()[0]) > len(narrow.splitlines()[0])


def test_plan_vs_live_progress_overlap_overrun_and_early() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    plan_train = next(s for s in base_slots if s.task_id == "train-s1")
    plan_dur = plan_train.est_min

    tel_over = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="running",
            active_train_pid=4242,
            active_train_step=251,
            active_train_total=627,
            active_train_elapsed_min=round((plan_dur + 90.0) * 0.4, 1),
            active_train_eta_min=round((plan_dur + 90.0) * 0.6, 1),
        )
    ]
    over_slots, plan_ms_o, live_ms_o, now_min, status = overlay_live_telemetry_on_schedule(
        cfg, base_slots, base_ms, tel_over
    )
    assert status == "running"
    assert live_ms_o > plan_ms_o + 80.0
    assert now_min is not None and now_min > plan_train.start_min
    o_slot = next(s for s in over_slots if s["task_id"] == "train-s1")
    assert o_slot["status"] == "running"
    assert o_slot["progress_pct"] == pytest.approx(40.0, abs=0.2)
    assert o_slot["planned_end_min"] == pytest.approx(plan_train.end_min, abs=0.2)
    assert o_slot["live_delta_min"] == pytest.approx(90.0, abs=1.0)

    tel_fast = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="running",
            active_train_pid=4242,
            active_train_step=314,
            active_train_total=627,
            active_train_elapsed_min=round((plan_dur - 80.0) * 0.5, 1),
            active_train_eta_min=round((plan_dur - 80.0) * 0.5, 1),
        )
    ]
    fast_slots, plan_ms2, live_ms2, _, _ = overlay_live_telemetry_on_schedule(cfg, base_slots, base_ms, tel_fast)
    assert live_ms2 < plan_ms2 - 70.0
    f_slot = next(s for s in fast_slots if s["task_id"] == "train-s1")
    assert f_slot["live_delta_min"] == pytest.approx(-80.0, abs=1.0)

    tel_paused = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="paused",
            active_train_age_min=12.0,
            active_train_step=60,
            active_train_total=627,
            active_train_elapsed_min=31.0,
            active_train_eta_min=375.0,
        )
    ]
    p_slots, _, _, _, p_status = overlay_live_telemetry_on_schedule(cfg, base_slots, base_ms, tel_paused)
    assert p_status == "paused"
    p_slot = next(s for s in p_slots if s["task_id"] == "train-s1")
    assert p_slot["status"] == "paused"


def test_cli_plan_audit_rebalance_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REFINEDML_TOPOLOGY", raising=False)
    get_settings.cache_clear()
    topo = _write_dual_topology_toml(tmp_path)
    runner = CliRunner()

    # Omitting --topology must fail cleanly rather than picking a hardcoded file
    res_missing = runner.invoke(app, ["plan", "--no-history"])
    assert res_missing.exit_code != 0

    res_plan = runner.invoke(app, ["plan", "--topology", str(topo), "--no-history"])
    assert res_plan.exit_code == 0, res_plan.output
    assert "Progress Overlap Gantt" in res_plan.output

    res_audit = runner.invoke(app, ["audit", "--topology", str(topo), "--no-history"])
    assert res_audit.exit_code == 0, res_audit.output
    assert "Placement Optimization Audit" in res_audit.output

    res_drop = runner.invoke(
        app, ["rebalance", "--topology", str(topo), "--run-name", "cli-test-drop", "--drop-node", "node_fast"]
    )
    assert res_drop.exit_code == 0, res_drop.output
    assert "MOVED:" in res_drop.output

    res_nodes = runner.invoke(app, ["nodes", "--topology", str(topo), "--no-probe"])
    assert res_nodes.exit_code == 0, res_nodes.output
    assert "node_big" in res_nodes.output and "node_fast" in res_nodes.output


def test_viewport_frame_prevents_scroll_overflow_and_wraps() -> None:
    tall_frame = "\n".join(f"line-{i:02d} " + ("x" * 120) for i in range(40))
    rendered, sc = _format_viewport_frame(tall_frame, cols=80, rows=20, scroll=4)
    assert rendered.startswith("\x1b[H")
    assert rendered.endswith("\x1b[K\x1b[J")
    body = rendered[len("\x1b[H") : -len("\x1b[K\x1b[J")].split("\x1b[K\n")
    assert len(body) == 20
    assert all(len(ln) <= 79 for ln in body)
    assert sc == 4
    assert "scroll 5-" in body[-1]


def test_node_profile_model_validation() -> None:
    n = NodeProfile(id="gpu-x", label="Test GPU", mem_gib=24.0, bw_gbs=500.0, transport="auto")
    assert n.enabled is True
    assert n.tdp_w == 300.0


def test_parse_train_series_and_eval_diag_and_tui_train_view() -> None:
    sft_lines = [
        '{"step": 5, "of": 627, "loss": 0.912, "ban": 0.41, "words": 0.19, "kl": 0.08, "tok_per_s": 285.0, "lr": 1.2e-5, "peak_gib": 74.2, "min": 2.1, "oom": [0, 0, 0]}',
        '{"step": 10, "of": 627, "loss": 0.512, "ban": 0.22, "words": 0.13, "kl": 0.31, "tok_per_s": 307.0, "lr": 2.0e-5, "peak_gib": 78.9, "min": 4.0, "oom": [0, 0, 0]}',
        "not json",
    ]
    pts = parse_train_series_lines(sft_lines)
    assert len(pts) == 2
    assert pts[0]["step"] == 5 and pts[1]["loss"] == pytest.approx(0.512)
    assert pts[1]["ban"] == pytest.approx(0.22) and pts[1]["kl"] == pytest.approx(0.31)
    assert pts[1]["tok_per_s"] == pytest.approx(307.0) and pts[1]["oom"] == 0

    diag_txt = "\n".join(
        [
            "=== val ko_val.jsonl ===",
            "  val loss 0.3412",
            "=== val en_val.jsonl ===",
            "  val loss 0.2891",
            "diag T=0.7  own_oth 0.0124  own_en 0.0041  CE 0.3910  H 0.5120",
        ]
    )
    ev = _parse_eval_diag_text(diag_txt)
    assert ev["vals"] == {"ko_val": 0.3412, "en_val": 0.2891}
    assert ev["diag"] == {"own_oth": 0.0124, "own_en": 0.0041, "ce": 0.391, "h": 0.512}

    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    base_snap = {
        "at_utc": "2026-12-14T00:00:00Z",
        "local_time": "2026-12-14 09:05:00",
        "topology": cfg.topology.model_dump(),
        "nodes_cfg": [n.model_dump() for n in cfg.nodes],
        "telemetries": [],
        "energy": {
            "live_cluster_w": 46.0,
            "avg_power_w": 45.0,
            "peak_power_w": 55.0,
            "total_wh": 200.0,
            "total_kwh": 0.2,
            "today_wh": 200.0,
            "session_wh": 20.0,
            "sample_count": 10,
            "metered_hours": 1.5,
            "by_node_wh": {"node_big": 200.0},
            "by_node_live_w": {"node_big": 46.0},
            "by_run_wh": {"run1": 200.0},
            "inferred_active_wh": 0.0,
            "kwh_rate": 160.0,
            "currency": "KRW",
            "meter_pid": 123,
            "meter_active": True,
        },
        "power_series": [],
        "train_metrics": {"run_name": "run1", "node_id": "node_big", "state": "running", "points": pts, "eval": ev},
        "schedule": {
            "saved": False,
            "run_name": "run1",
            "status": "running",
            "makespan_min": ms,
            "node_speed_scale": {"node_big": 1.0},
            "slots": [s.model_dump() for s in slots],
            "rebalance_events": [],
        },
        "audit": {"saved_min": 0.0, "findings": []},
        "history": [],
    }
    txt_sft = render_tui_snapshot(base_snap, view="train", term_cols=110)
    assert "TRAINING METRICS TREND: run1" in txt_sft
    assert "SFT loss" in txt_sft and "Scr ban" in txt_sft and "Fwd KL" in txt_sft
    assert "ko_val=0.3412" in txt_sft and "own_oth=0.0124" in txt_sft


def test_eval_progress_overlay_advances_slots_and_now() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    tel_done = [
        NodeTelemetry(
            at_utc="2026-12-14T02:00:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="completed",
            active_train_step=627,
            active_train_total=627,
            active_train_elapsed_min=85.0,
            active_train_eta_min=0.0,
        )
    ]
    base_by_id = {s.task_id: s for s in base_slots}
    pf_plan = base_by_id["eval-pfgen-b"].est_min
    core_plan = base_by_id["eval-core-s0"].est_min
    ev_prog = {
        "gate-agentic": {"status": "done", "progress_pct": 100.0, "done": 24, "total": 24, "elapsed_min": 1.5},
        "eval-core-s0": {
            "status": "done",
            "progress_pct": 100.0,
            "done": 1106,
            "total": 1106,
            "elapsed_min": round(core_plan * 0.5, 1),
        },
        "eval-pfgen-b": {
            "status": "running",
            "progress_pct": 40.0,
            "done": 6,
            "total": 15,
            "elapsed_min": 17.0,
            "projected_min": round(pf_plan + 75.0, 1),
        },
    }
    slots, _, _, now_min, status = overlay_live_telemetry_on_schedule(
        cfg, base_slots, base_ms, tel_done, eval_progress=ev_prog
    )
    assert status == "running"
    by_id = {s["task_id"]: s for s in slots}
    assert by_id["train-s1"]["status"] == "done" and by_id["train-s1"]["live_delta_min"] < 0
    assert by_id["gate-agentic"]["status"] == "done" and by_id["gate-agentic"]["progress_pct"] == 100.0
    assert by_id["eval-core-s0"]["status"] == "done" and by_id["eval-core-s0"]["live_delta_min"] < -10.0
    assert by_id["eval-pfgen-b"]["status"] == "running"
    assert by_id["eval-pfgen-b"]["live_delta_min"] == pytest.approx(75.0, abs=0.5)
    assert by_id["score-summary"]["live_delta_min"] == pytest.approx(0.0, abs=0.2)
    assert by_id["eval-pfgen-b"]["on_critical_path"] is True
    assert now_min is not None and now_min > by_id["eval-core-s0"]["start_min"]


def test_mid_task_node_migration_splits_timeline_segments() -> None:
    """Mid-step migration (node_big -> node_fast) preserves historical segment + resumed segment."""
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    # Pin eval-pfgen-b originally on node_big so we deterministically test node_big -> node_fast migration
    for s in base_slots:
        if s.task_id == "eval-pfgen-b":
            s.node_id = s.planned_node_id = "node_big"
    tel_done = [
        NodeTelemetry(
            at_utc="2026-12-14T03:30:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="completed",
            active_train_step=627,
            active_train_total=627,
            active_train_elapsed_min=90.0,
            active_train_eta_min=0.0,
        )
    ]
    t0 = 1_700_000_000.0
    ev_prog = {
        "gate-agentic": {"status": "done", "progress_pct": 100.0, "elapsed_min": 1.2},
        "eval-core-s0": {"status": "done", "progress_pct": 100.0, "elapsed_min": 21.0},
        "teacher-judge": {"status": "done", "progress_pct": 100.0, "elapsed_min": 5.0},
        "eval-pfgen-a": {"status": "done", "progress_pct": 100.0, "elapsed_min": 28.0},
        "eval-pfgen-b": {
            "status": "running",
            "progress_pct": 65.0,
            "elapsed_min": 38.0,
            "projected_min": 52.0,
            "t0_ts": t0,
            "trial_mtimes": [t0 + i * 100.0 for i in range(1, 19)] + [t0 + 1900.0 + j * 65.0 for j in range(1, 5)],
        },
    }
    slots, _, _, _, status = overlay_live_telemetry_on_schedule(
        cfg,
        base_slots,
        base_ms,
        tel_done,
        eval_progress=ev_prog,
        live_eval_nodes={"eval-pfgen-b": ("node_fast", t0 + 1850.0)},
    )
    assert status == "running"
    by_id = {s["task_id"]: s for s in slots}
    migrated = by_id["eval-pfgen-b"]
    assert migrated["planned_node_id"] == "node_big"
    assert migrated["node_id"] == "node_fast"
    assert len(migrated["segments"]) == 2
    s1, s2 = migrated["segments"]
    assert s1["node_id"] == "node_big" and s1["status"] == "done"
    assert s1["end_min"] - s1["start_min"] == pytest.approx(30.0, abs=0.2)
    assert s2["node_id"] == "node_fast" and s2["status"] == "running"
    assert s2["start_min"] >= s1["end_min"]
    assert s1["start_min"] >= by_id["gate-agentic"]["end_min"]


def test_skip_tasks_marks_slots_skipped_and_rejects_unknown() -> None:
    cfg = _make_dual_topology()
    slots, makespan = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="skip-test",
        topology_name=cfg.topology.name,
        tag="skip0",
        created_utc="2026-12-15T00:00:00Z",
        updated_utc="2026-12-15T00:00:00Z",
        slots=slots,
        makespan_min=makespan,
        status="running",
    )
    skipped = apply_skip_tasks(state, ["train-s1"])
    assert skipped == {"train-s1"}
    slot = next(s for s in state.slots if s.task_id == "train-s1")
    assert slot.status == "skipped" and slot.exit_code == 0 and slot.actual_min == 0.0
    assert slot.start_min == 0.0 and slot.end_min == 0.0
    fixed_skip = {s.task_id: s for s in state.slots if s.task_id in skipped}
    slots2, makespan2 = compute_schedule(cfg, optimize=True, fixed_slots=fixed_skip)
    assert makespan2 < makespan * 0.7
    assert next(s for s in slots2 if s.task_id == "gate-agentic").start_min <= 2.0
    assert apply_skip_tasks(state, ["train-s1"]) == set()
    with pytest.raises(ValueError, match="unknown task id"):
        apply_skip_tasks(state, ["no-such-task"])


def test_critical_path_trace_ends_with_several_skipped_tasks_per_node() -> None:
    cfg = _make_dual_topology()
    slots, makespan = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="skip-many",
        topology_name=cfg.topology.name,
        tag="skip0",
        created_utc="2026-12-15T00:00:00Z",
        updated_utc="2026-12-15T00:00:00Z",
        slots=slots,
        makespan_min=makespan,
        status="running",
    )
    apply_skip_tasks(
        state,
        [
            "data-verify",
            "train-s1",
            "diag-loop-64k",
            "gate-agentic",
            "eval-core-s0",
            "eval-meme",
            "eval-sandglass",
            "eval-euro6",
            "eval-humaneval",
            "eval-mmlu",
            "eval-pfgen-a",
            "eval-pfgen-b",
        ],
    )
    fixed = {s.task_id: s for s in state.slots if s.status == "skipped"}
    counts = {n: sum(1 for s in fixed.values() if s.node_id == n) for n in ("node_big", "node_fast")}
    assert sum(counts.values()) == 12
    assert all(v >= 2 for v in counts.values()), counts

    planned: dict[str, object] = {}

    def _plan() -> None:
        planned["slots"], planned["makespan"] = compute_schedule(cfg, optimize=True, fixed_slots=fixed)

    worker = threading.Thread(target=_plan, daemon=True)
    worker.start()
    worker.join(60.0)
    assert not worker.is_alive(), "critical-path trace did not terminate"
    resumed = planned["slots"]
    assert all(next(s for s in resumed if s.task_id == tid).start_min == 0.0 for tid in fixed)
    assert planned["makespan"] < makespan


def test_var_overrides_and_basalt_config_writer(tmp_path: Path) -> None:
    cfg = _make_eval_only_topology()
    updated, notes = apply_topology_overrides(
        cfg,
        topo_vars=["eval_pack=models/Alt.basalt", "student_model=alt-model"],
    )
    assert updated.vars["eval_pack"] == "models/Alt.basalt"
    assert updated.vars["student_model"] == "alt-model"
    assert any("eval_pack=models/Alt.basalt" in n for n in notes)

    slots, ms = compute_schedule(updated, optimize=True)
    assert len(slots) == len(updated.tasks) and ms > 0
    by_id = {s.task_id: s for s in slots}
    assert by_id["gate-agentic-70k"].node_id == "node_big"
    assert by_id["score-summary"].node_id == "node_fast"

    from engines.basalt.prepare_eval import write_basalt_config

    out_cfg = tmp_path / "basalt-alt.json"
    write_basalt_config(
        out=out_cfg,
        pack_path=tmp_path / "Alt.basalt",
        alias="alt-model",
        ctx=131072,
        kv="nvfp4",
        max_running=16,
        gpu=1,
        port=8096,
        ple_io="none",
        spec=16,
        drafter="auto",
        vram_reserve_mib=256,
        ram_reserve_mib=16384,
    )
    written = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert written["engine"]["ram-reserve-mib"] == 16384
    assert written["engine"]["fit-max-tokens"] is True
    m0 = written["models"][0]
    assert "ple-io" not in m0
    assert "drafter" not in m0
    assert m0["spec"] == 16 and m0["kv"] == "nvfp4"


def test_rolling_pending_plan_locks_started_tasks_and_clamps_outliers() -> None:
    """Pending tasks continuously roll planned_* forward from live speeds; started/done tasks stay locked."""
    cfg = _make_eval_only_topology()
    slots, init_ms = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="rolling-test",
        topology_name=cfg.topology.name,
        tag="roll0",
        created_utc="2026-12-21T00:00:00Z",
        updated_utc="2026-12-21T00:00:00Z",
        node_speed_scale={n.id: 1.0 for n in cfg.nodes},
        slots=slots,
        makespan_min=init_ms,
        initial_makespan_min=init_ms,
        status="running",
    )
    orig_map = {s.task_id: s for s in slots}
    sand_orig = orig_map["eval-sandglass"]
    st1, _ = rebalance_schedule(
        cfg,
        state,
        trigger_task="eval-sandglass",
        actual_min=round(sand_orig.est_min * 4.0, 1),
        auto_advance_past=False,
    )
    assert st1.initial_makespan_min == pytest.approx(init_ms, abs=0.05)
    assert st1.node_workload_scale[f"{sand_orig.node_id}:{sand_orig.workload}"] <= 1.70
    by_id = {s.task_id: s for s in st1.slots}
    done_sand = by_id["eval-sandglass"]
    assert done_sand.status == "done"
    assert done_sand.planned_start_min == pytest.approx(sand_orig.planned_start_min, abs=0.05)
    assert done_sand.planned_end_min == pytest.approx(sand_orig.planned_end_min, abs=0.05)
    assert done_sand.live_delta_min is not None and done_sand.live_delta_min > sand_orig.est_min * 2.5

    pending_slots = [s for s in st1.slots if s.status == "pending"]
    assert pending_slots
    for ps in pending_slots:
        assert ps.planned_start_min == pytest.approx(ps.start_min, abs=0.01)
        assert ps.planned_end_min == pytest.approx(ps.end_min, abs=0.01)
        assert ps.planned_node_id == ps.node_id
        assert ps.live_delta_min == pytest.approx(0.0, abs=0.01)

    over_slots, plan_ms, live_ms, _, _ = overlay_live_telemetry_on_schedule(
        cfg,
        st1.slots,
        st1.makespan_min,
        [],
        speed_scale={**st1.node_speed_scale, **st1.node_workload_scale},
        initial_makespan_min=st1.initial_makespan_min,
    )
    assert plan_ms == pytest.approx(init_ms, abs=0.2)
    assert live_ms > plan_ms + 5.0
    for os_ in over_slots:
        if os_["status"] == "pending":
            assert os_["planned_end_min"] - os_["planned_start_min"] == pytest.approx(os_["est_min"], abs=0.05)
            assert os_["planned_node_id"] == os_["node_id"]

    # Early-finish calibration invariant
    pf_b = next(s for s in st1.slots if s.task_id == "eval-pfgen-b").model_copy(deep=True)
    pf_b.status = "running"
    pf_b.start_min = 100.0
    pf_b.end_min = 106.0
    pf_b.est_min = 6.0
    pf_b.planned_start_min = 100.0
    pf_b.planned_end_min = 120.0
    pf_b.planned_node_id = pf_b.node_id
    early_slots, _ = compute_schedule(cfg, optimize=True, fixed_slots={pf_b.task_id: pf_b}, now_min=102.0)
    early_by_id = {s.task_id: s for s in early_slots}
    assert early_by_id[pf_b.task_id].planned_end_min == pytest.approx(120.0, abs=0.05)
    assert early_by_id[pf_b.task_id].live_delta_min == pytest.approx(-14.0, abs=0.1)
    pending_early = [s for s in early_slots if s.status == "pending"]
    for ps in pending_early:
        assert ps.planned_start_min == pytest.approx(ps.start_min, abs=0.02)
        assert ps.planned_end_min == pytest.approx(ps.end_min, abs=0.02)
    on_same_pending = sorted(
        (s for s in pending_early if (s.planned_node_id or s.node_id) == pf_b.node_id),
        key=lambda x: (x.planned_start_min or 0.0, x.planned_end_min or 0.0),
    )
    assert on_same_pending and (on_same_pending[0].planned_start_min or 0.0) <= 106.5
    for prev_s, next_s in itertools.pairwise(on_same_pending):
        assert (next_s.planned_start_min or 0.0) >= (prev_s.planned_end_min or 0.0) - 0.02


def test_ibench_merge_shards_deduplicates_resumed_single_file(tmp_path: Path) -> None:
    import importlib.util

    script = REPO / "refinedml" / "eval" / "scripts" / "p4_ibench_score.py"
    spec = importlib.util.spec_from_file_location("p4_ibench_score_mod", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pred = tmp_path / "pred.demo-nd.jsonl"
    rows = [
        {"sentence_id": "s1", "prediction": "old-1"},
        {"sentence_id": "s2", "prediction": "v2"},
        {"sentence_id": "s1", "prediction": "new-1"},
    ]
    pred.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = mod.merge_shards(tmp_path, "demo-nd", "sentence_id")
    deduped = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(deduped) == 2
    assert {r["sentence_id"]: r["prediction"] for r in deduped} == {"s1": "new-1", "s2": "v2"}


def test_dashboard_overlay_handles_legacy_or_cross_topology_task_ids() -> None:
    cfg = _make_dual_topology()
    assert _ancestor_ids(cfg, "nonexistent-legacy-task") == set()

    legacy_slots = [
        ScheduledSlot(
            task_id="teacher-judge-eye",
            name="Legacy Combined Teacher Judge",
            role="eval",
            node_id="node_fast",
            planned_node_id="node_fast",
            workload="compute_heavy",
            start_min=0.0,
            end_min=15.0,
            est_min=15.0,
            planned_start_min=0.0,
            planned_end_min=15.0,
            status="done",
            progress_pct=100.0,
            actual_min=15.0,
        )
    ]
    over_slots, plan_ms, live_ms, _, eff_status = overlay_live_telemetry_on_schedule(
        cfg,
        legacy_slots,
        15.0,
        [],
        eval_progress={"teacher-judge-eye": {"status": "done", "progress_pct": 100.0, "elapsed_min": 15.0}},
    )
    assert len(over_slots) == 1
    assert over_slots[0]["task_id"] == "teacher-judge-eye"
    assert eff_status == "completed"
    assert live_ms == pytest.approx(15.0, abs=0.2)
    assert plan_ms == pytest.approx(15.0, abs=0.2)


def test_train_slot_progress_pct_matches_time_axis_now_cursor() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    tel = [
        NodeTelemetry(
            at_utc="2026-12-21T02:25:00Z",
            node_id="node_big",
            label="Big Node",
            online=True,
            active_train_run="run1",
            active_train_state="running",
            active_train_pid=1234,
            active_train_step=50,
            active_train_total=572,
            active_train_elapsed_min=10.1,
            active_train_eta_min=156.4,
        )
    ]
    over_slots, _, _, now_min, _ = overlay_live_telemetry_on_schedule(cfg, base_slots, base_ms, tel)
    tr = next(s for s in over_slots if s["task_id"] == "train-s1")
    assert now_min is not None
    green_end = tr["start_min"] + (tr["end_min"] - tr["start_min"]) * (tr["progress_pct"] / 100.0)
    assert green_end == pytest.approx(now_min, abs=0.2)


def test_io_cpu_and_cached_data_fastpasses_never_pollute_train_or_gpu_scales(tmp_path: Path) -> None:
    cfg = _make_dual_topology()
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}

    hist = tmp_path / "history.jsonl"
    recs = [
        HistoryRecord(
            at_utc="2026-12-21T02:07:38Z",
            run_name="run1",
            topology=cfg.topology.name,
            task_id="ensure-shard",
            node_id="node_fast",
            role="data",
            workload="compute_heavy",
            est_min=1.9,
            actual_min=0.46,
            drift_pct=-75.8,
            exit_code=0,
            work_units=8.0,
        ),
        HistoryRecord(
            at_utc="2026-12-21T02:13:41Z",
            run_name="run1",
            topology=cfg.topology.name,
            task_id="data-verify",
            node_id="node_big",
            role="data",
            workload="io_cpu",
            est_min=1.0,
            actual_min=0.06,
            drift_pct=-94.0,
            exit_code=0,
            work_units=1.0,
        ),
    ]
    hist.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")
    emp = load_empirical_speed_scales(cfg, path=hist)
    assert "node_fast" not in emp
    assert "node_fast:compute_heavy" not in emp
    assert "node_big" not in emp
    assert "node_big:train" not in emp

    scales = {"node_big": 1.0, "node_fast": 1.0}
    wl_scales: dict[str, float] = {}
    _update_ewma_speed_scales(scales, wl_scales, "node_big", "io_cpu", 1.0, 0.06, role="data")
    _update_ewma_speed_scales(scales, wl_scales, "node_fast", "compute_heavy", 1.9, 0.05, role="data")
    assert scales["node_big"] == 1.0
    assert scales["node_fast"] == 1.0
    assert "node_fast:compute_heavy" not in wl_scales

    train_est_clean = estimate_duration_min(tasks["train-s1"], nodes["node_big"], nodes, speed_scale={"node_big": 0.5})
    train_est_base = estimate_duration_min(tasks["train-s1"], nodes["node_big"], nodes, speed_scale={})
    assert train_est_clean == pytest.approx(train_est_base, abs=0.01)


def test_running_task_without_eval_progress_reports_nonzero_wall_progress() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.now(UTC)
    run_start = (now - timedelta(minutes=200)).strftime("%Y-%m-%dT%H:%M:%SZ")
    diag_start = (now - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for s in base_slots:
        if s.task_id in ("data-verify", "train-s1"):
            s.status = "done"
            s.progress_pct = 100.0
        elif s.task_id == "diag-loop-64k":
            s.status = "running"
            s.progress_pct = 0.0
            s.actual_min = None
            s.started_at = diag_start
    over_slots, _, _, now_min, _ = overlay_live_telemetry_on_schedule(
        cfg, base_slots, base_ms, [], eval_progress={}, run_started_utc=run_start
    )
    diag = next(x for x in over_slots if x["task_id"] == "diag-loop-64k")
    assert now_min is not None and now_min > 195.0
    assert diag["actual_min"] is not None and diag["actual_min"] >= 14.0
    assert 10.0 <= diag["progress_pct"] <= 99.0


def test_fetch_train_metrics_series_run_override_falls_back_to_remote_ssh(monkeypatch: pytest.MonkeyPatch) -> None:
    import refinedml.dashboard as dash

    cfg = _make_dual_topology()
    monkeypatch.setattr(dash, "_read_local_train_run", lambda _run, _lim: ([], ""))
    sample_lines = [
        '{"step": 5, "of": 292, "loss": 1.12, "lr": 2.5e-5, "tok_per_s": 465, "kl": 0.14}',
        '{"step": 290, "of": 292, "loss": 0.49, "lr": 2.5e-6, "tok_per_s": 471, "kl": 0.15}',
    ]
    monkeypatch.setattr(
        dash,
        "_fetch_remote_train_run",
        lambda _cfg, run_name, _lim, _to: ("node_big", "completed", sample_lines, "val loss 0.4675 on 64\n"),
    )
    res = dash.fetch_train_metrics_series(cfg, [], limit=160, run_override="demo")
    assert res["run_name"] == "demo"
    assert res["node_id"] == "node_big"
    assert res["state"] == "completed"
    assert len(res["points"]) == 2
    assert res["points"][-1]["step"] == 290
    assert res["points"][-1]["loss"] == pytest.approx(0.49)


def test_work_conserving_backfills_ready_tasks_without_phantom_idle_gap() -> None:
    """When a high-rank task is blocked on a cross-node dependency (`eval-meme`), a node with already-ready
    tasks must immediately backfill them instead of leaving a phantom idle gap."""
    cfg = _make_dual_topology()
    base_slots, _ = compute_schedule(cfg, optimize=True)
    by_id = {s.task_id: s.model_copy(deep=True) for s in base_slots}

    done_windows = {
        "data-verify": ("node_big", 0.0, 0.13),
        "train-s1": ("node_big", 0.13, 73.16),
        "diag-loop-64k": ("node_big", 73.17, 102.85),
        "gate-agentic": ("node_fast", 73.17, 77.68),
        "eval-core-s0": ("node_fast", 77.67, 99.69),
        "eval-pfgen-a": ("node_fast", 99.69, 103.32),
    }
    fixed: dict[str, ScheduledSlot] = {}
    for tid, (nid, st, en) in done_windows.items():
        sl = by_id[tid]
        sl.node_id = sl.planned_node_id = nid
        sl.status = "done"
        sl.start_min = sl.planned_start_min = st
        sl.end_min = sl.planned_end_min = en
        sl.actual_min = round(en - st, 2)
        sl.progress_pct = 100.0
        fixed[tid] = sl

    for tid, nid, st, en in (("eval-pfgen-b", "node_fast", 103.32, 107.30), ("eval-meme", "node_big", 102.95, 112.74)):
        sl = by_id[tid]
        sl.node_id = sl.planned_node_id = nid
        sl.status = "running"
        sl.start_min = sl.planned_start_min = st
        sl.end_min = en
        sl.planned_end_min = round(st + 8.5, 2)
        sl.est_min = round(en - st, 2)
        fixed[tid] = sl

    full_fixed = dict(by_id)
    full_fixed.update(fixed)

    for preserve in (False, True):
        slots, _ = compute_schedule(
            cfg,
            optimize=not preserve,
            fixed_slots=full_fixed,
            now_min=104.8,
            preserve_pending_nodes=preserve,
        )
        fast_pending = sorted(
            (s for s in slots if s.node_id == "node_fast" and s.status == "pending"),
            key=lambda x: (x.start_min, x.task_id),
        )
        assert fast_pending, f"expected pending tasks on node_fast (preserve={preserve})"
        assert fast_pending[0].start_min == pytest.approx(107.30, abs=0.05)
        assert fast_pending[0].planned_start_min == pytest.approx(107.30, abs=0.05)
        non_final = [s for s in fast_pending if s.task_id != "score-summary"]
        for prev_s, next_s in itertools.pairwise(non_final):
            assert next_s.start_min - prev_s.end_min <= 0.05, (
                f"phantom gap between {prev_s.task_id} ({prev_s.end_min}) and {next_s.task_id} ({next_s.start_min})"
            )


def test_overlay_running_task_preserves_one_time_startup_overhead() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.now(UTC)
    run_start = (now - timedelta(minutes=109.85)).strftime("%Y-%m-%dT%H:%M:%SZ")
    task_start = (now - timedelta(minutes=2.73)).strftime("%Y-%m-%dT%H:%M:%SZ")

    for s in base_slots:
        if s.task_id in ("data-verify", "train-s1", "diag-loop-64k", "gate-agentic", "eval-core-s0", "eval-pfgen-a", "eval-pfgen-b"):
            s.status = "done"
            s.progress_pct = 100.0
            if s.task_id == "eval-pfgen-b":
                s.start_min = 103.32
                s.end_min = 107.12
                s.actual_min = 3.8
        elif s.task_id == "eval-euro6":
            s.node_id = s.planned_node_id = "node_fast"
            s.status = "running"
            s.start_min = s.planned_start_min = 107.12
            s.planned_end_min = 111.25
            s.est_min = 4.13
            s.end_min = 111.25
            s.started_at = task_start

    ev_prog = {
        "eval-euro6": {
            "status": "running",
            "progress_pct": 10.6,
            "done": 39,
            "total": 252,
            "elapsed_min": 0.8,
            "projected_min": 7.7,
        }
    }
    over_slots, _, _, now_min, _ = overlay_live_telemetry_on_schedule(
        cfg, base_slots, base_ms, [], eval_progress=ev_prog, run_started_utc=run_start
    )
    es = next(s for s in over_slots if s["task_id"] == "eval-euro6")
    assert now_min is not None
    assert 5.0 <= es["est_min"] <= 11.5, f"startup overhead got amplified: est_min={es['est_min']}"
    assert es["live_delta_min"] < 8.0


def test_rebalance_schedule_never_spins_with_skipped_zero_and_overrun_tasks() -> None:
    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="nospin",
        topology_name=cfg.topology.name,
        tag="nospin0",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T09:00:00Z",
        node_speed_scale={"node_big": 1.0, "node_fast": 1.0},
        slots=slots,
        makespan_min=ms,
        initial_makespan_min=ms,
        status="running",
    )
    apply_skip_tasks(state, ["data-verify", "train-s1", "diag-loop-64k"])
    for s in state.slots:
        if s.task_id == "gate-agentic":
            s.status = "done"
            s.start_min = 0.0
            s.end_min = 4.0
            s.actual_min = 4.0
        elif s.task_id == "eval-core-s0":
            s.status = "running"
            s.node_id = "node_fast"
            s.start_min = 4.0
            s.end_min = 20.0
        elif s.task_id == "eval-meme":
            s.status = "running"
            s.node_id = "node_big"
            s.start_min = 4.0
            s.end_min = 14.0
    t0 = time.monotonic()
    updated, ev = rebalance_schedule(cfg, state, trigger_task="eval-core-s0", actual_min=35.0, now_min=39.0)
    assert time.monotonic() - t0 < 2.0
    assert updated.makespan_min > 0.0
    assert ev.trigger_task == "eval-core-s0"


def test_node_exclusive_task_dispatched_before_movable_leaf_on_same_node() -> None:
    cfg = _make_dual_topology()
    slots, _ = compute_schedule(cfg, optimize=True)
    big_slots = sorted((s for s in slots if s.node_id == "node_big"), key=lambda x: x.start_min)
    g70 = next(s for s in big_slots if s.task_id == "gate-agentic-70k")
    diag = next(s for s in big_slots if s.task_id == "diag-loop-64k")
    fixed = {
        s.task_id: s.model_copy(
            update={"status": "done", "start_min": 0.0, "end_min": min(s.end_min, 100.0)}
        )
        for s in slots
        if s.task_id in ("data-verify", "train-s1", "gate-agentic", "diag-loop-64k", "eval-core-s0", "eval-meme")
    }
    forced_slots, _ = compute_schedule(cfg, optimize=False, fixed_slots=fixed, now_min=100.0)
    tasks_by_id = {t.id: t for t in cfg.tasks}
    big_leaves_after_diag = [
        s
        for s in big_slots
        if s.task_id not in ("gate-agentic-70k", "stop-big-server", "eval-meme", "eval-core-s0", "gate-agentic")
        and tasks_by_id[s.task_id].movable
        and s.start_min >= diag.end_min - 0.05
    ]
    for ml in big_leaves_after_diag:
        assert ml.start_min >= g70.end_min - 0.05
    big_pending = sorted(
        (s for s in forced_slots if s.node_id == "node_big" and s.status == "pending"), key=lambda x: x.start_min
    )
    assert big_pending and big_pending[0].task_id == "gate-agentic-70k"


def test_idle_work_steal_moves_task_to_fast_idle_node_and_blocks_bad_slow_steal() -> None:
    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    done_ids = {
        "data-verify",
        "train-s1",
        "gate-agentic",
        "diag-loop-64k",
        "eval-core-s0",
        "eval-pfgen-a",
        "eval-pfgen-b",
        "eval-meme",
        "eval-euro6",
        "eval-toolbatch",
        "teacher-meme-a",
        "eval-sandglass",
        "eval-humaneval",
        "eval-mmlu",
        "eval-insttrans-a",
        "eval-jaclean-pp15",
        "teacher-eye",
        "eval-jaclean-pp0",
        "teacher-judge",
        "eval-qe",
    }
    for s in slots:
        if s.task_id in done_ids:
            s.status = "done"
        elif s.task_id == "teacher-meme-b":
            s.status = "running"
            s.node_id = "node_big"
            s.start_min = 112.9
            s.end_min = 161.1
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "node_big"
            s.start_min = 161.1
            s.end_min = 179.9
        elif s.task_id == "gate-agentic-70k":
            s.status = "pending"
            s.node_id = "node_big"
            s.start_min = 179.9
            s.end_min = 185.0
    state = ScheduleRunState(
        run_name="steal-test",
        topology_name=cfg.topology.name,
        tag="steal0",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T10:35:00Z",
        node_speed_scale={"node_big": 1.0, "node_fast": 1.0},
        slots=slots,
        makespan_min=ms,
        status="running",
    )

    cand = select_work_steal_candidate(
        cfg, state, idle_node_id="node_fast", done_ids=done_ids, active_by_node={"node_big": 1, "node_fast": 0}, now_min=158.0
    )
    assert cand is not None
    steal_sl, _est_idle, eft_idle, eft_other = cand
    assert steal_sl.task_id == "eval-insttrans-b"
    assert eft_idle < eft_other - 10.0

    steal_sl.status = "done"
    cand_b = select_work_steal_candidate(
        cfg,
        state,
        idle_node_id="node_fast",
        done_ids=done_ids | {"eval-insttrans-b"},
        active_by_node={"node_big": 1, "node_fast": 0},
        now_min=158.0,
    )
    assert cand_b is None

    for s in state.slots:
        if s.task_id == "teacher-meme-b":
            s.status = "done"
        elif s.task_id == "teacher-judge":
            s.status = "running"
            s.node_id = "node_fast"
            s.start_min = 160.0
            s.end_min = 162.0
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "node_fast"
            s.start_min = 162.0
            s.end_min = 167.0
    cand_c = select_work_steal_candidate(
        cfg,
        state,
        idle_node_id="node_big",
        done_ids=(done_ids - {"teacher-judge"}) | {"teacher-meme-b"},
        active_by_node={"node_big": 0, "node_fast": 1},
        now_min=160.0,
    )
    assert cand_c is None


def test_maybe_rebalance_after_completion_triggers_on_peer_overrun_without_local_drift() -> None:
    cfg = _make_dual_topology()
    slots, _ = compute_schedule(cfg, optimize=True)
    done_ids = {
        "data-verify",
        "train-s1",
        "gate-agentic",
        "diag-loop-64k",
        "eval-core-s0",
        "eval-pfgen-a",
        "eval-pfgen-b",
        "eval-meme",
        "eval-euro6",
        "eval-toolbatch",
        "teacher-meme-a",
        "eval-sandglass",
        "eval-humaneval",
        "eval-mmlu",
        "eval-insttrans-a",
        "eval-jaclean-pp15",
        "teacher-eye",
    }
    for s in slots:
        if s.task_id in done_ids:
            s.status = "done"
            s.end_min = min(s.end_min, 157.80)
            s.start_min = min(s.start_min, s.end_min)
        elif s.task_id == "teacher-meme-b":
            s.status = "running"
            s.node_id = "node_big"
            s.start_min = 112.86
            s.est_min = 38.59
            s.end_min = 151.45
        elif s.task_id == "eval-jaclean-pp0":
            s.status = "done"
            s.node_id = "node_fast"
            s.start_min = 157.80
            s.est_min = 4.00
            s.actual_min = 4.86
            s.end_min = 162.66
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "node_big"
            s.start_min = 162.66
            s.end_min = 181.42
        elif s.task_id == "gate-agentic-70k":
            s.status = "pending"
            s.node_id = "node_big"
            s.start_min = 181.42
            s.end_min = 186.57
        elif s.task_id == "teacher-judge":
            s.status = "pending"
            s.node_id = "node_fast"
            s.start_min = 162.66
            s.end_min = 164.86
        elif s.task_id == "eval-qe":
            s.status = "pending"
            s.node_id = "node_fast"
            s.start_min = 164.86
            s.end_min = 167.86

    state = ScheduleRunState(
        run_name="overrun-test",
        topology_name=cfg.topology.name,
        tag="ovr0",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T10:42:00Z",
        node_speed_scale={"node_big": 1.0, "node_fast": 1.0},
        slots=slots,
        makespan_min=188.0,
        status="running",
    )
    updated, ev = maybe_rebalance_after_completion(
        cfg,
        state,
        trigger_task="eval-jaclean-pp0",
        actual_min=4.86,
        now_min=162.66,
        auto_rebalance=True,
    )
    assert ev is not None
    assert ev.reason == "peer_overrun"
    assert any("eval-insttrans-b: node_big -> node_fast" in m for m in ev.migrations)
    assert ev.new_makespan_min < ev.old_makespan_min - 8.0
    ib = next(s for s in updated.slots if s.task_id == "eval-insttrans-b")
    assert ib.node_id == "node_fast"


def test_overlay_never_fakes_pending_score_summary_or_ancestors_done_in_live_scheduler_run() -> None:
    cfg = _make_dual_topology()
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.now(UTC)
    run_start = (now - timedelta(minutes=170.5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ib_start = (now - timedelta(minutes=9.16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    done_ids = {
        "data-verify",
        "train-s1",
        "gate-agentic",
        "diag-loop-64k",
        "eval-core-s0",
        "eval-pfgen-a",
        "eval-pfgen-b",
        "eval-meme",
        "eval-euro6",
        "eval-toolbatch",
        "teacher-meme-a",
        "teacher-meme-b",
        "eval-sandglass",
        "eval-humaneval",
        "eval-mmlu",
        "eval-insttrans-a",
        "eval-jaclean-pp15",
        "teacher-eye",
        "eval-jaclean-pp0",
        "teacher-judge",
        "eval-qe",
    }
    for s in base_slots:
        if s.task_id in done_ids:
            s.status = "done"
            s.progress_pct = 100.0
            s.started_at = run_start
            s.end_min = min(s.end_min, 167.46)
        elif s.task_id == "eval-insttrans-b":
            s.status = "running"
            s.node_id = s.planned_node_id = "node_big"
            s.start_min = s.planned_start_min = 161.34
            s.est_min = 18.76
            s.end_min = s.planned_end_min = 180.10
            s.started_at = ib_start
        else:
            s.status = "pending"

    ev_prog = {
        "eval-insttrans-b": {"status": "running", "progress_pct": 33.0, "done": 99, "total": 300},
        "score-summary": {"status": "done", "progress_pct": 100.0, "done": 1, "total": 1, "elapsed_min": 1.4},
    }
    over_slots, _, _, now_min, eff_status = overlay_live_telemetry_on_schedule(
        cfg, base_slots, base_ms, [], eval_progress=ev_prog, run_started_utc=run_start
    )
    by_id = {s["task_id"]: s for s in over_slots}
    assert eff_status == "running"
    assert by_id["eval-insttrans-b"]["status"] == "running"
    assert by_id["gate-agentic-70k"]["status"] == "pending"
    assert by_id["stop-big-server"]["status"] == "pending"
    assert by_id["score-summary"]["status"] == "pending"
    assert now_min is not None and 169.0 <= now_min <= 172.0
    assert by_id["eval-insttrans-b"]["end_min"] > 184.0
    assert by_id["gate-agentic-70k"]["start_min"] >= by_id["eval-insttrans-b"]["end_min"] - 0.1
    assert by_id["score-summary"]["start_min"] >= by_id["gate-agentic-70k"]["end_min"] - 0.1


def test_detect_eval_progress_reads_insttrans_shards_and_gates_score_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from refinedml.dashboard import detect_eval_progress

    runs_dir = tmp_path / "runs"
    ev_dir = runs_dir / "eval"
    ib_it = runs_dir / "ibench" / "insttrans"
    ib_it.mkdir(parents=True)
    ev_dir.mkdir(parents=True)
    tag = "tsh0"
    (ib_it / f"pred.{tag}-nd.s1of2.jsonl").write_text("\n".join("{}" for _ in range(300)) + "\n", encoding="utf-8")
    (ib_it / f"pred.{tag}-nd.s2of2.jsonl").write_text("\n".join("{}" for _ in range(99)) + "\n", encoding="utf-8")
    (ev_dir / f"scorecard-{tag}.done").write_text("ok\n", encoding="utf-8")

    monkeypatch.setattr("refinedml.dashboard.resolve_path", lambda p: tmp_path / p)
    prog = detect_eval_progress(tag)
    assert prog["eval-insttrans-a"]["status"] == "done"
    assert prog["eval-insttrans-a"]["done"] == 300
    assert prog["eval-insttrans-b"]["status"] == "running"
    assert prog["eval-insttrans-b"]["done"] == 99
    assert prog["eval-insttrans-b"]["progress_pct"] == pytest.approx(33.0, abs=0.2)
    assert "score-summary" not in prog


def test_topology_hard_abort_kills_inflight_sibling_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When any hard-required task fails, the scheduler must immediately persist state.status='failed' and terminate
    all in-flight sibling processes across nodes instead of waiting for them to finish in pool.shutdown(wait=True)."""
    import sys
    import threading
    import time

    from refinedml.scheduler import _abort_active_runs, _run_on_node

    node_a = NodeProfile(id="n-a", label="Node A", transport="local", capabilities=["step"])
    active_runs: dict = {}
    proc_lock = threading.Lock()
    abort_ev = threading.Event()

    # Start a 30s sleeping sibling in a background thread
    t0 = time.monotonic()
    rc_holder: list[int] = []

    def _run_sleeper() -> None:
        rc = _run_on_node(
            node_a,
            f'"{sys.executable}" -c "import time; time.sleep(30)"',
            {},
            dry_run=False,
            task_id="sib-sleep",
            run_name="abort-test",
            active_runs=active_runs,
            proc_lock=proc_lock,
            abort_event=abort_ev,
        )
        rc_holder.append(rc)

    th = threading.Thread(target=_run_sleeper, daemon=True)
    th.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with proc_lock:
            if "sib-sleep" in active_runs:
                break
        time.sleep(0.05)
    assert "sib-sleep" in active_runs

    abort_ev.set()
    killed = _abort_active_runs(active_runs, proc_lock)
    th.join(timeout=8.0)
    elapsed = time.monotonic() - t0
    assert killed == ["sib-sleep"]
    assert not th.is_alive(), "sibling process was not terminated by topology hard-abort"
    assert elapsed < 8.0, f"hard-abort took {elapsed:.1f}s instead of killing immediately"
    assert rc_holder and rc_holder[0] != 0


def test_dashboard_failed_bar_never_painted_green_and_eval_strip_shows_failed() -> None:
    """Failed Gantt bars must never be buried under 100% green .prog fill, and eval-prog-strip must mark failed slots red."""
    from refinedml.dashboard import _WEB_HTML

    assert "seg.status === 'failed') && barPct > 0" not in _WEB_HTML
    assert "if (sl && sl.status === 'failed')" in _WEB_HTML
    assert "s.status === 'failed' ? '<span class=\"pill off\">failed</span>'" in _WEB_HTML


def test_teacher_pre_dispatch_imports_real_sync_symbols_and_handles_worker_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teacher pre-dispatch must resolve real refinedml.result_sync symbols (sync_results_from_remote,
    push_tag_inputs_to_remote) and an unexpected worker exception must fail cleanly instead of crashing uncaught."""
    import refinedml.result_sync as rs
    from refinedml.scheduler import run as run_schedule

    assert callable(rs.sync_results_from_remote)
    assert callable(rs.push_tag_inputs_to_remote)

    topo_file = tmp_path / "topo.toml"
    topo_file.write_text(
        """
[topology]
name = "teacher-sync-test"
max_hours = 1.0

[vars]
tag = "t0"

[[nodes]]
id = "ctrl"
label = "Controller"
transport = "local"
max_concurrent = 1
capabilities = ["teacher"]

[[nodes]]
id = "peer"
label = "Remote Peer"
transport = "ssh"
ssh_host_env = "TEST_PEER_SSH_HOST"
max_concurrent = 1
capabilities = ["eval"]

[[tasks]]
id = "teacher-step"
name = "Teacher Step"
role = "teacher"
workload = "compute_heavy"
est_minutes = 1.0
requires = ["teacher"]
cmd = "echo ok"
""",
        encoding="utf-8",
    )

    pulled: list[tuple[str, str]] = []
    monkeypatch.setenv("TEST_PEER_SSH_HOST", "example-peer")
    monkeypatch.setattr("refinedml.scheduler._state_path", lambda rn: tmp_path / f"{rn}.state.json")
    monkeypatch.setattr("refinedml.scheduler._load_history_medians", lambda **kw: {})
    monkeypatch.setattr("refinedml.scheduler._append_history", lambda rec: None)
    monkeypatch.setattr("refinedml.scheduler.EnergyMeterThread.start", lambda self: None)
    monkeypatch.setattr("refinedml.scheduler.EnergyMeterThread.stop", lambda self: None)
    monkeypatch.setattr("refinedml.scheduler.EnergyMeterThread.join", lambda self, timeout=None: None)
    monkeypatch.setattr(
        rs,
        "sync_results_from_remote",
        lambda cfg, *, tag, run_name="", dry_run=False, emit=None: (
            pulled.append((tag, run_name)),
            {"rows_added": 0, "files_copied": 0},
        )[1],
    )
    monkeypatch.setattr("refinedml.scheduler._run_on_node", lambda *a, **kw: 0)

    run_schedule(
        topology=topo_file,
        run_name="t-sync",
        tag="t0",
        dry_run=False,
        resume=False,
        optimize=False,
        auto_rebalance=False,
    )
    assert pulled == [("t0", "t-sync")]
    state_ok = ScheduleRunState.model_validate_json((tmp_path / "t-sync.state.json").read_text(encoding="utf-8"))
    assert state_ok.status == "completed"

    # Now verify an unexpected worker exception marks state='failed' instead of crashing uncaught.
    def _boom(*a, **kw):
        raise RuntimeError("simulated worker boom")

    monkeypatch.setattr("refinedml.scheduler._run_on_node", _boom)
    with pytest.raises(typer.Exit) as exc_info:
        run_schedule(
            topology=topo_file,
            run_name="t-boom",
            tag="t0",
            dry_run=False,
            resume=False,
            optimize=False,
            auto_rebalance=False,
        )
    assert exc_info.value.exit_code == 1
    state_fail = ScheduleRunState.model_validate_json((tmp_path / "t-boom.state.json").read_text(encoding="utf-8"))
    assert state_fail.status == "failed"
    assert state_fail.slots[0].status == "failed"


def test_mopd_and_oapl_dashboard_parsing_tui_and_pipeline_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dashboard natively parses MOPD (dom_gap t1/t2/t3, rev_kl, tok_s) and OAPL (delta_abs, kl, ent),
    renders distinct TUI views, and tracks `runs/pipeline/<base>/` rollout & adapter milestones."""
    from refinedml.dashboard import detect_mopd_pipeline

    mopd_lines = [
        '{"algo": "mopd", "step": 4, "of": 80, "loss": 0.241, "rev_kl": 0.042, "abs_gap": 0.285, "dom_gap": {"t1": 0.39, "t2": 0.21, "t3": 0.01}, "ent": 0.62, "gnorm": 0.85, "lr": 1e-5, "tok_s": 512.0, "min": 2.0, "peak_gib": 71.2}',
        '{"algo": "mopd", "step": 8, "of": 80, "loss": 0.132, "rev_kl": 0.025, "abs_gap": 0.140, "dom_gap": {"t1": 0.18, "t2": 0.11, "t3": 0.01}, "ent": 0.60, "gnorm": 0.55, "lr": 9e-6, "tok_s": 530.0, "min": 4.0, "peak_gib": 71.4}',
    ]
    m_pts = parse_train_series_lines(mopd_lines)
    assert len(m_pts) == 2 and m_pts[-1]["algo"] == "mopd"
    assert m_pts[-1]["dom_t1"] == pytest.approx(0.18) and m_pts[-1]["dom_t2"] == pytest.approx(0.11)
    assert m_pts[-1]["tok_per_s"] == pytest.approx(530.0)

    m_live = parse_train_log_line("demo_mopd_r1", mopd_lines[-1])
    assert m_live["active_train_step"] == 8 and m_live["active_train_total"] == 80
    assert m_live["active_train_tok_s"] == pytest.approx(530.0)
    assert m_live["active_train_kl"] == pytest.approx(0.140)

    oapl_lines = [
        '{"algo": "oapl", "step": 2, "of": 40, "loss": 0.195, "kl": 0.0002, "ent": 0.45, "ratio": 0.996, "delta_abs": 0.012, "gnorm": 0.52, "lr": 1e-5, "tok_s": 560.0, "min": 2.5, "peak_gib": 70.4}',
    ]
    o_pts = parse_train_series_lines(oapl_lines)
    assert len(o_pts) == 1 and o_pts[0]["algo"] == "oapl" and o_pts[0]["delta_abs"] == pytest.approx(0.012)

    cfg = _make_dual_topology()
    slots, ms = compute_schedule(cfg, optimize=True)
    snap = {
        "at_utc": "2026-12-28T00:00:00Z",
        "local_time": "2026-12-28 10:30:00",
        "topology": cfg.topology.model_dump(),
        "nodes_cfg": [n.model_dump() for n in cfg.nodes],
        "telemetries": [],
        "energy": {
            "live_cluster_w": 80.0,
            "avg_power_w": 75.0,
            "peak_power_w": 110.0,
            "total_wh": 100.0,
            "total_kwh": 0.1,
            "today_wh": 100.0,
            "session_wh": 10.0,
            "sample_count": 5,
            "metered_hours": 0.5,
            "by_node_wh": {},
            "by_node_live_w": {},
            "by_run_wh": {},
            "inferred_active_wh": 0.0,
            "kwh_rate": 0.0,
            "currency": "KRW",
            "meter_pid": None,
            "meter_active": False,
        },
        "power_series": [],
        "train_metrics": {"run_name": "demo_mopd_r1", "node_id": "node_big", "state": "running", "points": m_pts, "eval": {}},
        "schedule": {
            "saved": False,
            "run_name": "demo_mopd_r1",
            "status": "running",
            "makespan_min": ms,
            "node_speed_scale": {"node_big": 1.0},
            "slots": [s.model_dump() for s in slots],
            "rebalance_events": [],
        },
        "audit": {"saved_min": 0.0, "findings": []},
        "history": [],
    }
    tui_mopd = render_tui_snapshot(snap, view="train", term_cols=110)
    assert "MOPD los" in tui_mopd and "T1 FKL" in tui_mopd and "T2 FKL" in tui_mopd and "Dist JSD" in tui_mopd

    snap["train_metrics"] = {"run_name": "demo_oapl", "node_id": "node_big", "state": "running", "points": o_pts, "eval": {}}
    tui_oapl = render_tui_snapshot(snap, view="train", term_cols=110)
    assert "OAPL los" in tui_oapl and "|d logp|" in tui_oapl and "KL (k3)" in tui_oapl

    # Pipeline artifact detection strips stage suffix `_mopd_r1` -> finds `runs/pipeline/demo/`
    monkeypatch.setattr("refinedml.dashboard.resolve_path", lambda rel: tmp_path / rel)
    pdir = tmp_path / "runs" / "pipeline" / "demo"
    pdir.mkdir(parents=True)
    (pdir / "prompts_mopd.jsonl").write_text('{"id":"1"}\n{"id":"2"}\n', encoding="utf-8")
    (pdir / "rollouts_mopd_r1.jsonl").write_text('{"id":"1"}\n', encoding="utf-8")
    (pdir / "prompts_oapl.jsonl").write_text('{"id":"o1"}\n', encoding="utf-8")
    (pdir / "rollouts_oapl.jsonl").write_text(
        '{"id":"o1","rollouts":[{"reward":1.0},{"reward":-0.5}]}\n', encoding="utf-8"
    )
    t1_ad = tmp_path / "runs" / "train" / "demo_t1" / "final"
    t1_ad.mkdir(parents=True)
    (t1_ad / "adapter_model.safetensors").write_bytes(b"ok")

    pinfo = detect_mopd_pipeline("demo_mopd_r1")
    assert pinfo["pipeline_run"] == "demo"
    assert pinfo["t1_done"] is True and pinfo["t2_done"] is False
    assert pinfo["prompts_mopd"] == 2 and pinfo["rollouts_mopd_r1"] == 1
    assert pinfo["rollouts_oapl"] == 1 and pinfo["oapl_contrast"] == 1


def test_multi_teacher_pipeline_grouping_and_eval_diag_parsing() -> None:
    """Verify multi-teacher grouping into Stage 1 (T1/T2/T3), Stage 2 (MOPD), Stage 3 (OAPL) and BF16 val parsing."""
    from refinedml.dashboard import (
        _parse_eval_diag_text,
        _summarize_catalog_entry,
        build_multi_teacher_pipelines,
    )

    ev_txt = """
[mopd] === BF16 val: val-r5-core.jsonl ===
val loss 0.7205 on 64 | ans_loss 0.5445 | think_loss 2.3762
  ref_kl 0.15436 (stock_loss 0.9159, delta -0.1953)
[mopd] === BF16 val: val-r6-t2-ldoc.jsonl ===
val loss 0.4675 on 30 | ans_loss 0.3770 | think_loss 1.9930
  ref_kl 0.09830 (stock_loss 0.6105, delta -0.1430)
[mopd] === BF16 val: val-r5-preserve.jsonl ===
val loss 0.3011 on 34 | ans_loss 0.2243 | think_loss 0.3746
  ref_kl 0.04793 (stock_loss 0.2593, delta +0.0418)
"""
    ev = _parse_eval_diag_text(ev_txt)
    assert ev["vals"]["val-r5-core"] == pytest.approx(0.7205)
    assert ev["ans_vals"]["val-r5-core"] == pytest.approx(0.5445)
    assert ev["ref_kls"]["val-r5-preserve"] == pytest.approx(0.04793)
    assert ev["stock_vals"]["val-r5-core"] == pytest.approx(0.9159)

    cat = {
        "exp_t1": _summarize_catalog_entry(
            "exp_t1",
            "train_node",
            "completed",
            ['{"step": 10, "of": 10, "loss": 0.65, "kl": 0.18, "kl_only": 0.05, "tok_per_s": 440, "lr": 2.5e-6}'],
            ev_txt,
            100.0,
        ),
        "exp_t2": _summarize_catalog_entry(
            "exp_t2",
            "train_node",
            "completed",
            ['{"step": 10, "of": 10, "loss": 0.52, "kl": 0.12, "kl_only": 0.04, "tok_per_s": 420, "lr": 2.0e-6}'],
            "",
            101.0,
        ),
        "exp_mopd_r1": _summarize_catalog_entry(
            "exp_mopd_r1",
            "train_node",
            "completed",
            [
                '{"algo": "mopd", "step": 1, "of": 60, "loss": 0.21, "rev_kl": 0.04, "dom_gap": {"t1": 0.30, "t2": 0.20, "t3": 0.02}, "ent": 0.50, "tok_s": 540, "lr": 1e-5}',
                '{"algo": "mopd", "step": 60, "of": 60, "loss": 0.04, "rev_kl": 0.01, "dom_gap": {"t1": 0.06, "t2": 0.02, "t3": 0.03}, "ent": 0.42, "tok_s": 550, "lr": 2e-6}',
            ],
            ev_txt,
            102.0,
        ),
        "exp_oapl": _summarize_catalog_entry(
            "exp_oapl",
            "train_node",
            "completed",
            ['{"algo": "oapl", "step": 40, "of": 40, "loss": 0.14, "kl": 0.0001, "delta_abs": 0.009, "ent": 0.52, "gnorm": 0.6, "tok_s": 560, "lr": 8e-7}'],
            ev_txt,
            103.0,
        ),
    }
    clean_cat = {k: v for k, v in cat.items() if v is not None}
    mt = build_multi_teacher_pipelines(
        clean_cat,
        {"exp": {"prompts_mopd": 960, "rollouts_mopd_r1": 960, "prompts_oapl": 216, "rollouts_oapl": 216, "oapl_contrast": 140}},
        selected_run="exp_mopd_r1",
    )
    assert mt["selected_pipeline"] == "exp"
    pipe = mt["pipelines"]["exp"]
    assert pipe["status"] == "completed" and pipe["stages_done"] == 3
    assert [c["badge"] for c in pipe["stage1_teachers"]] == ["T1", "T2", "T3"]
    assert pipe["stage1_teachers"][2]["metrics"]["val_core"] == pytest.approx(0.9159)
    assert pipe["stage2_mopd"][0]["metrics"]["dom_t1_first"] == pytest.approx(0.30)
    assert pipe["stage2_mopd"][0]["metrics"]["dom_t1"] == pytest.approx(0.06)
    assert len(pipe["stage_rows"]) == 5  # T3 Stock + T1 + T2 + MOPD + OAPL




