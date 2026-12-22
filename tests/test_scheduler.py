"""Unit & integration tests for the dynamic multi-node scheduler, placement auditor, energy meter, and live TUI."""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

import pytest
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
from refinedml.models.scheduler import NodeProfile, NodeTelemetry, ScheduleRunState
from refinedml.scheduler import (
    app,
    apply_skip_tasks,
    apply_topology_overrides,
    audit_placement,
    compute_schedule,
    load_multi_topology,
    rebalance_schedule,
)

REPO = Path(__file__).resolve().parents[1]
TOPO_DUAL = REPO / "configs" / "topology-spark-5090.toml"
TOPO_LEGACY = REPO / "configs" / "topology-single-spark-24h.toml"


def test_load_dual_and_legacy_topologies() -> None:
    dual = load_multi_topology(TOPO_DUAL)
    assert dual.topology.mode == "multi-node-dag"
    assert [n.id for n in dual.nodes] == ["spark", "rtx5090"]
    assert len(dual.tasks) >= 8

    legacy = load_multi_topology(TOPO_LEGACY)
    assert legacy.topology.mode == "sequential"
    assert [n.id for n in legacy.nodes] == ["local"]
    assert len(legacy.tasks) >= 5
    slots, ms = compute_schedule(legacy, optimize=True)
    assert len(slots) == len(legacy.tasks)
    assert ms > 0


def test_audit_detects_suboptimal_placement_and_saves_makespan() -> None:
    cfg = load_multi_topology(TOPO_DUAL)
    # Deliberately force every movable eval task onto spark so 5090 sits idle
    bad_tasks = [t.model_copy(update={"preferred_node": "spark"}) if t.role == "eval" else t for t in cfg.tasks]
    bad_cfg = cfg.model_copy(update={"tasks": bad_tasks})
    rep = audit_placement(bad_cfg)
    assert rep["saved_min"] > 30.0
    suboptimal = [f for f in rep["findings"] if f.verdict == "SUBOPTIMAL"]
    assert len(suboptimal) >= 1
    assert rep["optimal_makespan_min"] < rep["current_makespan_min"]


def test_rebalance_on_faster_and_slower_drift() -> None:
    cfg = load_multi_topology(TOPO_DUAL)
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

    # Slower 5090 (eval-core-s0 takes 2x planned time) -> 5090 scale increases & pending tasks adapt
    plan_map = {s.task_id: s for s in slots}
    core_plan = plan_map["eval-core-s0"].est_min
    spark_tid = next(s.task_id for s in slots if s.node_id == "spark" and s.role == "eval")
    spark_plan = plan_map[spark_tid].est_min
    st_slow, ev_slow = rebalance_schedule(
        cfg,
        state,
        trigger_task="eval-core-s0",
        actual_min=round(core_plan * 2.0, 1),
        auto_advance_past=True,
    )
    assert ev_slow.drift_pct > 50.0
    assert st_slow.node_speed_scale["rtx5090"] > 1.15
    assert any(s.task_id == "eval-core-s0" and s.status == "done" for s in st_slow.slots)
    # Upstream ancestors must remain causally done before eval-core-s0
    slot_map = {s.task_id: s for s in st_slow.slots}
    assert slot_map["train-s1"].status == "done"
    assert slot_map["gate-agentic"].status == "done"
    assert slot_map["score-summary"].start_min >= slot_map["eval-core-s0"].end_min

    # Faster Spark (a spark eval finishes in 40% of planned time) -> Spark scale drops & makespan shrinks
    st_fast, ev_fast = rebalance_schedule(
        cfg,
        state,
        trigger_task=spark_tid,
        actual_min=round(spark_plan * 0.4, 1),
        auto_advance_past=True,
    )
    assert ev_fast.drift_pct < -50.0
    assert st_fast.node_speed_scale["spark"] < 0.85


def test_dynamic_topology_host_swap_drop_and_add_node(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_multi_topology(TOPO_DUAL)
    monkeypatch.delenv("SPARK_SSH_HOST", raising=False)
    monkeypatch.delenv("RTX5090_SSH_HOST", raising=False)
    monkeypatch.delenv("REFINEDML_LOCAL_NODE", raising=False)

    # 1) Controller swapped to DGX Spark with secondary GPU detached
    spark_node = next(n for n in cfg.nodes if n.id == "spark")
    gpu_node = next(n for n in cfg.nodes if n.id == "rtx5090")
    s_mode, _, s_gpu = resolve_node_transport(spark_node, local_gpus=[(0, "NVIDIA GB10")])
    e_mode, _, _ = resolve_node_transport(gpu_node, local_gpus=[(0, "NVIDIA GB10")])
    assert s_mode == "local" and s_gpu == 0
    assert e_mode == "offline"

    # 2) Multi-GPU host (e.g. GPU 0 + GPU 1) prefers configured gpu_index=1 when matching `match_gpu`
    e_mode_win, _, e_gpu_win = resolve_node_transport(
        gpu_node,
        local_gpus=[(0, "NVIDIA GeForce RTX 5090 Laptop GPU"), (1, "NVIDIA GeForce RTX 5090")],
    )
    assert e_mode_win == "local" and e_gpu_win == 1

    # 3) Mid-run removal of rtx5090 after gate-agentic already completed on rtx5090
    slots, ms = compute_schedule(cfg, optimize=True)
    for s in slots:
        if s.task_id in ("data-verify", "train-s1", "merge-q4", "gate-agentic"):
            s.status = "done"
            s.actual_min = s.est_min
    state = ScheduleRunState(
        run_name="drop-test",
        topology_name=cfg.topology.name,
        tag="t0",
        created_utc="2026-12-14T00:00:00Z",
        updated_utc="2026-12-14T00:00:00Z",
        node_speed_scale={"spark": 1.0, "rtx5090": 1.0},
        slots=slots,
        makespan_min=ms,
        status="running",
    )
    solo_cfg, notes = apply_topology_overrides(cfg, drop_nodes=["rtx5090"])
    assert any("dropped node `rtx5090`" in n for n in notes)
    st_solo, ev_solo = rebalance_schedule(solo_cfg, state, trigger_task=None, reason="topology_change")
    assert len(ev_solo.migrations) >= 1
    # Historical done task stays on rtx5090; all pending tasks migrate to spark cleanly
    for s in st_solo.slots:
        if s.status == "pending":
            assert s.node_id == "spark"
        elif s.task_id == "gate-agentic":
            assert s.node_id == "rtx5090"

    # 4) Mid-run addition of a 3rd high-speed GPU node reduces makespan and migrates pending tasks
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

    # Sample 1: anchor (0 Wh)
    s1 = meter.record([_tel("spark", 100.0), _tel("rtx5090", 200.0)], run_name="r1a", now_ts=t0)
    assert all(x.energy_wh == 0.0 for x in s1)

    # Sample 2: +36s (0.01h) -> spark avg 150W * 0.01h = 1.5 Wh; rtx5090 avg 300W * 0.01h = 3.0 Wh
    s2 = meter.record([_tel("spark", 200.0), _tel("rtx5090", 400.0)], run_name="r1a", now_ts=t0 + 36.0)
    by_id = {x.node_id: x.energy_wh for x in s2}
    assert by_id["spark"] == pytest.approx(1.5, abs=1e-4)
    assert by_id["rtx5090"] == pytest.approx(3.0, abs=1e-4)

    # Sample 3: after 500s gap (> max_gap_s=60s) -> anchor only (0 Wh, never fakes unmeasured hours)
    s3 = meter.record([_tel("spark", 150.0)], run_name="r1a", now_ts=t0 + 536.0)
    assert s3[0].energy_wh == 0.0

    # Reload a fresh EnergyMeter from disk -> seamlessly preserves cumulative totals & resumes integration
    meter2 = EnergyMeter(log_path=log_p, max_gap_s=60.0)
    meter2.record([_tel("spark", 150.0)], run_name="r1a", now_ts=t0 + 572.0)  # +36s at 150W -> +1.5 Wh
    summary = meter2.summarize([_tel("spark", 150.0)], kwh_rate=160.0, currency="KRW")
    assert summary.by_node_wh["spark"] == pytest.approx(3.0, abs=1e-3)
    assert summary.by_node_wh["rtx5090"] == pytest.approx(3.0, abs=1e-3)
    assert summary.total_wh == pytest.approx(6.0, abs=1e-3)
    assert summary.total_kwh == pytest.approx(0.006, abs=1e-4)
    assert summary.by_run_wh["r1a"] == pytest.approx(6.0, abs=1e-3)
    # Duplicate samples inside the same 5s bucket must never double-count peak cluster watts
    meter2.record([_tel("spark", 150.0)], run_name="r1a", now_ts=t0 + 572.5)
    summary_dup = meter2.summarize([_tel("spark", 150.0)])
    assert summary_dup.peak_power_w == pytest.approx(600.0, abs=1e-2)


def test_parse_train_log_line_and_render_all_tui_views() -> None:
    parsed = parse_train_log_line(
        "r1a",
        '{"step": 100, "of": 627, "loss": 0.421, "kl": 0.018, "tok_per_s": 135, "min": 60.0}',
    )
    assert parsed["active_train_run"] == "r1a"
    assert parsed["active_train_step"] == 100
    assert parsed["active_train_total"] == 627
    assert parsed["active_train_eta_min"] == pytest.approx(316.2, abs=0.2)

    cfg = load_multi_topology(TOPO_DUAL)
    slots, ms = compute_schedule(cfg, optimize=True)
    snap = {
        "at_utc": "2026-12-14T00:00:00Z",
        "local_time": "2026-12-14 09:00:00",
        "topology": cfg.topology.model_dump(),
        "nodes_cfg": [cfg.nodes[0].model_dump()],  # simulate egpu-5090 detached while historical slot remains
        "telemetries": [
            NodeTelemetry(
                at_utc="2026-12-14T00:00:00Z",
                node_id="spark",
                label="DGX Spark GB10",
                online=True,
                gpu_name="NVIDIA GB10",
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
            "by_node_wh": {"spark": 420.5},
            "by_node_live_w": {"spark": 145.0},
            "by_run_wh": {"r1a": 420.5},
            "inferred_active_wh": 0.0,
            "kwh_rate": 160.0,
            "currency": "KRW",
            "meter_pid": 12345,
            "meter_active": True,
        },
        "power_series": [{"at_utc": "2026-12-14T00:00:00Z", "total_w": 145.0, "nodes": {"spark": 145.0}}],
        "schedule": {
            "saved": True,
            "run_name": "r1a",
            "status": "running",
            "makespan_min": ms,
            "node_speed_scale": {"spark": 1.0},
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
            assert "rtx5090*" in txt  # detached node rendered safely without crashing
            assert "100/627" in txt
    # Verify responsive width scaling on terminal resize (wide 130 cols vs narrow 80 cols)
    narrow = render_tui_snapshot(snap, view="overview", term_cols=80)
    wide = render_tui_snapshot(snap, view="overview", term_cols=130)
    assert len(wide.splitlines()[0]) > len(narrow.splitlines()[0])


def test_plan_vs_live_progress_overlap_overrun_and_early() -> None:
    cfg = load_multi_topology(TOPO_DUAL)
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    plan_train = next(s for s in base_slots if s.task_id == "train-s1")
    plan_dur = plan_train.est_min

    # Case 1: Live training running SLOWER than plan (+90m overrun!)
    tel_over = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="spark",
            label="DGX Spark GB10",
            online=True,
            active_train_run="r1a",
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

    # Case 2: Live training running FASTER than plan (-80m saved!)
    tel_fast = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="spark",
            label="DGX Spark GB10",
            online=True,
            active_train_run="r1a",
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

    # Case 3: Paused/stopped training run (no active PID) clearly transitions schedule & slot to `paused`
    tel_paused = [
        NodeTelemetry(
            at_utc="2026-12-14T00:00:00Z",
            node_id="spark",
            label="DGX Spark GB10",
            online=True,
            active_train_run="r1a",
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


def test_cli_plan_audit_rebalance_smoke() -> None:
    runner = CliRunner()
    res_plan = runner.invoke(app, ["plan", "--topology", str(TOPO_DUAL), "--no-history"])
    assert res_plan.exit_code == 0, res_plan.output
    assert "Progress Overlap Gantt" in res_plan.output

    res_audit = runner.invoke(app, ["audit", "--topology", str(TOPO_DUAL), "--no-history"])
    assert res_audit.exit_code == 0, res_audit.output
    assert "Placement Optimization Audit" in res_audit.output

    res_drop = runner.invoke(
        app, ["rebalance", "--topology", str(TOPO_DUAL), "--run-name", "cli-test-drop", "--drop-node", "rtx5090"]
    )
    assert res_drop.exit_code == 0, res_drop.output
    assert "MOVED:" in res_drop.output

    res_nodes = runner.invoke(app, ["nodes", "--topology", str(TOPO_DUAL), "--no-probe"])
    assert res_nodes.exit_code == 0, res_nodes.output
    assert "spark" in res_nodes.output and "rtx5090" in res_nodes.output


def test_viewport_frame_prevents_scroll_overflow_and_wraps() -> None:
    tall_frame = "\n".join(f"line-{i:02d} " + ("x" * 120) for i in range(40))
    rendered, sc = _format_viewport_frame(tall_frame, cols=80, rows=20, scroll=4)
    assert rendered.startswith("\x1b[H")
    assert rendered.endswith("\x1b[K\x1b[J")
    # Strip ANSI sequences and verify exact line count <= rows and line length <= cols - 1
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
    ev_real = _parse_eval_diag_text(
        "\n".join(
            [
                "=== val val.jsonl ===",
                "val loss 0.5855 on 48",
                "  answer    other n   4643 in  16 lines | slips a line 0.3653 (at 0.7: 0.1317) | CE 0.8716 H 0.560",
                "  answer    other   English words: a line 0.4716 (at 0.7: 0.1293), mean 1.6e-03",
            ]
        )
    )
    assert ev_real["vals"] == {"val": 0.5855}
    assert ev_real["diag"] == {"own_oth": 0.1317, "own_en": 0.1293, "ce": 0.8716, "h": 0.56}

    cfg = load_multi_topology(TOPO_DUAL)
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
            "by_node_wh": {"spark": 200.0},
            "by_node_live_w": {"spark": 46.0},
            "by_run_wh": {"r1a": 200.0},
            "inferred_active_wh": 0.0,
            "kwh_rate": 160.0,
            "currency": "KRW",
            "meter_pid": 123,
            "meter_active": True,
        },
        "power_series": [],
        "train_metrics": {"run_name": "r1a", "node_id": "spark", "state": "running", "points": pts, "eval": ev},
        "schedule": {
            "saved": False,
            "run_name": "r1a",
            "status": "running",
            "makespan_min": ms,
            "node_speed_scale": {"spark": 1.0},
            "slots": [s.model_dump() for s in slots],
            "rebalance_events": [],
        },
        "audit": {"saved_min": 0.0, "findings": []},
        "history": [],
    }
    txt_sft = render_tui_snapshot(base_snap, view="train", term_cols=110)
    assert "TRAINING METRICS TREND: r1a" in txt_sft
    assert "SFT loss" in txt_sft and "Scr ban" in txt_sft and "Fwd KL" in txt_sft
    assert "val" in txt_sft.lower() and "ko_val=0.3412" in txt_sft
    assert "own_oth=0.0124" in txt_sft

    # Verify DPO metrics rendering as well
    dpo_pts = parse_train_series_lines(
        [
            '{"step": 1, "of": 25, "loss": 0.72, "dpo": 0.65, "nll": 0.45, "margin": 0.12, "acc": 0.625, "lr": 5e-6, "peak_gib": 66.0, "min": 1.0}',
            '{"step": 2, "of": 25, "loss": 0.54, "dpo": 0.48, "nll": 0.40, "margin": 0.58, "acc": 0.875, "lr": 4.8e-6, "peak_gib": 66.2, "min": 2.0}',
        ]
    )
    base_snap["train_metrics"] = {
        "run_name": "r1b",
        "node_id": "spark",
        "state": "running",
        "points": dpo_pts,
        "eval": {"vals": {}, "diag": {}},
    }
    txt_dpo = render_tui_snapshot(base_snap, view="train", term_cols=110)
    assert "DPO loss" in txt_dpo and "Margin" in txt_dpo and "Pref acc" in txt_dpo


def test_eval_progress_overlay_advances_slots_and_now() -> None:
    cfg = load_multi_topology(TOPO_DUAL)
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    tel_done = [
        NodeTelemetry(
            at_utc="2026-12-14T02:00:00Z",
            node_id="spark",
            label="DGX Spark",
            online=True,
            active_train_run="r1a",
            active_train_state="completed",
            active_train_step=627,
            active_train_total=627,
            active_train_elapsed_min=235.5,
            active_train_eta_min=0.0,
            active_service="strata (strata-r1a0-q4)",
        )
    ]
    base_by_id = {s.task_id: s for s in base_slots}
    pf_plan = base_by_id["eval-pfgen-b"].est_min
    core_plan = base_by_id["eval-core-s0"].est_min
    ev_prog = {
        "merge-q4": {
            "status": "done",
            "progress_pct": 100.0,
            "done": 1,
            "total": 1,
            "detail": "r1a0 merged",
            "elapsed_min": 1.0,
        },
        "gate-agentic": {
            "status": "done",
            "progress_pct": 100.0,
            "done": 24,
            "total": 24,
            "detail": "24/24",
            "elapsed_min": 1.5,
        },
        "eval-core-s0": {
            "status": "done",
            "progress_pct": 100.0,
            "done": 1106,
            "total": 1106,
            "detail": "1106/1106",
            "elapsed_min": round(core_plan * 0.5, 1),
        },
        "eval-pfgen-b": {
            "status": "running",
            "progress_pct": 40.0,
            "done": 6,
            "total": 15,
            "detail": "pfgen 16..30:6/15",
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
    # Even though upstream train-s1 finished early, slow eval-pfgen-b (+75m over plan) MUST report positive overrun!
    assert by_id["eval-pfgen-b"]["status"] == "running"
    assert by_id["eval-pfgen-b"]["live_delta_min"] == pytest.approx(75.0, abs=0.5)
    # Pending downstream task has not run yet -> own step pace delta is 0.0 (not falsely negative!)
    assert by_id["score-summary"]["live_delta_min"] == pytest.approx(0.0, abs=0.2)
    # Critical path must be recomputed cleanly: slow rtx5090 branch (`eval-pfgen-b`) is critical,
    # while the shorter spark branch (`eval-extra-stress`) is NOT critical!
    assert by_id["eval-pfgen-b"]["on_critical_path"] is True
    assert by_id["eval-extra-stress"]["on_critical_path"] is False
    assert now_min is not None and now_min > by_id["eval-core-s0"]["start_min"]


def test_mid_task_node_migration_splits_timeline_segments() -> None:
    """Mid-step migration (spark -> rtx5090) preserves historical spark segment + resumed rtx5090 segment."""
    cfg = load_multi_topology(TOPO_DUAL)
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    tel_done = [
        NodeTelemetry(
            at_utc="2026-12-14T03:30:00Z",
            node_id="spark",
            label="DGX Spark",
            online=True,
            active_train_run="r1a",
            active_train_state="completed",
            active_train_step=627,
            active_train_total=627,
            active_train_elapsed_min=235.5,
            active_train_eta_min=0.0,
        )
    ]
    t0 = 1_700_000_000.0
    ev_prog = {
        "merge-q4": {"status": "done", "progress_pct": 100.0, "elapsed_min": 1.0},
        "gate-agentic": {"status": "done", "progress_pct": 100.0, "elapsed_min": 1.2},
        "eval-core-s0": {"status": "done", "progress_pct": 100.0, "elapsed_min": 21.0},
        "eval-extra-stress": {"status": "done", "progress_pct": 100.0, "elapsed_min": 12.0},
        "eval-code-mmlu": {"status": "done", "progress_pct": 100.0, "elapsed_min": 6.0},
        "eval-jaclean-pp15": {"status": "done", "progress_pct": 100.0, "elapsed_min": 5.0},
        "eval-jaclean-pp0": {"status": "done", "progress_pct": 100.0, "elapsed_min": 5.0},
        "teacher-judge-eye": {"status": "done", "progress_pct": 100.0, "elapsed_min": 7.3},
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
        live_eval_nodes={"eval-pfgen-b": ("rtx5090", t0 + 1850.0)},
    )
    assert status == "running"
    by_id = {s["task_id"]: s for s in slots}
    migrated = by_id["eval-pfgen-b"]
    assert migrated["planned_node_id"] == "spark"
    assert migrated["node_id"] == "rtx5090"
    assert len(migrated["segments"]) == 2
    s1, s2 = migrated["segments"]
    assert s1["node_id"] == "spark" and s1["status"] == "done"
    assert s1["end_min"] - s1["start_min"] == pytest.approx(30.0, abs=0.2)
    assert s2["node_id"] == "rtx5090" and s2["status"] == "running"
    assert s2["start_min"] >= s1["end_min"]
    # Segment 2 must NOT overlap earlier completed rtx5090 tasks!
    assert s2["start_min"] >= by_id["teacher-judge-eye"]["end_min"]
    # Segment 1 on spark must start after its upstream gate-agentic finishes!
    assert s1["start_min"] >= by_id["gate-agentic"]["end_min"]


def test_skip_tasks_marks_slots_skipped_and_rejects_unknown() -> None:
    cfg = load_multi_topology(TOPO_DUAL)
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
    assert makespan2 < makespan * 0.5
    assert next(s for s in slots2 if s.task_id == "gate-agentic").start_min <= 2.0
    assert apply_skip_tasks(state, ["train-s1"]) == set()
    with pytest.raises(ValueError, match="unknown task id"):
        apply_skip_tasks(state, ["no-such-task"])


def test_critical_path_trace_ends_with_several_skipped_tasks_per_node() -> None:
    # The r2a0 resume of 2026-12-15 09:30: twelve skipped tasks, six of them pinned at 0.0->0.0 on each node.
    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r2-basalt.toml")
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
            "ensure-r2-shard",
            "data-verify",
            "train-s1",
            "diag-loop-64k",
            "gate-agentic",
            "eval-core-s0",
            "eval-meme",
            "eval-sandglass",
            "eval-extra-stress",
            "eval-code-mmlu",
            "eval-pfgen-a",
            "eval-pfgen-b",
        ],
    )
    fixed = {s.task_id: s for s in state.slots if s.status == "skipped"}
    counts = {n: sum(1 for s in fixed.values() if s.node_id == n) for n in ("spark", "rtx5090")}
    assert sum(counts.values()) == 12
    assert all(v >= 2 for v in counts.values()), counts

    planned: dict[str, object] = {}

    def _plan() -> None:
        planned["slots"], planned["makespan"] = compute_schedule(cfg, optimize=True, fixed_slots=fixed)

    worker = threading.Thread(target=_plan, daemon=True)
    worker.start()
    # Without the visited guard the critical-path walk circles between the zero-length slots and never returns.
    worker.join(60.0)
    assert not worker.is_alive(), "critical-path trace did not terminate"
    resumed = planned["slots"]
    assert all(next(s for s in resumed if s.task_id == tid).start_min == 0.0 for tid in fixed)
    assert planned["makespan"] < makespan


def test_eval_pack_topology_and_var_overrides(tmp_path: Path) -> None:
    topo = REPO / "configs" / "topology-spark-5090-eval-pack-basalt.toml"
    cfg = load_multi_topology(topo)
    assert cfg.topology.name == "eval-pack-basalt"
    assert cfg.vars["eval_pack"] == "models/Muse-Glimmer-1.5-30B-NVFP4.basalt"
    assert cfg.vars["student_model"] == "muse-glimmer-1.5"

    updated, notes = apply_topology_overrides(
        cfg,
        topo_vars=["eval_pack=models/Alt.basalt", "student_model=alt-model"],
    )
    assert updated.vars["eval_pack"] == "models/Alt.basalt"
    assert updated.vars["student_model"] == "alt-model"
    assert any("eval_pack=models/Alt.basalt" in n for n in notes)

    slots, ms = compute_schedule(updated, optimize=True)
    assert len(slots) == len(updated.tasks)
    assert ms > 0
    by_id = {s.task_id: s for s in slots}
    assert by_id["gate-agentic-70k"].node_id == "spark"
    assert by_id["score-summary"].node_id == "rtx5090"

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
    import json

    written = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert written["engine"]["ram-reserve-mib"] == 16384
    assert written["engine"]["fit-max-tokens"] is True
    m0 = written["models"][0]
    assert "ple-io" not in m0
    assert "drafter" not in m0
    assert m0["spec"] == 16 and m0["kv"] == "nvfp4"


def test_rolling_pending_plan_locks_started_tasks_and_clamps_outliers() -> None:
    """Pending tasks continuously roll planned_* forward from live speeds; started/done tasks stay locked."""
    topo = REPO / "configs" / "topology-spark-5090-eval-pack-basalt.toml"
    cfg = load_multi_topology(topo)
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
    # Simulate a huge 4x outlier on eval-sandglass (like 32m vs 6.3m)
    st1, _ev1 = rebalance_schedule(
        cfg,
        state,
        trigger_task="eval-sandglass",
        actual_min=round(sand_orig.est_min * 4.0, 1),
        auto_advance_past=False,
    )
    assert st1.initial_makespan_min == pytest.approx(init_ms, abs=0.05)
    # Outlier clamp keeps node_workload_scale bounded (4.0x raw clamped to 2.25x -> 0.5 + 0.5*2.25 = 1.625, not 2.5!)
    assert st1.node_workload_scale[f"{sand_orig.node_id}:{sand_orig.workload}"] <= 1.70
    by_id = {s.task_id: s for s in st1.slots}
    # Completed task keeps its locked launch planned_* baseline
    done_sand = by_id["eval-sandglass"]
    assert done_sand.status == "done"
    assert done_sand.planned_start_min == pytest.approx(sand_orig.planned_start_min, abs=0.05)
    assert done_sand.planned_end_min == pytest.approx(sand_orig.planned_end_min, abs=0.05)
    assert done_sand.live_delta_min is not None and done_sand.live_delta_min > sand_orig.est_min * 2.5
    # Pending tasks roll their planned window, duration, and node forward to match their live calibrated forecast!
    pending_slots = [s for s in st1.slots if s.status == "pending"]
    assert pending_slots
    for ps in pending_slots:
        assert ps.planned_start_min == pytest.approx(ps.start_min, abs=0.01)
        assert ps.planned_end_min == pytest.approx(ps.end_min, abs=0.01)
        assert ps.planned_node_id == ps.node_id
        assert ps.live_delta_min == pytest.approx(0.0, abs=0.01)
    # Dashboard overlay preserves initial_makespan_min for run-level drift while keeping pending tasks calibrated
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

    # Early-finish calibration invariant: if a running task projects finishing much earlier than its locked plan,
    # it keeps its locked baseline (for step-pace delta), while downstream pending tasks pull their calibrated PLAN
    # windows directly forward to match LIVE (`planned_start_min == start_min`) without overlapping each other!
    pf_b = next(s for s in st1.slots if s.task_id == "eval-pfgen-b").model_copy(deep=True)
    pf_b.status = "running"
    pf_b.start_min = 100.0
    pf_b.end_min = 106.0  # running 14m faster than locked plan!
    pf_b.est_min = 6.0
    pf_b.planned_start_min = 100.0
    pf_b.planned_end_min = 120.0
    pf_b.planned_node_id = pf_b.node_id
    early_slots, _ = compute_schedule(cfg, optimize=True, fixed_slots={pf_b.task_id: pf_b}, now_min=102.0)
    early_by_id = {s.task_id: s for s in early_slots}
    assert early_by_id[pf_b.task_id].planned_end_min == pytest.approx(120.0, abs=0.05)
    assert early_by_id[pf_b.task_id].live_delta_min == pytest.approx(-14.0, abs=0.1)
    pending_early = [s for s in early_slots if s.status == "pending"]
    assert pending_early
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
    """Resumed unsharded pred.<nd>.jsonl files with duplicate keys must be deduplicated cleanly."""
    import importlib.util
    import json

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
    by_sid = {r["sentence_id"]: r["prediction"] for r in deduped}
    assert by_sid == {"s1": "new-1", "s2": "v2"}


def test_dashboard_overlay_handles_legacy_or_cross_topology_task_ids() -> None:
    """Viewing a saved run containing task IDs absent from the active topology must never raise KeyError."""
    from refinedml.models.scheduler import ScheduledSlot
    from refinedml.scheduler import _ancestor_ids

    cfg = load_multi_topology(TOPO_DUAL)
    assert _ancestor_ids(cfg, "nonexistent-legacy-task") == set()

    legacy_slots = [
        ScheduledSlot(
            task_id="teacher-judge-eye",
            name="Legacy Combined Teacher Judge",
            role="eval",
            node_id="rtx5090",
            planned_node_id="rtx5090",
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
    """When token-weighted ETA differs from step fraction, train Gantt fill must match NOW on the time axis."""
    cfg = load_multi_topology(TOPO_DUAL)
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    # 50/572 steps = 8.7%, but token-weighted elapsed=10.1m, eta=156.4m -> time progress = 10.1/166.5 = 6.1%!
    tel = [
        NodeTelemetry(
            at_utc="2026-12-21T02:25:00Z",
            node_id="spark",
            label="DGX Spark GB10",
            online=True,
            active_train_run="r3a",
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
    """Fast `io_cpu` verification or cached `data` `--ensure` checks must never shrink train or GPU eval estimates."""
    from refinedml.models.scheduler import HistoryRecord
    from refinedml.scheduler import _update_ewma_speed_scales, estimate_duration_min, load_empirical_speed_scales

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r3-basalt.toml")
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}

    # 1) History pollution check: cached ensure-r3-shard (0.05m & 0.46m vs 1.9m) + data-verify (0.06m vs 1.0m)
    hist = tmp_path / "history.jsonl"
    recs = [
        HistoryRecord(
            at_utc="2026-12-21T02:07:38Z", run_name="r3a", topology=cfg.topology.name,
            task_id="ensure-r3-shard", node_id="rtx5090", role="data", workload="compute_heavy",
            est_min=1.9, actual_min=0.46, drift_pct=-75.8, exit_code=0, work_units=8.0,
        ),
        HistoryRecord(
            at_utc="2026-12-21T02:13:41Z", run_name="r3a", topology=cfg.topology.name,
            task_id="data-verify", node_id="spark", role="data", workload="io_cpu",
            est_min=1.0, actual_min=0.06, drift_pct=-94.0, exit_code=0, work_units=1.0,
        ),
    ]
    hist.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")
    emp = load_empirical_speed_scales(cfg, path=hist)
    assert "rtx5090" not in emp
    assert "rtx5090:compute_heavy" not in emp
    assert "spark" not in emp
    assert "spark:train" not in emp

    # 2) Live EWMA update check: io_cpu and cached data fast-pass must leave node_speed_scale untouched
    scales = {"spark": 1.0, "rtx5090": 1.0}
    wl_scales: dict[str, float] = {}
    _update_ewma_speed_scales(scales, wl_scales, "spark", "io_cpu", 1.0, 0.06, role="data")
    _update_ewma_speed_scales(scales, wl_scales, "rtx5090", "compute_heavy", 1.9, 0.05, role="data")
    assert scales["spark"] == 1.0
    assert scales["rtx5090"] == 1.0
    assert "rtx5090:compute_heavy" not in wl_scales

    # 3) Even if generic node_speed_scale drifts (e.g. fast inference), `train-s1` stays isolated unless `spark:train` is set
    train_est_clean = estimate_duration_min(tasks["train-s1"], nodes["spark"], nodes, speed_scale={"spark": 0.5})
    train_est_base = estimate_duration_min(tasks["train-s1"], nodes["spark"], nodes, speed_scale={})
    assert train_est_clean == pytest.approx(train_est_base, abs=0.01)


def test_running_task_without_eval_progress_reports_nonzero_wall_progress() -> None:
    """Running tasks with no JSONL row counter (e.g. diag-loop-64k) must not stay stuck at 0% in the table."""
    from datetime import datetime, timedelta

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r3-basalt.toml")
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.utcnow()
    run_start = (now - timedelta(minutes=200)).strftime("%Y-%m-%dT%H:%M:%SZ")
    diag_start = (now - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for s in base_slots:
        if s.task_id in ("ensure-r2-shard", "ensure-r3-shard", "data-verify", "train-s1"):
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


def test_fetch_train_metrics_series_run_override_falls_back_to_remote_ssh(monkeypatch) -> None:
    """When train-s1 just finished on an SSH peer (e.g. Spark) and log.jsonl isn't synced locally yet,
    fetch_train_metrics_series(run_override=...) must fetch the step history from the remote peer."""
    import refinedml.dashboard as dash

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    monkeypatch.setattr(dash, "_read_local_train_run", lambda _run, _lim: ([], ""))
    sample_lines = [
        '{"step": 5, "of": 292, "loss": 1.12, "lr": 2.5e-5, "tok_per_s": 465, "kl": 0.14}',
        '{"step": 290, "of": 292, "loss": 0.49, "lr": 2.5e-6, "tok_per_s": 471, "kl": 0.15}',
    ]
    monkeypatch.setattr(
        dash,
        "_fetch_remote_train_run",
        lambda _cfg, run_name, _lim, _to: ("spark", "completed", sample_lines, "val loss 0.4675 on 64\n"),
    )
    res = dash.fetch_train_metrics_series(cfg, [], limit=160, run_override="r4a2")
    assert res["run_name"] == "r4a2"
    assert res["node_id"] == "spark"
    assert res["state"] == "completed"
    assert len(res["points"]) == 2
    assert res["points"][-1]["step"] == 290
    assert res["points"][-1]["loss"] == pytest.approx(0.49)


def test_work_conserving_backfills_ready_tasks_without_phantom_idle_gap() -> None:
    """When a high-rank task is blocked on a cross-node dependency (`eval-meme`), a node with already-ready
    tasks must immediately backfill them instead of leaving a phantom idle gap in PLAN/LIVE."""
    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    base_slots, _ = compute_schedule(cfg, optimize=True)
    by_id = {s.task_id: s.model_copy(deep=True) for s in base_slots}

    # Simulate exact live r4a2 mid-run snapshot: eval-pfgen-b finishes at 107.30 on rtx5090 while eval-meme
    # finishes at 112.74 on spark, blocking teacher-meme-a until 112.74 even though 8+ evals are ready since 77.68.
    done_windows = {
        "data-verify": ("spark", 0.0, 0.13),
        "train-s1": ("spark", 0.13, 73.16),
        "diag-loop-64k": ("spark", 73.17, 102.85),
        "gate-agentic": ("rtx5090", 73.17, 77.68),
        "eval-core-s0": ("rtx5090", 77.67, 99.69),
        "eval-pfgen-a": ("rtx5090", 99.69, 103.32),
    }
    fixed: dict[str, object] = {}
    for tid, (nid, st, en) in done_windows.items():
        sl = by_id[tid]
        sl.node_id = sl.planned_node_id = nid
        sl.status = "done"
        sl.start_min = sl.planned_start_min = st
        sl.end_min = sl.planned_end_min = en
        sl.actual_min = round(en - st, 2)
        sl.progress_pct = 100.0
        fixed[tid] = sl

    for tid, nid, st, en in (("eval-pfgen-b", "rtx5090", 103.32, 107.30), ("eval-meme", "spark", 102.95, 112.74)):
        sl = by_id[tid]
        sl.node_id = sl.planned_node_id = nid
        sl.status = "running"
        sl.start_min = sl.planned_start_min = st
        sl.end_min = en
        sl.planned_end_min = round(st + 8.5, 2)
        sl.est_min = round(en - st, 2)
        fixed[tid] = sl

    # Include pending slots with pinned nodes to verify preserve_pending_nodes=True as well.
    full_fixed = dict(by_id)
    full_fixed.update(fixed)  # type: ignore[arg-type]

    for preserve in (False, True):
        slots, _ = compute_schedule(
            cfg,
            optimize=not preserve,
            fixed_slots=full_fixed,  # type: ignore[arg-type]
            now_min=104.8,
            preserve_pending_nodes=preserve,
        )
        rtx_pending = sorted(
            (s for s in slots if s.node_id == "rtx5090" and s.status == "pending"),
            key=lambda x: (x.start_min, x.task_id),
        )
        assert rtx_pending, f"expected pending tasks on rtx5090 (preserve={preserve})"
        # First pending task on rtx5090 MUST start immediately at 107.30 (zero 5.4m phantom hole before 112.74!)
        assert rtx_pending[0].start_min == pytest.approx(107.30, abs=0.05)
        assert rtx_pending[0].planned_start_min == pytest.approx(107.30, abs=0.05)
        # All non-barrier eval/teacher tasks on rtx5090 must pack contiguously with zero phantom gaps!
        non_final = [s for s in rtx_pending if s.task_id != "score-summary"]
        for prev_s, next_s in itertools.pairwise(non_final):
            assert next_s.start_min - prev_s.end_min <= 0.05, (
                f"phantom gap between {prev_s.task_id} ({prev_s.end_min}) and {next_s.task_id} ({next_s.start_min})"
            )


def test_overlay_running_task_preserves_one_time_startup_overhead() -> None:
    """When a running eval has pre-row startup overhead (`el > ev_el`), its ETA must add remaining row time
    once (`el + (ev_proj - ev_el)`) instead of multiplying startup overhead by `100 / progress_pct`."""
    from datetime import datetime, timedelta

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.utcnow()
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
        elif s.task_id == "eval-extra-stress":
            s.node_id = s.planned_node_id = "rtx5090"
            s.status = "running"
            s.start_min = s.planned_start_min = 107.12
            s.planned_end_min = 111.25
            s.est_min = 4.13
            s.end_min = 111.25
            s.started_at = task_start

    ev_prog = {
        "eval-extra-stress": {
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
    es = next(s for s in over_slots if s["task_id"] == "eval-extra-stress")
    assert now_min is not None
    # True ETA is ~8-10m (2.73m elapsed + ~5.3..6.9m remaining), NEVER 25.75m (2.73 / 0.106)!
    assert 5.0 <= es["est_min"] <= 11.5, f"startup overhead got amplified: est_min={es['est_min']}"
    assert es["live_delta_min"] < 8.0


def test_rebalance_schedule_never_spins_with_skipped_zero_and_overrun_tasks() -> None:
    """`rebalance_schedule` must terminate quickly without spinning even with multiple skipped/0m/overrunning slots."""
    import time

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4-basalt.toml")
    slots, ms = compute_schedule(cfg, optimize=True)
    state = ScheduleRunState(
        run_name="r4-nospin",
        topology_name=cfg.topology.name,
        tag="r4nospin",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T09:00:00Z",
        node_speed_scale={"spark": 1.0, "rtx5090": 1.0},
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
            s.node_id = "rtx5090"
            s.start_min = 4.0
            s.end_min = 20.0
        elif s.task_id == "eval-meme":
            s.status = "running"
            s.node_id = "spark"
            s.start_min = 4.0
            s.end_min = 14.0
    t0 = time.monotonic()
    updated, ev = rebalance_schedule(
        cfg, state, trigger_task="eval-core-s0", actual_min=35.0, now_min=39.0
    )
    elapsed_s = time.monotonic() - t0
    assert elapsed_s < 2.0, f"rebalance_schedule took too long: {elapsed_s:.2f}s"
    assert updated.makespan_min > 0.0
    assert ev.trigger_task == "eval-core-s0"


def test_node_exclusive_task_dispatched_before_movable_leaf_on_same_node() -> None:
    """Once fan-out parents (`eval-meme`, `diag-loop-64k`) finish on Spark, Spark-exclusive `gate-agentic-70k`
    must schedule ahead of movable leaf evals on Spark so fast peers can steal movable leaf evals."""
    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4-basalt.toml")
    slots, _ = compute_schedule(cfg, optimize=True)
    spark_slots = sorted((s for s in slots if s.node_id == "spark"), key=lambda x: x.start_min)
    g70 = next(s for s in spark_slots if s.task_id == "gate-agentic-70k")
    diag = next(s for s in spark_slots if s.task_id == "diag-loop-64k")
    # Pin a movable leaf (`eval-insttrans-b`) alongside `gate-agentic-70k` on Spark after `diag-loop-64k` finishes.
    fixed = {
        s.task_id: s.model_copy(
            update={"status": "done", "start_min": 0.0, "end_min": min(s.end_min, 100.0)}
        )
        for s in slots
        if s.task_id in ("data-verify", "train-s1", "gate-agentic", "diag-loop-64k", "eval-core-s0", "eval-meme")
    }
    forced_slots, _ = compute_schedule(cfg, optimize=False, fixed_slots=fixed, now_min=100.0)
    # Also verify in the real HEFT schedule that `gate-agentic-70k` runs ahead of any movable leaf eval
    # dispatched on Spark after `diag-loop-64k` completes.
    tasks_by_id = {t.id: t for t in cfg.tasks}
    spark_leaves_after_diag = [
        s
        for s in spark_slots
        if s.task_id not in ("gate-agentic-70k", "stop-spark-basalt", "eval-meme", "eval-core-s0", "gate-agentic")
        and tasks_by_id[s.task_id].movable
        and s.start_min >= diag.end_min - 0.05
    ]
    for ml in spark_leaves_after_diag:
        assert ml.start_min >= g70.end_min - 0.05, (
            f"movable leaf `{ml.task_id}` ({ml.start_min}) ran ahead of Spark-exclusive `gate-agentic-70k` ({g70.start_min}->{g70.end_min})"
        )
    # In `forced_slots` (where Spark receives multiple ready leaf evals at t=100), `gate-agentic-70k` MUST run first on Spark!
    spark_pending = sorted((s for s in forced_slots if s.node_id == "spark" and s.status == "pending"), key=lambda x: x.start_min)
    assert spark_pending and spark_pending[0].task_id == "gate-agentic-70k"


def test_idle_work_steal_moves_task_to_fast_idle_node_and_blocks_bad_slow_steal() -> None:
    """Idle fast node steals movable ready task from busy slow node; idle slow node refuses to sabotage a short fast-node task."""
    from refinedml.scheduler import select_work_steal_candidate

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    slots, ms = compute_schedule(cfg, optimize=True)
    done_ids = {
        "data-verify", "train-s1", "gate-agentic", "diag-loop-64k", "eval-core-s0",
        "eval-pfgen-a", "eval-pfgen-b", "eval-meme", "eval-extra-stress", "teacher-meme-a",
        "eval-sandglass", "eval-code-mmlu", "eval-insttrans-a", "eval-jaclean-pp15",
        "teacher-eye", "eval-jaclean-pp0", "teacher-judge", "eval-qe",
    }
    for s in slots:
        if s.task_id in done_ids:
            s.status = "done"
        elif s.task_id == "teacher-meme-b":
            s.status = "running"
            s.node_id = "spark"
            s.start_min = 112.9
            s.end_min = 161.1
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "spark"
            s.start_min = 161.1
            s.end_min = 179.9
        elif s.task_id == "gate-agentic-70k":
            s.status = "pending"
            s.node_id = "spark"
            s.start_min = 179.9
            s.end_min = 185.0
    state = ScheduleRunState(
        run_name="r4a2-steal",
        topology_name=cfg.topology.name,
        tag="r4a20",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T10:35:00Z",
        node_speed_scale={"spark": 1.0, "rtx5090": 1.0},
        slots=slots,
        makespan_min=ms,
        status="running",
    )

    # Case A: Fast rtx5090 is idle while spark is busy -> MUST steal eval-insttrans-b (5m vs 19m+)!
    cand = select_work_steal_candidate(
        cfg, state, idle_node_id="rtx5090", done_ids=done_ids, active_by_node={"spark": 1, "rtx5090": 0}, now_min=158.0
    )
    assert cand is not None
    steal_sl, _est_idle, eft_idle, eft_other = cand
    assert steal_sl.task_id == "eval-insttrans-b"
    assert eft_idle < eft_other - 10.0

    # Case B: Once eval-insttrans-b is done, Spark-only gate-agentic-70k MUST NEVER be stolen by rtx5090!
    steal_sl.status = "done"
    done_ids_b = done_ids | {"eval-insttrans-b"}
    cand_b = select_work_steal_candidate(
        cfg, state, idle_node_id="rtx5090", done_ids=done_ids_b, active_by_node={"spark": 1, "rtx5090": 0}, now_min=158.0
    )
    assert cand_b is None

    # Case C: Anti-sabotage — slow spark is idle while rtx5090 has only 2m left before running eval-insttrans-b (5m):
    # spark (18.8m) MUST NOT steal a task that rtx5090 finishes in 2m + 5m = 7m!
    for s in state.slots:
        if s.task_id == "teacher-meme-b":
            s.status = "done"
        elif s.task_id == "teacher-judge":
            s.status = "running"
            s.node_id = "rtx5090"
            s.start_min = 160.0
            s.end_min = 162.0
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "rtx5090"
            s.start_min = 162.0
            s.end_min = 167.0
    done_ids_c = (done_ids - {"teacher-judge"}) | {"teacher-meme-b"}
    cand_c = select_work_steal_candidate(
        cfg, state, idle_node_id="spark", done_ids=done_ids_c, active_by_node={"spark": 0, "rtx5090": 1}, now_min=160.0
    )
    assert cand_c is None


def test_maybe_rebalance_after_completion_triggers_on_peer_overrun_without_local_drift() -> None:
    """Even when the just-finished 5090 task has small drift (<2m), an overrunning peer (`teacher-meme-b` on spark)
    must trigger `peer_overrun` rebalancing to move pending `eval-insttrans-b` from spark to rtx5090."""
    from refinedml.scheduler import maybe_rebalance_after_completion

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    slots, _ms = compute_schedule(cfg, optimize=True)
    done_ids = {
        "data-verify", "train-s1", "gate-agentic", "diag-loop-64k", "eval-core-s0",
        "eval-pfgen-a", "eval-pfgen-b", "eval-meme", "eval-extra-stress", "teacher-meme-a",
        "eval-sandglass", "eval-code-mmlu", "eval-insttrans-a", "eval-jaclean-pp15", "teacher-eye",
    }
    for s in slots:
        if s.task_id in done_ids:
            s.status = "done"
            s.end_min = min(s.end_min, 157.80)
            s.start_min = min(s.start_min, s.end_min)
        elif s.task_id == "teacher-meme-b":
            s.status = "running"
            s.node_id = "spark"
            s.start_min = 112.86
            s.est_min = 38.59
            s.end_min = 151.45  # Actively overrunning by >11 min at now=162.66!
        elif s.task_id == "eval-jaclean-pp0":
            s.status = "done"
            s.node_id = "rtx5090"
            s.start_min = 157.80
            s.est_min = 4.00
            s.actual_min = 4.86  # Delta 0.86m < 2.0m rebalance_min_delta_min!
            s.end_min = 162.66
        elif s.task_id == "eval-insttrans-b":
            s.status = "pending"
            s.node_id = "spark"
            s.start_min = 162.66
            s.end_min = 181.42
        elif s.task_id == "gate-agentic-70k":
            s.status = "pending"
            s.node_id = "spark"
            s.start_min = 181.42
            s.end_min = 186.57
        elif s.task_id == "teacher-judge":
            s.status = "pending"
            s.node_id = "rtx5090"
            s.start_min = 162.66
            s.end_min = 164.86
        elif s.task_id == "eval-qe":
            s.status = "pending"
            s.node_id = "rtx5090"
            s.start_min = 164.86
            s.end_min = 167.86

    state = ScheduleRunState(
        run_name="r4a2-overrun",
        topology_name=cfg.topology.name,
        tag="r4a20",
        created_utc="2026-12-22T08:00:00Z",
        updated_utc="2026-12-22T10:42:00Z",
        node_speed_scale={"spark": 1.0, "rtx5090": 1.0},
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
    assert any("eval-insttrans-b: spark -> rtx5090" in m for m in ev.migrations)
    assert ev.new_makespan_min < ev.old_makespan_min - 8.0
    ib = next(s for s in updated.slots if s.task_id == "eval-insttrans-b")
    assert ib.node_id == "rtx5090"


def test_overlay_never_fakes_pending_score_summary_or_ancestors_done_in_live_scheduler_run() -> None:
    """In a scheduler-managed live run, a stale `scorecard-<tag>.done` artifact must NEVER mark pending
    `score-summary`, `gate-agentic-70k`, or `stop-spark-basalt` as `done`, nor yank NOW into the future."""
    from datetime import datetime, timedelta

    cfg = load_multi_topology(REPO / "configs" / "topology-spark-5090-r4a2-basalt.toml")
    base_slots, base_ms = compute_schedule(cfg, optimize=True)
    now = datetime.utcnow()
    run_start = (now - timedelta(minutes=170.5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ib_start = (now - timedelta(minutes=9.16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    done_ids = {
        "data-verify", "train-s1", "gate-agentic", "diag-loop-64k", "eval-core-s0",
        "eval-pfgen-a", "eval-pfgen-b", "eval-meme", "eval-extra-stress", "teacher-meme-a",
        "teacher-meme-b", "eval-sandglass", "eval-code-mmlu", "eval-insttrans-a",
        "eval-jaclean-pp15", "teacher-eye", "eval-jaclean-pp0", "teacher-judge", "eval-qe",
    }
    for s in base_slots:
        if s.task_id in done_ids:
            s.status = "done"
            s.progress_pct = 100.0
            s.started_at = run_start
            s.end_min = min(s.end_min, 167.46)
        elif s.task_id == "eval-insttrans-b":
            s.status = "running"
            s.node_id = s.planned_node_id = "spark"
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
    assert by_id["stop-spark-basalt"]["status"] == "pending"
    assert by_id["score-summary"]["status"] == "pending"
    # NOW must stay anchored to true wall-clock (~170.5m), NEVER yanked to fake score-summary end (186.8m)!
    assert now_min is not None and 169.0 <= now_min <= 172.0
    # Running eval-insttrans-b (9.16m / 33% ~= 27.8m) must project well past now_min with zero overlap on gate-agentic-70k!
    assert by_id["eval-insttrans-b"]["end_min"] > 184.0
    assert by_id["gate-agentic-70k"]["start_min"] >= by_id["eval-insttrans-b"]["end_min"] - 0.1
    assert by_id["score-summary"]["start_min"] >= by_id["gate-agentic-70k"]["end_min"] - 0.1


def test_detect_eval_progress_reads_insttrans_shards_and_gates_score_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`detect_eval_progress` must track `pred.<tag>-nd.s1of2/s2of2.jsonl` shards and refuse to emit `score-summary`
    as done while `eval-insttrans-b` is still partial even when `scorecard-<tag>.done` exists."""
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









