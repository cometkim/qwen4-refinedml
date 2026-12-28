"""Declarative Pydantic v2 models for multi-node DAG scheduling, placement audit, rebalancing, and timeline history."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from refinedml.models.types import NonEmptyStr, NonNegativeFloat, NonNegativeInt, PositiveFloat

WorkloadProfile = Literal["train", "memory_heavy", "compute_heavy", "io_cpu"]
TaskStatus = Literal["pending", "running", "paused", "done", "failed", "skipped"]


class NodeTypeProfile(BaseModel, extra="forbid"):
    """Reusable hardware-class preset (hardware-agnostic, decoupled from any specific personal machine)."""

    label: str = ""
    mem_gib: PositiveFloat = 32.0
    bw_gbs: PositiveFloat = 900.0
    tdp_w: PositiveFloat = 350.0
    compute_speed: PositiveFloat = 1.0
    memory_path_speed: PositiveFloat = 1.0
    max_concurrent: Annotated[int, Field(ge=1, le=8)] = 1
    capabilities: list[NonEmptyStr] = Field(default_factory=list)
    vars: dict[str, str] = Field(default_factory=dict)


BUILTIN_NODE_TYPES: dict[str, dict[str, Any]] = {
    "uma-128g": {
        "label": "128 GB UMA ARM64 Blackwell",
        "mem_gib": 121.0,
        "bw_gbs": 273.0,
        "tdp_w": 170.0,
        "compute_speed": 1.0,
        "memory_path_speed": 1.0,
        "capabilities": [
            "train", "mopd", "oapl", "rollout", "merge", "eval-short", "eval-medium", "eval-long",
            "agentic", "long-ctx", "basalt-long", "teacher", "metricx", "cpu",
        ],
        "vars": {
            "vram_reserve_mib": "4096",
            "max_running": "12",
            "spec": "8",
            "drafter": "dflash2",
            "student_workers": "12",
            "short_workers": "8",
        },
    },
    "blackwell-32g": {
        "label": "32 GB Discrete Blackwell GPU",
        "mem_gib": 32.0,
        "bw_gbs": 1792.0,
        "tdp_w": 575.0,
        "compute_speed": 4.20,
        "memory_path_speed": 3.80,
        "capabilities": ["rollout", "eval-short", "eval-medium", "eval-long", "agentic", "teacher", "metricx", "merge", "cpu"],
        "vars": {
            "vram_reserve_mib": "512",
            "max_running": "12",
            "spec": "0",
            "drafter": "dflash2",
            "student_workers": "12",
            "short_workers": "6",
        },
    },
    "blackwell-24g": {
        "label": "24 GB Discrete Blackwell GPU (e.g. RTX 5090 Laptop)",
        "mem_gib": 24.0,
        "bw_gbs": 896.0,
        "tdp_w": 175.0,
        "compute_speed": 2.40,
        "memory_path_speed": 1.90,
        "capabilities": ["rollout", "eval-short", "eval-medium", "agentic", "merge", "cpu"],
        "vars": {
            "vram_reserve_mib": "512",
            "max_running": "6",
            "spec": "8",
            "drafter": "dflash2",
            "student_workers": "6",
            "short_workers": "6",
        },
    },
    "blackwell-16g": {
        "label": "16 GB Discrete Blackwell GPU",
        "mem_gib": 16.0,
        "bw_gbs": 448.0,
        "tdp_w": 175.0,
        "compute_speed": 1.60,
        "memory_path_speed": 1.25,
        "capabilities": ["rollout", "eval-short", "eval-medium", "agentic", "merge", "cpu"],
        "vars": {
            "vram_reserve_mib": "512",
            "max_running": "6",
            "spec": "8",
            "drafter": "dflash2",
            "student_workers": "6",
        },
    },
    "blackwell-96g": {
        "label": "96 GB Workstation Blackwell GPU",
        "mem_gib": 96.0,
        "bw_gbs": 1792.0,
        "tdp_w": 600.0,
        "compute_speed": 4.80,
        "memory_path_speed": 4.20,
        "capabilities": [
            "train", "mopd", "oapl", "rollout", "merge", "eval-short", "eval-medium", "eval-long",
            "agentic", "long-ctx", "basalt-long", "teacher", "metricx", "cpu",
        ],
        "vars": {
            "vram_reserve_mib": "1024",
            "max_running": "24",
            "spec": "0",
            "drafter": "dflash2",
            "student_workers": "16",
        },
    },
    "hopper-80g": {
        "label": "80 GB Datacenter GPU (H100/A100)",
        "mem_gib": 80.0,
        "bw_gbs": 3350.0,
        "tdp_w": 700.0,
        "compute_speed": 5.50,
        "memory_path_speed": 5.20,
        "capabilities": [
            "train", "mopd", "oapl", "rollout", "merge", "eval-short", "eval-medium", "eval-long",
            "agentic", "long-ctx", "basalt-long", "teacher", "metricx", "cpu",
        ],
        "vars": {
            "vram_reserve_mib": "1024",
            "max_running": "24",
            "spec": "0",
            "drafter": "dflash2",
            "student_workers": "16",
        },
    },
}


class NodeProfile(BaseModel, extra="forbid"):
    """Logical GPU worker profile (one machine may host 1 or more logical GPU workers)."""

    id: NonEmptyStr
    node_type: str | None = None
    label: NonEmptyStr = "GPU Worker"
    mem_gib: PositiveFloat = 32.0
    bw_gbs: PositiveFloat = 900.0
    tdp_w: PositiveFloat = 300.0
    compute_speed: PositiveFloat = 1.0
    memory_path_speed: PositiveFloat = 1.0
    max_concurrent: Annotated[int, Field(ge=1, le=8)] = 1
    capabilities: list[NonEmptyStr] = Field(default_factory=list)
    transport: Literal["auto", "local", "ssh"] = "auto"
    match_gpu: str = ""
    ssh_host_env: str = ""
    remote_workdir: str = ""
    gpu_index: NonNegativeInt = 0
    gpu_idle_mib: NonNegativeInt = 2000
    enabled: bool = True
    optional: bool = False
    vars: dict[str, str] = Field(default_factory=dict)


class DagTaskConfig(BaseModel, extra="forbid"):
    """One schedulable pipeline stage inside a multi-node DAG topology."""

    id: NonEmptyStr
    name: NonEmptyStr
    role: NonEmptyStr = "step"
    workload: WorkloadProfile = "compute_heavy"
    work_units: NonNegativeFloat | None = None
    est_minutes: NonNegativeFloat = 5.0
    depends_on: list[NonEmptyStr] = Field(default_factory=list)
    requires: list[NonEmptyStr] = Field(default_factory=list)
    preferred_node: str | None = None
    movable: bool = True
    priority: int = 50
    allow_fail: bool = False
    optional: bool = False
    cmd: NonEmptyStr
    cmd_by_node: dict[str, NonEmptyStr] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)


class MultiNodeTopologyMeta(BaseModel, extra="forbid"):
    name: NonEmptyStr
    mode: Literal["multi-node-dag", "sequential"] = "multi-node-dag"
    description: str = ""
    max_hours: PositiveFloat = 24.0
    rebalance_drift_pct: Annotated[float, Field(ge=0.05, le=1.0)] = 0.15
    rebalance_min_delta_min: NonNegativeFloat = 2.0


class MultiNodeTopologyConfig(BaseModel, extra="forbid"):
    topology: MultiNodeTopologyMeta
    vars: dict[str, str] = Field(default_factory=dict)
    node_types: dict[str, NodeTypeProfile] = Field(default_factory=dict)
    nodes: Annotated[list[NodeProfile], Field(min_length=1)]
    tasks: Annotated[list[DagTaskConfig], Field(min_length=1)]

    @model_validator(mode="before")
    @classmethod
    def _expand_node_types(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw_types = {k: dict(v) for k, v in BUILTIN_NODE_TYPES.items()}
        for k, v in (data.get("node_types") or {}).items():
            if isinstance(v, dict):
                base = dict(raw_types.get(k, {}))
                merged_vars = {**(base.get("vars") or {}), **(v.get("vars") or {})}
                base.update(v)
                if merged_vars:
                    base["vars"] = merged_vars
                raw_types[k] = base
        raw_nodes = data.get("nodes") or []
        expanded: list[Any] = []
        for n in raw_nodes:
            if isinstance(n, dict) and n.get("node_type"):
                nt = n["node_type"]
                if nt not in raw_types:
                    raise ValueError(f"Unknown node_type {nt!r} on node {n.get('id')!r}; known: {sorted(raw_types)}")
                preset = dict(raw_types[nt])
                merged_vars = {**(preset.get("vars") or {}), **(n.get("vars") or {})}
                merged = {**preset, **n}
                if merged_vars:
                    merged["vars"] = merged_vars
                expanded.append(merged)
            else:
                expanded.append(n)
        out = dict(data)
        out["nodes"] = expanded
        return out

    @field_validator("nodes")
    @classmethod
    def _unique_nodes(cls, nodes: list[NodeProfile]) -> list[NodeProfile]:
        ids = [n.id for n in nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate node ids in topology config")
        return nodes

    @field_validator("tasks")
    @classmethod
    def _unique_tasks_and_deps(cls, tasks: list[DagTaskConfig]) -> list[DagTaskConfig]:
        ids = [t.id for t in tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate task ids in topology config")
        id_set = set(ids)
        for t in tasks:
            for dep in t.depends_on:
                if dep not in id_set:
                    raise ValueError(f"Task {t.id!r} depends on unknown task {dep!r}")
                if dep == t.id:
                    raise ValueError(f"Task {t.id!r} cannot depend on itself")
        return tasks


class ExecutionSegment(BaseModel, extra="forbid"):
    """One contiguous execution slice of a task on a specific node (supports mid-task migration/resume)."""

    node_id: NonEmptyStr
    start_min: NonNegativeFloat
    end_min: NonNegativeFloat
    status: TaskStatus = "done"
    progress_pct: Annotated[float, Field(ge=0.0, le=100.0)] | None = None
    detail: str = ""


class ScheduledSlot(BaseModel, extra="forbid"):
    """Planned or actual execution window for a single task on an assigned node."""

    task_id: NonEmptyStr
    name: NonEmptyStr
    role: NonEmptyStr
    workload: WorkloadProfile
    node_id: NonEmptyStr
    start_min: NonNegativeFloat
    end_min: NonNegativeFloat
    est_min: NonNegativeFloat
    planned_start_min: NonNegativeFloat | None = None
    planned_end_min: NonNegativeFloat | None = None
    planned_node_id: str | None = None
    progress_pct: Annotated[float, Field(ge=0.0, le=100.0)] | None = None
    live_delta_min: float | None = None
    status: TaskStatus = "pending"
    actual_min: NonNegativeFloat | None = None
    exit_code: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    on_critical_path: bool = False
    segments: list[ExecutionSegment] = Field(default_factory=list)


class PlacementFinding(BaseModel, extra="forbid"):
    """Audit verdict for a single task's node placement."""

    task_id: NonEmptyStr
    current_node: NonEmptyStr
    optimal_node: NonEmptyStr
    current_est_min: NonNegativeFloat
    optimal_est_min: NonNegativeFloat
    verdict: Literal["AUTO", "OPTIMAL", "SUBOPTIMAL", "PINNED"]
    reason: str


class RebalanceEvent(BaseModel, extra="forbid"):
    """Recorded dynamic schedule adjustment when an upstream task finished early/late, work-stealing fired, or topology changed."""

    at_utc: NonEmptyStr
    trigger_task: NonEmptyStr
    reason: Literal["drift", "work_steal", "peer_overrun", "topology_change", "node_offline", "manual"] = "drift"
    est_min: NonNegativeFloat
    actual_min: NonNegativeFloat
    drift_pct: float
    migrations: list[str] = Field(default_factory=list)
    old_makespan_min: NonNegativeFloat
    new_makespan_min: NonNegativeFloat


class ScheduleRunState(BaseModel, extra="forbid"):
    """Persistent state file (`runs/schedule/<run_name>.state.json`) enabling live resume & rebalancing."""

    run_name: NonEmptyStr
    topology_name: NonEmptyStr
    tag: NonEmptyStr
    created_utc: NonEmptyStr
    updated_utc: NonEmptyStr
    node_speed_scale: dict[str, float] = Field(default_factory=dict)
    node_workload_scale: dict[str, float] = Field(default_factory=dict)
    slots: list[ScheduledSlot] = Field(default_factory=list)
    rebalance_events: list[RebalanceEvent] = Field(default_factory=list)
    makespan_min: NonNegativeFloat = 0.0
    initial_makespan_min: NonNegativeFloat | None = None
    status: Literal["planned", "running", "paused", "completed", "failed"] = "planned"


class HistoryRecord(BaseModel, extra="forbid"):
    """One chronological record in `runs/schedule/history.jsonl`."""

    at_utc: NonEmptyStr
    run_name: NonEmptyStr
    topology: NonEmptyStr
    task_id: NonEmptyStr
    node_id: NonEmptyStr
    role: NonEmptyStr
    workload: WorkloadProfile
    est_min: NonNegativeFloat
    actual_min: NonNegativeFloat
    drift_pct: float
    exit_code: int
    work_units: NonNegativeFloat | None = None
    effective_speed: NonNegativeFloat | None = None
    concurrent_peers: NonNegativeInt = 1


class NodeTelemetry(BaseModel, extra="forbid"):
    """Live hardware & active training snapshot for one compute node."""

    at_utc: NonEmptyStr
    node_id: NonEmptyStr
    label: NonEmptyStr
    online: bool = True
    gpu_name: str = ""
    gpu_util_pct: float | None = None
    mem_used_mib: float | None = None
    mem_total_mib: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    temp_c: float | None = None
    active_train_run: str | None = None
    active_train_state: Literal["idle", "running", "paused", "completed"] = "idle"
    active_train_pid: int | None = None
    active_train_age_min: float | None = None
    active_train_step: int | None = None
    active_train_total: int | None = None
    active_train_loss: float | None = None
    active_train_kl: float | None = None
    active_train_tok_s: float | None = None
    active_train_eta_min: float | None = None
    active_train_elapsed_min: float | None = None
    active_service: str | None = None
    error: str = ""


class EnergySample(BaseModel, extra="forbid"):
    """One persistent power & trapezoidal energy sample in `runs/schedule/energy.jsonl`."""

    at_utc: NonEmptyStr
    ts: float
    node_id: NonEmptyStr
    power_w: NonNegativeFloat
    gpu_util_pct: float | None = None
    mem_used_mib: float | None = None
    temp_c: float | None = None
    dt_s: NonNegativeFloat = 0.0
    energy_wh: NonNegativeFloat = 0.0
    source: Literal["nvidia-smi", "inferred"] = "nvidia-smi"
    run_name: str = ""
    task_id: str = ""


class EnergySummary(BaseModel, extra="forbid"):
    """Aggregated cumulative energy statistics across nodes and runs."""

    total_wh: NonNegativeFloat = 0.0
    total_kwh: NonNegativeFloat = 0.0
    today_wh: NonNegativeFloat = 0.0
    session_wh: NonNegativeFloat = 0.0
    live_cluster_w: NonNegativeFloat = 0.0
    avg_power_w: NonNegativeFloat = 0.0
    peak_power_w: NonNegativeFloat = 0.0
    sample_count: NonNegativeInt = 0
    metered_hours: NonNegativeFloat = 0.0
    by_node_wh: dict[str, float] = Field(default_factory=dict)
    by_node_live_w: dict[str, float] = Field(default_factory=dict)
    by_run_wh: dict[str, float] = Field(default_factory=dict)
    inferred_active_wh: NonNegativeFloat = 0.0
    kwh_rate: NonNegativeFloat = 0.0
    currency: str = "KRW"
    meter_pid: int | None = None
    meter_active: bool = False
