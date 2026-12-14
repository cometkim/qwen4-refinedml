"""Placement guards for the r2 DAG topology: a task may only land where its data and engines exist."""

from __future__ import annotations

from refinedml.config import REPO_ROOT
from refinedml.scheduler import eligible_nodes, load_multi_topology

TOPOLOGY = REPO_ROOT / "configs/topology-spark-5090-r2-basalt.toml"


def _tasks() -> dict:
    cfg = load_multi_topology(TOPOLOGY)
    return {"nodes": {n.id: n for n in cfg.nodes}, "tasks": {t.id: t for t in cfg.tasks}}


def test_external_benchmarks_only_land_where_they_are_checked_out() -> None:
    env = _tasks()
    nodes = env["nodes"]
    # `pfgen-bench` and `qwen4-ja-clean` are checked out on the RTX 5090 host only (runs/ext); the training host
    # once failed `eval-pfgen-b` with ModuleNotFoundError because the preset advertised the capability anyway.
    assert "ext-bench" in nodes["rtx5090"].capabilities
    assert "ext-bench" not in nodes["spark"].capabilities
    for tid in ("eval-pfgen-a", "eval-pfgen-b", "eval-jaclean-pp0", "eval-jaclean-pp15"):
        assert [n.id for n in eligible_nodes(env["tasks"][tid], nodes)] == ["rtx5090"], tid


def test_judging_and_metricx_never_land_on_the_training_host() -> None:
    env = _tasks()
    nodes = env["nodes"]
    assert "teacher" not in nodes["spark"].capabilities
    assert "metricx" not in nodes["spark"].capabilities
    assert [n.id for n in eligible_nodes(env["tasks"]["teacher-judge-eye"], nodes)] == ["rtx5090"]
    assert [n.id for n in eligible_nodes(env["tasks"]["eval-qe"], nodes)] == ["rtx5090"]


def test_every_task_still_has_an_eligible_node() -> None:
    env = _tasks()
    for tid, task in env["tasks"].items():
        assert eligible_nodes(task, env["nodes"]), tid
