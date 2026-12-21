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
    # `pfgen-bench` and `qwen4-ja-clean` (`runs/ext`) are checked out on both hosts so HEFT can schedule
    # Japanese evals on Spark while RTX 5090 runs teacher judging (and auto-collect via `sync-results`).
    assert "ext-bench" in nodes["rtx5090"].capabilities
    assert "ext-bench" in nodes["spark"].capabilities
    for tid in ("eval-pfgen-a", "eval-pfgen-b", "eval-jaclean-pp0", "eval-jaclean-pp15"):
        assert sorted(n.id for n in eligible_nodes(env["tasks"][tid], nodes)) == ["rtx5090", "spark"], tid


def test_distributed_teacher_and_metricx_placement() -> None:
    env = _tasks()
    nodes = env["nodes"]
    # Gemma-4 teacher pack is provisioned on both hosts so split judging distributes across Spark & RTX 5090.
    assert "teacher" in nodes["spark"].capabilities
    assert "teacher" in nodes["rtx5090"].capabilities
    for tid in ("teacher-judge", "teacher-eye", "teacher-meme-a", "teacher-meme-b"):
        assert sorted(n.id for n in eligible_nodes(env["tasks"][tid], nodes)) == ["rtx5090", "spark"], tid
    # MetricX-24 QE stays on the controller host only.
    assert "metricx" not in nodes["spark"].capabilities
    assert [n.id for n in eligible_nodes(env["tasks"]["eval-qe"], nodes)] == ["rtx5090"]


def test_every_task_still_has_an_eligible_node() -> None:
    env = _tasks()
    for tid, task in env["tasks"].items():
        assert eligible_nodes(task, env["nodes"]), tid


def test_r3_topology_and_train_recipe_are_valid_and_placed() -> None:
    import tomllib

    from refinedml.models.config import TrainRecipeConfig

    recipe_raw = tomllib.loads((REPO_ROOT / "configs/train-r3a-kl-sft.toml").read_text(encoding="utf-8"))
    recipe = TrainRecipeConfig.model_validate(recipe_raw)
    assert recipe.run.name == "r3a"
    assert recipe.train.lr == 2.5e-5
    assert recipe.train.kl_anchor == 0.10
    assert recipe.train.mask_empty_think is True
    assert recipe.train.static_edit == ""

    cfg = load_multi_topology(REPO_ROOT / "configs/topology-spark-5090-r3-basalt.toml")
    nodes = {n.id: n for n in cfg.nodes}
    tasks = {t.id: t for t in cfg.tasks}
    assert "ensure-r3-shard" in tasks
    assert "ensure-r3-shard" in tasks["data-verify"].depends_on
    for tid, task in tasks.items():
        assert eligible_nodes(task, nodes), tid
    for tid in ("teacher-judge", "teacher-eye", "teacher-meme-a", "teacher-meme-b"):
        assert sorted(n.id for n in eligible_nodes(tasks[tid], nodes)) == ["rtx5090", "spark"], tid
