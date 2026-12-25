"""Generic capability-placement unit tests and dynamic config-schema invariants.

Never hardcodes a concrete machine topology filename, node name, or round-specific hyperparameters.
"""

from __future__ import annotations

import re
import tomllib

from refinedml.config import REPO_ROOT
from refinedml.models.config import TrainRecipeConfig
from refinedml.models.scheduler import DagTaskConfig, MultiNodeTopologyConfig, MultiNodeTopologyMeta, NodeProfile
from refinedml.scheduler import compute_schedule, eligible_nodes, load_multi_topology


def test_capability_matching_and_exclusive_node_filtering() -> None:
    nodes = {
        "worker_a": NodeProfile(
            id="worker_a",
            label="Worker A",
            mem_gib=128.0,
            bw_gbs=250.0,
            capabilities=["train", "eval", "long-ctx"],
        ),
        "worker_b": NodeProfile(
            id="worker_b",
            label="Worker B",
            mem_gib=32.0,
            bw_gbs=1500.0,
            capabilities=["eval", "cpu-qe"],
        ),
        "worker_off": NodeProfile(
            id="worker_off",
            label="Disabled Worker",
            mem_gib=64.0,
            bw_gbs=800.0,
            enabled=False,
            capabilities=["train", "eval", "long-ctx", "cpu-qe"],
        ),
    }
    t_shared = DagTaskConfig(id="t-eval", name="Eval", role="eval", requires=["eval"], cmd="echo eval")
    t_train = DagTaskConfig(id="t-train", name="Train", role="train", requires=["train"], cmd="echo train")
    t_qe = DagTaskConfig(id="t-qe", name="QE", role="eval", requires=["cpu-qe"], cmd="echo qe")

    assert sorted(n.id for n in eligible_nodes(t_shared, nodes)) == ["worker_a", "worker_b"]
    assert [n.id for n in eligible_nodes(t_train, nodes)] == ["worker_a"]
    assert [n.id for n in eligible_nodes(t_qe, nodes)] == ["worker_b"]

    cfg = MultiNodeTopologyConfig(
        topology=MultiNodeTopologyMeta(name="cap-unit", mode="multi-node-dag"),
        nodes=list(nodes.values()),
        tasks=[t_train, t_shared, t_qe],
    )
    slots, ms = compute_schedule(cfg, optimize=True)
    assert ms > 0 and len(slots) == 3
    by_id = {s.task_id: s for s in slots}
    assert by_id["t-train"].node_id == "worker_a"
    assert by_id["t-qe"].node_id == "worker_b"


def test_all_repo_topologies_are_valid_schedulable_dags() -> None:
    """Any topology TOML present under `configs/` must parse, be acyclic, have >=1 eligible node per task,
    and avoid comma-bundled multi-suite `--suites` eval tasks."""
    topo_files = sorted((REPO_ROOT / "configs").glob("topology-*.toml"))
    assert topo_files, "expected at least one topology TOML under configs/"
    for path in topo_files:
        cfg = load_multi_topology(path)
        nodes = {n.id: n for n in cfg.nodes}
        tasks = {t.id: t for t in cfg.tasks}
        assert nodes and tasks, path.name
        for tid, task in tasks.items():
            assert eligible_nodes(task, nodes), f"{path.name}: task `{tid}` has no eligible node"
            for dep in task.depends_on:
                assert dep in tasks, f"{path.name}: task `{tid}` depends on unknown task `{dep}`"
            m = re.search(r"--suites\s+([^\s]+)", task.cmd)
            assert not (m and "," in m.group(1)), f"{path.name}: bundled multi-suite task `{tid}`: {m.group(0)}"
        slots, ms = compute_schedule(cfg, optimize=True)
        assert ms > 0 and len(slots) == len(cfg.tasks), path.name


def test_all_repo_train_recipes_validate_against_schema() -> None:
    """Any training recipe TOML present under `configs/` must validate cleanly against TrainRecipeConfig."""
    recipe_files = sorted((REPO_ROOT / "configs").glob("train-*.toml"))
    assert recipe_files, "expected at least one train recipe TOML under configs/"
    for path in recipe_files:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        cfg = TrainRecipeConfig.model_validate(raw)
        assert cfg.run.name, path.name
