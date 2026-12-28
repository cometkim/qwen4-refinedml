"""Unit tests for fast specialist eval sub-suites, optional SWE-bench final gate, and topology overrides."""

from __future__ import annotations

import pytest

from refinedml.config import REPO_ROOT
from refinedml.eval.cli import (
    CORE_AUX_SUBSUITES,
    CORE_KIND_SUBSUITES,
    SCORE_PROFILES,
    SUITE_INFO,
    SUITE_PROFILES,
    expand_suite_list,
)
from refinedml.eval.scripts.swebench_eval import select_instance_ids
from refinedml.models.scheduler import DagTaskConfig, MultiNodeTopologyConfig, MultiNodeTopologyMeta, NodeProfile
from refinedml.scheduler import apply_topology_overrides, compute_schedule, load_multi_topology, render_task_cmd


def test_specialist_profiles_expand_cleanly_without_duplicates() -> None:
    assert expand_suite_list("t1-fast", SUITE_PROFILES) == [
        "core-trans",
        "translit",
        "euro6",
        "jaclean-pp0",
        "sandglass-a",
    ]
    assert expand_suite_list("t2-fast", SUITE_PROFILES) == [
        "core-long",
        "toolbatch",
        "rpgbatch",
        "cotstress",
        "insttrans-a",
    ]
    assert expand_suite_list("t1-fast,euro6,t2-fast", SUITE_PROFILES).count("euro6") == 1
    assert expand_suite_list("t1-fast", SCORE_PROFILES) == ["metricx-trans", "translit", "euro6", "jaclean", "ibench"]
    assert expand_suite_list("t2-fast", SCORE_PROFILES) == ["metricx-ldoc", "toolbatch", "rpgbatch", "cotstress", "ibench"]
    assert "core-hcode" in expand_suite_list("student-fast", SUITE_PROFILES)
    assert "swebench" in SUITE_INFO


def test_core_kind_subsuites_partition_eval_kinds_cleanly() -> None:
    seen: list[str] = []
    for kinds_csv in CORE_KIND_SUBSUITES.values():
        seen.extend(k.strip() for k in kinds_csv.split(",") if k.strip())
    assert len(seen) == len(set(seen)), "Core sub-suites must not overlap"
    assert set(seen) == {"trans", "instr", "ldoc", "batch", "multi", "general", "math", "hmath", "hcode", "logic"}
    for name in (*CORE_KIND_SUBSUITES, *CORE_AUX_SUBSUITES, *SUITE_PROFILES):
        assert name in SUITE_INFO


def test_swebench_select_instance_ids_monotonically_nested() -> None:
    ids25 = select_instance_ids(25)
    ids50 = select_instance_ids(50)
    ids75 = select_instance_ids(75)
    ids100 = select_instance_ids(100)
    assert len(ids25) == 25 and len(ids50) == 50 and len(ids75) == 75 and len(ids100) == 100
    assert len(set(ids100)) == 100
    assert ids25 == ids50[:25]
    assert ids50 == ids75[:50]
    assert ids75 == ids100[:75]


@pytest.mark.parametrize(
    "topo_name",
    ["topology-mopd-pipeline.toml", "topology-eval-full.toml"],
)
def test_optional_swebench_final_gate_pruning_and_opt_in(topo_name: str) -> None:
    raw_cfg = load_multi_topology(REPO_ROOT / "configs" / topo_name)

    # Default run omits optional `eval-swebench` cleanly and strips it from `score-summary.depends_on`.
    default_cfg, notes = apply_topology_overrides(raw_cfg)
    default_ids = {t.id for t in default_cfg.tasks}
    assert "eval-swebench" not in default_ids
    assert any("omitted optional task(s): eval-swebench" in n for n in notes)
    score_task = next(t for t in default_cfg.tasks if t.id == "score-summary")
    assert "eval-swebench" not in score_task.depends_on
    slots_def, ms_def = compute_schedule(default_cfg, optimize=True)
    assert ms_def > 0 and all(s.task_id != "eval-swebench" for s in slots_def)

    # Opt-in `--enable-tasks eval-swebench --var swebench_limit=100` includes the gate on `eval_node`.
    opt_cfg, opt_notes = apply_topology_overrides(
        raw_cfg,
        enable_tasks=["eval-swebench"],
        topo_vars=["swebench_limit=100"],
    )
    assert any("enabled optional task(s): eval-swebench" in n for n in opt_notes)
    swe_task = next(t for t in opt_cfg.tasks if t.id == "eval-swebench")
    eval_node = next(n for n in opt_cfg.nodes if n.id == "eval_node")
    rendered = render_task_cmd(
        swe_task,
        eval_node,
        {"run_name": "r7", "tag": "r7o0", "topology": f"configs/{topo_name}", **opt_cfg.vars},
    )
    assert "--suites swebench" in rendered
    assert "--swebench-limit 100" in rendered
    assert "--ctx 65536" in rendered
    slots_opt, ms_opt = compute_schedule(opt_cfg, optimize=True)
    assert ms_opt > 0
    swe_slot = next(s for s in slots_opt if s.task_id == "eval-swebench")
    assert swe_slot.node_id == "eval_node"


def test_optional_task_pruning_splices_transitive_dependencies_and_rejects_unknown() -> None:
    cfg = MultiNodeTopologyConfig(
        topology=MultiNodeTopologyMeta(name="opt-splice", mode="multi-node-dag"),
        nodes=[NodeProfile(id="n0", capabilities=["all"])],
        tasks=[
            DagTaskConfig(id="a", name="A", requires=["all"], cmd="echo a"),
            DagTaskConfig(id="opt", name="Opt", depends_on=["a"], requires=["all"], optional=True, cmd="echo opt"),
            DagTaskConfig(id="b", name="B", depends_on=["opt"], requires=["all"], cmd="echo b"),
        ],
    )
    pruned, _ = apply_topology_overrides(cfg)
    assert [t.id for t in pruned.tasks] == ["a", "b"]
    assert next(t for t in pruned.tasks if t.id == "b").depends_on == ["a"]

    with pytest.raises(ValueError, match="Unknown task id"):
        apply_topology_overrides(cfg, enable_tasks=["nonexistent-task"])
