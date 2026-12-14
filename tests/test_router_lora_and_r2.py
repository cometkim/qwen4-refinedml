"""Unit tests for r2 infrastructure: Router LoRA, DeltaNet recurrence guard, assemble filters, DPO guards, and r2 configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from refinedml.config import load_typed_toml
from refinedml.data.assemble import assemble_dataset
from refinedml.data.build_r1_dpo import _same_mode_think_ok, _verbatim_path_preserved
from refinedml.models.config import TrainRecipeConfig
from refinedml.models.scheduler import MultiNodeTopologyConfig
from refinedml.train.router_lora import (
    attach_router_lora,
    build_target_regex,
    disable_router_lora,
    infer_peft_targets_from_adapter,
    load_router_lora,
    parse_layer_ids,
    parse_target_list,
    save_router_lora,
)


class _FakeTopKRouter(nn.Module):
    def __init__(self, hidden_dim: int = 16, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.1)

    def forward(self, hidden_states: torch.Tensor):
        hs = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hs, self.weight)
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True)
        return logits, vals.to(logits.dtype), idx


class _FakeInnerModel(nn.Module):
    def __init__(self, n_layers: int = 4):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.gate = _FakeTopKRouter()
            layers.append(layer)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)


def test_parse_target_list_allows_out_proj_and_blocks_recurrence():
    ok = parse_target_list(
        "self_attn.o_proj,self_attn.q_proj,linear_attn.out_proj,shared_expert.down_proj",
        [],
        no_lm_head=True,
    )
    assert "linear_attn.out_proj" in ok
    pat = build_target_regex(ok)
    assert "linear_attn\\.out_proj" in pat

    for bad in ("linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.in_proj_qkv", "linear_attn.conv1d"):
        with pytest.raises(ValueError, match="recurrence"):
            parse_target_list([bad], [])


def test_router_lora_attach_disable_save_and_reload(tmp_path: Path):
    torch.manual_seed(7)
    m = _FakeInnerModel(n_layers=4)
    x = torch.randn(1, 5, 16)
    base_logits, _, _ = m.model.layers[2].mlp.gate(x)

    params = attach_router_lora(m, rank=2, alpha=2.0, rslora=True, layer_ids=parse_layer_ids("2..3", 4))
    assert len(params) == 4  # 2 layers x (lora_A, lora_B)
    # Zero-initialized lora_B must give exact identity before optimization
    init_logits, _, _ = m.model.layers[2].mlp.gate(x)
    assert torch.allclose(base_logits, init_logits, atol=1e-5)

    # Non-zero lora_B shifts logits, and disable_router_lora restores exact stock logits
    with torch.no_grad():
        m.model.layers[2].mlp.gate.lora_B.fill_(0.25)
    shifted_logits, _, _ = m.model.layers[2].mlp.gate(x)
    assert not torch.allclose(base_logits, shifted_logits, atol=1e-3)
    with disable_router_lora(m):
        ref_logits, _, _ = m.model.layers[2].mlp.gate(x)
    assert torch.allclose(base_logits, ref_logits, atol=1e-5)

    # Persist into adapter dir with dummy PEFT config & verify merge_peft_gguf rank/alpha patterns + reload
    from safetensors.torch import save_file

    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 16, "use_rslora": True}), encoding="utf-8"
    )
    save_file(
        {
            "base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight": torch.zeros(16, 16),
            "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight": torch.zeros(16, 16),
            "base_model.model.model.layers.2.linear_attn.out_proj.lora_A.weight": torch.zeros(16, 16),
            "base_model.model.model.layers.2.linear_attn.out_proj.lora_B.weight": torch.zeros(16, 16),
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    n_saved = save_router_lora(m, str(tmp_path))
    assert n_saved == 4
    cfg = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["rank_pattern"]["model.layers.2.mlp.gate"] == 2
    assert cfg["alpha_pattern"]["model.layers.2.mlp.gate"] == 2.0

    # infer_peft_targets_from_adapter ignores mlp.gate and preserves exact layer-restricted patterns
    inferred = infer_peft_targets_from_adapter(str(tmp_path))
    assert not any("mlp.gate" in t for t in inferred)
    assert any("linear_attn" in t for t in inferred)

    # Reload into a fresh model and verify identical shifted logits
    m2 = _FakeInnerModel(n_layers=4)
    m2.load_state_dict(m.state_dict(), strict=False)
    reloaded_params, meta = load_router_lora(m2, str(tmp_path), "cpu")
    assert len(reloaded_params) == 4 and meta is not None and meta["layers"] == [2, 3]
    reloaded_logits, _, _ = m2.model.layers[2].mlp.gate(x)
    assert torch.allclose(shifted_logits, reloaded_logits, atol=1e-5)


def test_assemble_exclude_and_cap_filters(tmp_path: Path):
    cat = tmp_path / "loop_exit_antidotes"
    cat.mkdir(parents=True)
    rows = [
        {"id": "tx-1", "group": "toolexit-ko", "turns": []},
        {"id": "fx-1", "group": "fastexit-en", "turns": []},
        {"id": "r1-anc-sub-yield-01", "group": "r1-agentic", "turns": []},
        {"id": "tb-1", "group": "toolbatch-a", "turns": []},
        {"id": "tb-2", "group": "toolbatch-b", "turns": []},
        {"id": "tb-3", "group": "toolbatch-c", "turns": []},
        {"id": "keep-1", "group": "r1-longctx-eos", "turns": []},
    ]
    (cat / "00_base.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    m = assemble_dataset(
        tmp_path,
        out,
        mode="full",
        categories=["loop_exit_antidotes"],
        exclude_groups=["toolexit", "fastexit"],
        exclude_ids=["r1-anc-sub-yield-"],
        cap_groups={"toolbatch": 2},
        seed=42,
    )
    kept_ids = [json.loads(ln)["id"] for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert m.total_rows == 3
    assert "keep-1" in kept_ids
    assert "tx-1" not in kept_ids and "fx-1" not in kept_ids and "r1-anc-sub-yield-01" not in kept_ids
    assert sum(1 for i in kept_ids if i.startswith("tb-")) == 2


def test_dpo_path_and_cot_health_guards():
    # Split cd + filename must PASS (r1b dpo-agpath-01/10 fix)
    assert _verbatim_path_preserved(
        "projects/クロノ サーガ_1.50/data/Actors.json",
        'cd "projects/クロノ サーガ_1.50/data" && python3 check.py Actors.json',
    )
    # Corrupted Hangul splice must FAIL
    assert not _verbatim_path_preserved(
        "projects/クロノ サーガ_1.50/data/Actors.json",
        'cd "projects/クロノ 서가_1.50/data" && python3 check.py Actors.json',
    )
    # Empty think chosen vs rich think rejected must FAIL on high effort
    assert not _same_mode_think_ok("high", "", "Let me carefully check the directory and tool schema before acting.")
    assert _same_mode_think_ok("high", "먼저 대상 경로의 가타카나 원문을 확인한 뒤 Agent 도구로 위임하겠습니다.", "short")
    assert _same_mode_think_ok("off", "", "")


def test_r2_configs_validate_cleanly():
    repo = Path(__file__).resolve().parent.parent
    rc = load_typed_toml(repo / "configs" / "train-r2a-kl-sft.toml", TrainRecipeConfig)
    assert rc.train.router_lora_rank == 4
    assert rc.train.kl_anchor == pytest.approx(0.15)
    assert any("linear_attn" in t for t in rc.train.targets)
    topo = load_typed_toml(repo / "configs" / "topology-spark-5090-r2.toml", MultiNodeTopologyConfig)
    ids = {t.id for t in topo.tasks}
    assert {
        "data-verify",
        "train-s1",
        "prepare-spark",
        "prepare-5090",
        "diag-loop-64k",
        "gate-agentic",
        "gate-agentic-70k",
        "eval-insttrans-a",
        "eval-insttrans-b",
        "eval-meme",
        "eval-sandglass",
        "eval-qe",
        "score-summary",
    } <= ids
    assert any("val-agentic-r2.jsonl" in p for p in rc.paths.eval_vals)

    btopo = load_typed_toml(repo / "configs" / "topology-spark-5090-r2-basalt.toml", MultiNodeTopologyConfig)
    bids = {t.id for t in btopo.tasks}
    assert {
        "data-verify",
        "train-s1",
        "diag-loop-64k",
        "gate-agentic",
        "gate-agentic-70k",
        "eval-insttrans-a",
        "eval-insttrans-b",
        "eval-meme",
        "eval-sandglass",
        "eval-qe",
        "score-summary",
    } <= bids
    assert all("strata" not in t.cmd.lower() for t in btopo.tasks)
    # Movable eval tasks should be purely declarative (work_units, no static preferred_node or cmd_by_node)
    movable_evals = [t for t in btopo.tasks if t.id.startswith("eval-") and t.movable]
    assert movable_evals
    assert all(t.preferred_node is None and t.work_units is not None and not t.cmd_by_node for t in movable_evals)


def test_deterministic_strata_and_basalt_config_writers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("REFINEDML_DATA_DIR", str(tmp_path))
    from engines.basalt.prepare_eval import write_basalt_config
    from engines.strata.make_gguf_cfg import write_strata_config

    s_out = write_strata_config(
        out=Path("runs/engines/strata-r2a0.json"),
        trunk=Path("runs/engines/trunk40-UD-Q4_K_XL.r2a0.gguf"),
        pack=Path("runs/engines/pack-r2a0"),
        ctx=98304,
        gpu=0,
    )
    assert s_out == (tmp_path / "runs" / "engines" / "strata-r2a0.json").resolve()
    scfg = json.loads(s_out.read_text(encoding="utf-8"))
    assert scfg["args"][scfg["args"].index("--kv") + 1] == "int8"
    assert scfg["args"][scfg["args"].index("--max-context") + 1] == "98304"

    b_out = write_basalt_config(
        out=Path("runs/engines/basalt-r2a0-96k.json"),
        pack_path=Path("runs/engines/qwen4-r2a0.basalt"),
        alias="qwen4-35b-a3b",
        ctx=98304,
        kv="int8",
        max_running=2,
        gpu=0,
        port=8095,
        teacher_pack=tmp_path / "gemma4.basalt",
    )
    assert b_out == (tmp_path / "runs" / "engines" / "basalt-r2a0-96k.json").resolve()
    bcfg = json.loads(b_out.read_text(encoding="utf-8"))
    assert bcfg["version"] == 2
    assert len(bcfg["models"]) == 2
    assert bcfg["models"][0]["kv"] == "int8"
    assert bcfg["models"][0]["max-context"] == 98304
    assert bcfg["server"]["port"] == 8095


def test_ibench_merge_shards(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p4_ibench_score",
        Path(__file__).resolve().parent.parent / "refinedml" / "eval" / "scripts" / "p4_ibench_score.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    s1 = tmp_path / "pred.r2a0-nd.s1of2.jsonl"
    s2 = tmp_path / "pred.r2a0-nd.s2of2.jsonl"
    s1.write_text('{"case_id":"c0","prediction":"a"}\n{"case_id":"c2","prediction":"c"}\n', encoding="utf-8")
    s2.write_text('{"case_id":"c1","prediction":"b"}\n{"case_id":"c2","prediction":"c"}\n', encoding="utf-8")
    merged = mod.merge_shards(tmp_path, "r2a0-nd", "case_id")
    rows = [json.loads(ln) for ln in merged.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {r["case_id"] for r in rows} == {"c0", "c1", "c2"}
    assert len(rows) == 3


def test_hardware_agnostic_node_types_and_dynamic_scaling():
    from refinedml.scheduler import apply_topology_overrides, compute_schedule, load_multi_topology, render_task_cmd

    repo = Path(__file__).resolve().parent.parent
    base_cfg = load_multi_topology(repo / "configs" / "topology-spark-5090-r2-basalt.toml")

    # 1) Spark-only (--drop-node rtx5090): 100% of tasks schedule cleanly on spark once the lone host declares
    #    every capability. The shipped spark node declares only what it has (no teacher pack, no MetricX, no
    #    external benchmark checkouts), so the teacher, MetricX and ext-bench tasks need those granted here.
    spark_only, _ = apply_topology_overrides(base_cfg, drop_nodes=["rtx5090"])
    everything = [
        "train", "dpo", "merge", "eval-short", "eval-medium", "eval-long", "agentic", "long-ctx", "basalt-long",
        "teacher", "metricx", "cpu", "ext-bench",
    ]
    spark_only = spark_only.model_copy(
        update={"nodes": [n.model_copy(update={"capabilities": everything}) for n in spark_only.nodes]}
    )
    slots_s, ms_s = compute_schedule(spark_only, optimize=True)
    assert all(s.node_id == "spark" for s in slots_s)
    assert ms_s > 400.0

    # 2) Add rented H100 via hardware preset (--add-node type=hopper-80g): HEFT dramatically shrinks makespan
    with_h100, _ = apply_topology_overrides(
        base_cfg,
        add_nodes=["id=h100,type=hopper-80g,ssh_env=H100_SSH_HOST,sync_lora_env=SPARK_SSH_HOST"],
    )
    slots_h, ms_h = compute_schedule(with_h100, optimize=True)
    assert any(s.node_id == "h100" for s in slots_h)
    assert ms_h < ms_s * 0.5

    # 3) Dual-GPU single host: GPU 0 and GPU 1 auto-isolate port, PID, log, and student_api
    dual_gpu, _ = apply_topology_overrides(
        base_cfg,
        add_nodes=["id=local-gpu0,type=blackwell-24g,gpu_index=0,transport=local,reserve=1024"],
        node_vars=["rtx5090:vram_reserve_mib=256"],
    )
    nodes_by_id = {n.id: n for n in dual_gpu.nodes}
    t_meme = next(t for t in dual_gpu.tasks if t.id == "eval-meme")
    vars_all = {**dual_gpu.vars, "run_name": "r2a", "tag": "r2a0"}
    cmd_g0 = render_task_cmd(t_meme, nodes_by_id["local-gpu0"], vars_all)
    cmd_g1 = render_task_cmd(t_meme, nodes_by_id["rtx5090"], vars_all)
    assert "--port 8095" in cmd_g0 and "http://127.0.0.1:8095/v1" in cmd_g0
    assert "--port 8096" in cmd_g1 and "http://127.0.0.1:8096/v1" in cmd_g1
    assert "--vram-reserve-mib 1024" in cmd_g0 and "--vram-reserve-mib 256" in cmd_g1
    assert "basalt-local-gpu0.pid" in cmd_g0 and "basalt-rtx5090.pid" in cmd_g1


def test_empirical_speed_calibration_overrides_static_priors(tmp_path: Path):
    from refinedml.models.scheduler import HistoryRecord
    from refinedml.scheduler import compute_schedule, load_empirical_speed_scales, load_multi_topology

    repo = Path(__file__).resolve().parent.parent
    cfg = load_multi_topology(repo / "configs" / "topology-spark-5090-r2-basalt.toml")
    hp = tmp_path / "history.jsonl"
    # Simulate RTX 5090 suffering 3.0x slowdown on memory_heavy (e.g. dual-GPU host contention)
    rec = HistoryRecord(
        at_utc="2026-12-14T12:00:00Z",
        run_name="r2-test",
        topology=cfg.topology.name,
        task_id="eval-pfgen-a",
        node_id="rtx5090",
        role="eval",
        workload="memory_heavy",
        est_min=11.0,
        actual_min=33.0,
        drift_pct=200.0,
        exit_code=0,
        work_units=41.8,
        effective_speed=41.8 / 33.0,
        concurrent_peers=2,
    )
    hp.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    scales = load_empirical_speed_scales(cfg, path=hp)
    assert scales["rtx5090:memory_heavy"] == pytest.approx(3.0, rel=1e-2)
    # Schedule using empirical scales must reflect ~3x slower memory_heavy on rtx5090
    _slots_prior, ms_prior = compute_schedule(cfg, optimize=True)
    slots_emp, ms_emp = compute_schedule(cfg, optimize=True, speed_scale=scales)
    assert ms_emp > ms_prior
    # And compute_heavy on rtx5090 keeps its workload-specific separation (not polluted by memory_heavy scale)
    s_pf = next(s for s in slots_emp if s.task_id == "eval-pfgen-a")
    assert s_pf.est_min >= 25.0
