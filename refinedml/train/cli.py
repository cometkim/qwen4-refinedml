"""`refinedml-train`: Unified 3-Stage MOPD + OAPL training CLI (`sft`, `prompts`, `rollout`, `mopd`, `oapl`, `history`)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.config import RefinedMLSettings, load_typed_toml, resolve_path
from refinedml.models.config import TrainHyperparams, TrainRecipeConfig
from refinedml.models.manifest import DatasetManifest, TrainedManifest
from refinedml.preflight import build_training_plan, format_plan
from refinedml.train.rl_rewards import build_mopd_prompts, build_oapl_prompts

TRAIN_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = TRAIN_DIR / "train_lora.py"
MOPD_SCRIPT = TRAIN_DIR / "train_mopd.py"
OAPL_SCRIPT = TRAIN_DIR / "train_rl.py"
ROLLOUT_SCRIPT = TRAIN_DIR / "rollout_rl.py"

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Unified 3-Stage Qwen4-RefinedML training CLI (Stage 1 SFT -> Stage 2 MOPD -> Stage 3 OAPL).",
)


class TrainStage(StrEnum):
    plan = "plan"
    dry = "dry"
    smoke = "smoke"
    train = "train"


class PromptKind(StrEnum):
    mopd = "mopd"
    oapl = "oapl"


def _trainer_args(
    hp: TrainHyperparams,
    weights: Path,
    train_jsonl: Path,
    val_jsonl: Path | None,
    out_dir: Path,
    resume: Path | None,
) -> list[str]:
    args = [
        str(weights),
        str(train_jsonl),
        "--out",
        str(out_dir),
        "--epochs",
        str(hp.epochs),
        "--lr",
        str(hp.lr),
        "--rank",
        str(hp.rank),
        "--alpha",
        str(hp.alpha),
        "--accum",
        str(hp.accum),
        "--batch",
        str(hp.batch),
        "--token-cap",
        str(hp.token_cap),
        "--max-len",
        str(hp.max_len),
        "--bucket",
        str(hp.bucket),
        "--experts",
        hp.experts,
        "--mem-cap",
        str(hp.mem_cap),
        "--ngram",
        hp.ngram,
        "--script-ban",
        str(hp.script_ban),
        "--script-ban-english",
        str(hp.script_ban_english),
        "--script-ban-eps",
        str(hp.script_ban_eps),
        "--head-chunk",
        str(hp.head_chunk),
        "--focus-weight",
        str(hp.focus_weight),
    ]
    if val_jsonl is not None and val_jsonl.is_file():
        args += ["--val", str(val_jsonl)]
    if hp.script_ban_answer is not None:
        args += ["--script-ban-answer", str(hp.script_ban_answer)]
    if hp.script_ban_english_answer is not None:
        args += ["--script-ban-english-answer", str(hp.script_ban_english_answer)]
    if hp.script_ban_form != "hinge":
        args += ["--script-ban-form", hp.script_ban_form]
    if hp.checkpoint:
        args.append("--checkpoint")
    if hp.checkpoint_above > 0:
        args += ["--checkpoint-above", str(hp.checkpoint_above)]
    if hp.rslora:
        args.append("--rslora")
    if hp.no_lm_head:
        args.append("--no-lm-head")
    if hp.targets:
        args += ["--targets", ",".join(hp.targets)]
    args.append("--exempt-tool-calls" if hp.exempt_tool_calls else "--no-exempt-tool-calls")
    if hp.kl_anchor > 0.0:
        args += ["--kl-anchor", str(hp.kl_anchor), "--kl-mode", hp.kl_mode]
        args.append("--kl-exempt-focus" if hp.kl_exempt_focus else "--no-kl-exempt-focus")
    elif hp.kl_only_weight > 0.0:
        args += ["--kl-mode", hp.kl_mode]
    if hp.think_ce_weight != 1.0:
        args += ["--think-ce-weight", str(hp.think_ce_weight)]
    if hp.think_kl_weight != 1.0:
        args += ["--think-kl-weight", str(hp.think_kl_weight)]
    if hp.kl_only_weight != 0.5:
        args += ["--kl-only-weight", str(hp.kl_only_weight)]
    if hp.kl_only_per_step != 1:
        args += ["--kl-only-per-step", str(hp.kl_only_per_step)]
    if hp.optimizer != "auto":
        args += ["--optimizer", hp.optimizer]
    if hp.lora_dtype != "fp32":
        args += ["--lora-dtype", hp.lora_dtype]
    args.append("--blackwell-fuse" if hp.blackwell_fuse else "--no-blackwell-fuse")
    if hp.triton_grouped_mm is not None:
        args.append("--triton-grouped-mm" if hp.triton_grouped_mm else "--no-triton-grouped-mm")
    args.append("--fla-conv1d" if hp.fla_conv1d else "--no-fla-conv1d")
    if hp.mask_empty_think:
        args.append("--mask-empty-think")
    if resume is not None:
        args += ["--resume", str(resume)]
    return args


def _build_smoke_subset(train_jsonl: Path, smoke_jsonl: Path, per_group: int = 4) -> int:
    seen: dict[str, int] = {}
    kept: list[str] = []
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            g = str(json.loads(line).get("group", "unknown")).split("-")[0]
            if seen.get(g, 0) < per_group:
                kept.append(line)
                seen[g] = seen.get(g, 0) + 1
    smoke_jsonl.parent.mkdir(parents=True, exist_ok=True)
    smoke_jsonl.write_text("".join(kept), encoding="utf-8", newline="\n")
    return len(kept)


def _upsert_timeline(
    train_root: Path,
    run_id: str,
    out_dir: Path,
    *,
    algo: str = "sft",
    hp: TrainHyperparams | None = None,
    resume_dir: Path | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Append or update `runs/train/timeline.jsonl` with host-agnostic run metadata."""
    tl_path = train_root / "timeline.jsonl"
    entry: dict[str, Any] = {
        "run_id": run_id,
        "algo": algo,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "has_final_adapter": (out_dir / "final" / "adapter_model.safetensors").is_file(),
        "parent": str(resume_dir) if resume_dir else None,
    }
    if hp is not None:
        entry["hinge"] = {
            "form": hp.script_ban_form,
            "ans_scr": hp.script_ban_answer if hp.script_ban_answer is not None else hp.script_ban,
            "cot_scr": hp.script_ban,
            "ans_en": hp.script_ban_english_answer
            if hp.script_ban_english_answer is not None
            else hp.script_ban_english,
            "cot_en": hp.script_ban_english,
            "exempt_tool_calls": hp.exempt_tool_calls,
        }
        entry["lora"] = {
            "rank": hp.rank,
            "alpha": hp.alpha,
            "rslora": hp.rslora,
            "no_lm_head": hp.no_lm_head,
            "kl_anchor": hp.kl_anchor,
            "kl_mode": hp.kl_mode,
        }
    if meta:
        entry["meta"] = meta
    log_jsonl = out_dir / "log.jsonl"
    if log_jsonl.is_file():
        step_rows = [json.loads(ln) for ln in log_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if step_rows:
            last = step_rows[-1]
            if "step" in last and ("of" in last or "total_steps" in last):
                entry["steps"] = f"{last['step']}/{last.get('of', last.get('total_steps'))}"
            if "loss" in last:
                entry["last_loss"] = round(float(last["loss"]), 4)
            if "dom_gap" in last:
                entry["dom_gap"] = last["dom_gap"]
            if "delta_abs" in last:
                entry["delta_abs"] = last["delta_abs"]
    diag_log = out_dir / "eval-diag.log"
    if diag_log.is_file():
        txt = diag_log.read_text(encoding="utf-8", errors="replace")
        vals = [float(m) for m in re.findall(r"val[ _]loss[= ]([0-9.]+)", txt)]
        if vals:
            entry["val_losses"] = vals
        m_diag = re.search(
            r"answer\s+other\b.*?at 0\.7:\s*([0-9.]+).*?CE\s+([0-9.]+)\s+H\s+([0-9.]+)",
            txt,
        ) or re.search(r"own_other=([0-9.]+).*?CE=([0-9.]+).*?H=([0-9.]+)", txt)
        if m_diag:
            entry["diag_own_other_t07"] = float(m_diag.group(1))
            entry["diag_ce"] = float(m_diag.group(2))
            entry["diag_h"] = float(m_diag.group(3))
    existing: list[dict[str, Any]] = []
    if tl_path.is_file():
        existing = [
            json.loads(ln)
            for ln in tl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("run_id") != run_id
        ]
    existing.append(entry)
    tl_path.parent.mkdir(parents=True, exist_ok=True)
    tl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _run_cmd(cmd: list[str], log_path: Path, extra_env: dict[str, str] | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("MALLOC_ARENA_MAX", "4")
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    env.setdefault("MALLOC_ARENA_MAX", "4")
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    if extra_env:
        env.update(extra_env)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
            log_fh.flush()
        return proc.wait()


def _resolve_train_python(settings: RefinedMLSettings) -> str:
    return settings.train_python or sys.executable


def _resolve_weights(settings: RefinedMLSettings, weights: Path | None, default: str = "weights/Qwen4-35B-A3B") -> Path:
    return resolve_path(weights or settings.base_model_dir or default)


@app.command("sft")
def sft(
    config: Annotated[
        Path | None, typer.Option("--config", help="TOML specialist SFT recipe (or set REFINEDML_TRAIN_CONFIG).")
    ] = None,
    run_name: Annotated[str | None, typer.Option("--run-name", help="Override output run subdirectory name.")] = None,
    weights: Annotated[Path | None, typer.Option("--weights", help="Override base model directory.")] = None,
    train_jsonl: Annotated[Path | None, typer.Option("--train", help="Override unified training JSONL.")] = None,
    resume: Annotated[Path | None, typer.Option("--resume", help="Override resume LoRA adapter directory.")] = None,
    stage: Annotated[TrainStage, typer.Option("--stage", help="Stop after this stage.")] = TrainStage.train,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Run preflight/bandwidth/ETA plan and exit.")] = False,
    skip_bandwidth_probe: Annotated[
        bool, typer.Option("--skip-bandwidth-probe", help="Skip memory/disk bandwidth probe.")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Proceed even if preflight reports FAIL.")] = False,
    gpu: Annotated[int, typer.Option("--gpu", min=0, help="CUDA GPU index.")] = 0,
) -> None:
    """Stage 1: Preflight-gated Specialist Teacher SFT (dry -> smoke -> train -> eval-diag)."""
    settings = RefinedMLSettings()
    cfg_path = config or settings.train_config
    if cfg_path is None:
        raise typer.BadParameter("Pass --config <path> (or set REFINEDML_TRAIN_CONFIG).", param_hint="--config")
    cfg: TrainRecipeConfig = load_typed_toml(cfg_path, TrainRecipeConfig)

    effective_run = run_name or cfg.run.name
    weights_dir = _resolve_weights(settings, weights, cfg.paths.weights)
    train_path = resolve_path(train_jsonl or cfg.paths.train_jsonl)
    runs_root = resolve_path(settings.runs_dir or cfg.paths.runs_dir)
    out_dir = runs_root / "train" / effective_run
    resume_raw = resume or (Path(cfg.paths.resume_adapter) if cfg.paths.resume_adapter else None)
    resume_dir = resolve_path(resume_raw) if resume_raw else None
    val_paths = [resolve_path(p) for p in cfg.paths.eval_vals]
    primary_val = val_paths[0] if val_paths else None

    if not train_path.is_file():
        typer.echo(
            f"[train:sft] Missing training JSONL: {train_path}. "
            "Run `uv run refinedml-data assemble --data-dir <dir> --mode full --out <path>` first.",
            err=True,
        )
        raise typer.Exit(code=1)

    plan = build_training_plan(
        cfg.train,
        weights_dir=weights_dir,
        train_path=train_path,
        val_paths=val_paths,
        out_dir=out_dir,
        resume_dir=resume_dir,
        gpu_index=gpu,
        probe_bw=not skip_bandwidth_probe,
    )
    typer.echo(format_plan(plan))

    effective_stage = TrainStage.plan if plan_only else stage
    if effective_stage == TrainStage.plan:
        raise typer.Exit(code=0 if plan.ready else 1)
    if not plan.ready and not force:
        typer.echo("[train:sft] Aborting due to preflight FAIL items. Pass --force to override.", err=True)
        raise typer.Exit(code=1)
    if (out_dir / "final" / "adapter_model.safetensors").is_file():
        typer.echo(f"[train:sft] Refusing to overwrite existing checkpoint: {out_dir / 'final'}", err=True)
        raise typer.Exit(code=1)

    py_bin = _resolve_train_python(settings)
    base_args = _trainer_args(cfg.train, weights_dir, train_path, primary_val, out_dir, resume_dir)

    typer.echo(f"\n=== [{effective_run}] Stage 1/3: CPU dry-run ({time.strftime('%H:%M:%S')}) ===")
    rc = _run_cmd(
        [py_bin, "-u", str(TRAIN_SCRIPT), *base_args, "--dry-run"],
        out_dir / "dry.log",
        extra_env={"CUDA_VISIBLE_DEVICES": ""},
    )
    if rc != 0 or effective_stage == TrainStage.dry:
        raise typer.Exit(code=rc)

    typer.echo(f"\n=== [{effective_run}] Stage 2/3: 2-step GPU smoke ({time.strftime('%H:%M:%S')}) ===")
    smoke_jsonl = out_dir / "smoke.jsonl"
    _build_smoke_subset(train_path, smoke_jsonl)
    smoke_args = _trainer_args(cfg.train, weights_dir, smoke_jsonl, primary_val, out_dir / "_smoke_tmp", resume_dir)
    rc = _run_cmd(
        [py_bin, "-u", str(TRAIN_SCRIPT), *smoke_args, "--bench", "2"],
        out_dir / "smoke.log",
        extra_env={"CUDA_VISIBLE_DEVICES": str(gpu)},
    )
    if rc != 0 or effective_stage == TrainStage.smoke:
        raise typer.Exit(code=rc)

    typer.echo(f"\n=== [{effective_run}] Stage 3/3: Training ({time.strftime('%H:%M:%S')}) ===")
    rc = _run_cmd(
        [py_bin, "-u", str(TRAIN_SCRIPT), *base_args, "--save-every", str(cfg.train.save_every)],
        out_dir / "train.log",
        extra_env={"CUDA_VISIBLE_DEVICES": str(gpu)},
    )
    if rc != 0:
        raise typer.Exit(code=rc)

    final_adapter = out_dir / "final"
    if (final_adapter / "adapter_model.safetensors").is_file():
        sidecar = train_path.with_suffix(train_path.suffix + ".manifest.json")
        if sidecar.is_file():
            ds_mf = DatasetManifest.model_validate_json(sidecar.read_text(encoding="utf-8"))
            trained = TrainedManifest(
                run_name=effective_run,
                completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                resume_from=str(resume_dir) if resume_dir else None,
                recipe=cfg.train.model_dump(),
                dataset_mode=ds_mf.mode,
                dataset_since=ds_mf.since,
                train_jsonl_sha256=ds_mf.train_jsonl_sha256,
                shards=ds_mf.shards,
                row_fingerprints=ds_mf.row_fingerprints,
            )
        else:
            from refinedml.data.assemble import file_sha256, row_fingerprint

            fps = sorted(
                {
                    row_fingerprint(json.loads(line))
                    for line in train_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
            )
            trained = TrainedManifest(
                run_name=effective_run,
                completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                resume_from=str(resume_dir) if resume_dir else None,
                recipe=cfg.train.model_dump(),
                dataset_mode="custom",
                train_jsonl_sha256=file_sha256(train_path),
                row_fingerprints=fps,
            )
        (final_adapter / "trained_manifest.json").write_text(
            trained.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    diag_paths = [resolve_path(p) for p in cfg.paths.diag_files if resolve_path(p).is_file()]
    if (final_adapter / "adapter_model.safetensors").is_file() and (val_paths or diag_paths):
        typer.echo(
            f"\n=== [{effective_run}] Post-train single-load multi-val & diagnostics ({time.strftime('%H:%M:%S')}) ==="
        )
        eval_cmd = [
            py_bin,
            "-u",
            str(TRAIN_SCRIPT),
            str(weights_dir),
            "--eval-only",
            "--max-len",
            str(cfg.train.max_len),
            "--head-chunk",
            str(cfg.train.head_chunk),
            "--script-ban-eps",
            str(cfg.train.script_ban_eps),
            "--experts",
            cfg.train.experts,
            "--ngram",
            cfg.train.ngram,
            "--diag-batch",
            "4",
            "--diag-limit",
            "64",
            "--resume",
            str(final_adapter),
            "--rank",
            str(cfg.train.rank),
            "--alpha",
            str(cfg.train.alpha),
        ]
        if cfg.train.rslora:
            eval_cmd.append("--rslora")
        if cfg.train.no_lm_head:
            eval_cmd.append("--no-lm-head")
        for vp in val_paths:
            if vp.is_file():
                eval_cmd += ["--eval-val", str(vp)]
        for dp in diag_paths:
            eval_cmd += ["--diag", str(dp)]
        eval_rc = _run_cmd(eval_cmd, out_dir / "eval-diag.log", extra_env={"CUDA_VISIBLE_DEVICES": str(gpu)})
        if eval_rc != 0:
            typer.echo(f"[train:sft] Post-train eval-diag failed (rc={eval_rc}, see {out_dir / 'eval-diag.log'}).", err=True)
            raise typer.Exit(code=eval_rc)

    _upsert_timeline(runs_root / "train", effective_run, out_dir, algo="sft", hp=cfg.train, resume_dir=resume_dir)


@app.command("prompts")
def prompts(
    kind: Annotated[PromptKind, typer.Option("--kind", help="Prompt set kind: `mopd` (3-domain) or `oapl` (6-slice).")],
    out: Annotated[Path, typer.Option("--out", help="Output prompts JSONL path.")],
    t1_dir: Annotated[Path, typer.Option("--t1-dir", help="Specialist T1 corpus dir.")] = Path(
        "data_r6/t1_short_translit"
    ),
    t2_dir: Annotated[Path, typer.Option("--t2-dir", help="Specialist T2 corpus dir.")] = Path("data_r6/t2_long_doc"),
    preserve_dir: Annotated[Path, typer.Option("--preserve-dir", help="Preservation anchors corpus dir.")] = Path(
        "data_r5"
    ),
    n_t1: Annotated[int, typer.Option("--n-t1")] = 240,
    n_t2: Annotated[int, typer.Option("--n-t2")] = 200,
    n_t3: Annotated[int, typer.Option("--n-t3")] = 160,
    n_trans: Annotated[int, typer.Option("--n-trans")] = 100,
    n_long: Annotated[int, typer.Option("--n-long")] = 36,
    n_translit: Annotated[int, typer.Option("--n-translit")] = 48,
    n_ja: Annotated[int, typer.Option("--n-ja")] = 64,
    n_batch: Annotated[int, typer.Option("--n-batch")] = 24,
    n_preserve: Annotated[int, typer.Option("--n-preserve")] = 48,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Build contamination-free prompt JSONL for Stage-2 MOPD or Stage-3 OAPL rollouts."""
    out_p = resolve_path(out)
    if kind == PromptKind.mopd:
        built = build_mopd_prompts(
            resolve_path(t1_dir),
            resolve_path(t2_dir),
            resolve_path(preserve_dir),
            out_p,
            n_t1=n_t1,
            n_t2=n_t2,
            n_t3=n_t3,
            seed=seed,
        )
    else:
        built = build_oapl_prompts(
            resolve_path(t1_dir),
            resolve_path(t2_dir),
            resolve_path(preserve_dir),
            out_p,
            n_trans=n_trans,
            n_long=n_long,
            n_translit=n_translit,
            n_ja=n_ja,
            n_batch=n_batch,
            n_preserve=n_preserve,
            seed=seed,
        )
    typer.echo(f"[train:prompts:{kind.value}] Built {len(built)} prompts -> {out_p}")


@app.command("rollout")
def rollout(
    prompts_path: Annotated[Path, typer.Option("--prompts", help="Input prompts JSONL.")],
    out: Annotated[Path, typer.Option("--out", help="Output scored rollouts JSONL.")],
    api: Annotated[str, typer.Option("--api", help="OpenAI-compatible inference server URL.")] = "http://127.0.0.1:8096/v1",
    model: Annotated[str, typer.Option("--model")] = "qwen4-35b-a3b",
    group_size: Annotated[int, typer.Option("--group-size", min=1)] = 4,
    workers: Annotated[int, typer.Option("--workers", min=1)] = 12,
    temperature: Annotated[float, typer.Option("--temperature")] = 0.7,
    top_p: Annotated[float, typer.Option("--top-p")] = 0.9,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    limit: Annotated[int, typer.Option("--limit", min=0)] = 0,
    reinforced: Annotated[bool, typer.Option("--reinforced/--no-reinforced")] = True,
    metricx: Annotated[bool, typer.Option("--metricx/--no-metricx")] = False,
    metricx_device: Annotated[str, typer.Option("--metricx-device")] = "cpu",
    metricx_batch: Annotated[int, typer.Option("--metricx-batch", min=1)] = 8,
) -> None:
    """Sample concurrent on-policy rollouts for MOPD or OAPL (resumable, optional MetricX-24 QE)."""
    cmd = [
        sys.executable,
        "-u",
        str(ROLLOUT_SCRIPT),
        "--prompts",
        str(resolve_path(prompts_path)),
        "--out",
        str(resolve_path(out)),
        "--api",
        api,
        "--model",
        model,
        "--group-size",
        str(group_size),
        "--workers",
        str(workers),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--metricx-device",
        metricx_device,
        "--metricx-batch",
        str(metricx_batch),
    ]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    if reinforced:
        cmd.append("--reinforced")
    if metricx:
        cmd.append("--metricx")
    rc = subprocess.run(cmd, check=False).returncode
    raise typer.Exit(code=rc)


@app.command("mopd")
def mopd(
    run_name: Annotated[str, typer.Option("--run-name", help="Output run directory name under runs/train/.")],
    rollouts: Annotated[Path, typer.Option("--rollouts", help="3-domain on-policy rollouts JSONL.")],
    teacher_t1: Annotated[Path, typer.Option("--teacher-t1", help="Specialist T1 LoRA adapter directory.")],
    teacher_t2: Annotated[Path, typer.Option("--teacher-t2", help="Specialist T2 LoRA adapter directory.")],
    init_adapter: Annotated[Path | None, typer.Option("--init-adapter", help="Optional Round-2 starting adapter.")] = None,
    init_mode: Annotated[str, typer.Option("--init-mode", help="svd_teachers | shared_a | fresh")] = "svd_teachers",
    weights: Annotated[Path | None, typer.Option("--weights", help="Override base model directory.")] = None,
    domain_ratios: Annotated[str, typer.Option("--domain-ratios")] = "t1:0.42,t2:0.33,t3:0.25",
    domain_loss_weights: Annotated[str, typer.Option("--domain-loss-weights")] = "t1:1.0,t2:1.0,t3:1.0",
    topk: Annotated[int, typer.Option("--topk", min=4)] = 32,
    jsd_weight: Annotated[float, typer.Option("--jsd-weight", min=0.0, max=1.0)] = 0.5,
    steps: Annotated[int, typer.Option("--steps", min=1)] = 80,
    accum: Annotated[int, typer.Option("--accum", min=1)] = 16,
    lr: Annotated[float, typer.Option("--lr")] = 1e-5,
    entropy_coef: Annotated[float, typer.Option("--entropy-coef")] = 0.0,
    max_len: Annotated[int, typer.Option("--max-len")] = 8192,
    head_chunk: Annotated[int, typer.Option("--head-chunk")] = 256,
    mask_empty_think: Annotated[bool, typer.Option("--mask-empty-think/--no-mask-empty-think")] = True,
    drop_length_finish: Annotated[bool, typer.Option("--drop-length-finish/--no-drop-length-finish")] = True,
    drop_budget_cutoff: Annotated[bool, typer.Option("--drop-budget-cutoff/--no-drop-budget-cutoff")] = True,
    drop_loops: Annotated[bool, typer.Option("--drop-loops/--no-drop-loops")] = True,
    drop_protocol_broken: Annotated[bool, typer.Option("--drop-protocol-broken/--no-drop-protocol-broken")] = True,
    min_reward: Annotated[float | None, typer.Option("--min-reward")] = None,
    teacher_cache: Annotated[Path | None, typer.Option("--teacher-cache")] = None,
    eval_vals: Annotated[
        str,
        typer.Option("--eval-vals", help="Comma-separated BF16 val JSONLs after training."),
    ] = "data_r6/t1_short_translit/validation/val-r5-core.jsonl,data_r6/t1_short_translit/validation/val-r5-euro6-translit.jsonl,data_r6/t2_long_doc/validation/val-r6-t2-ldoc.jsonl,data_r6/t1_short_translit/validation/val-r5-preserve.jsonl",
    save_every: Annotated[int, typer.Option("--save-every", min=1)] = 40,
    log_every: Annotated[int, typer.Option("--log-every", min=1)] = 4,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    gpu: Annotated[int, typer.Option("--gpu", min=0)] = 0,
) -> None:
    """Stage 2: Dense Top-K+Tail Multi-Teacher On-Policy Distillation (T1 + T2 + T3=stock -> Student)."""
    settings = RefinedMLSettings()
    weights_dir = _resolve_weights(settings, weights)
    runs_root = resolve_path(settings.runs_dir)
    out_dir = runs_root / "train" / run_name
    if not dry_run and (out_dir / "final" / "adapter_model.safetensors").is_file():
        typer.echo(f"[train:mopd] Refusing to overwrite existing checkpoint: {out_dir / 'final'}", err=True)
        raise typer.Exit(code=1)

    py_bin = _resolve_train_python(settings)
    resolved_vals = ",".join(str(resolve_path(p.strip())) for p in eval_vals.split(",") if p.strip())
    cmd = [
        py_bin,
        "-u",
        str(MOPD_SCRIPT),
        str(weights_dir),
        str(resolve_path(rollouts)),
        "--teacher-t1",
        str(resolve_path(teacher_t1)),
        "--teacher-t2",
        str(resolve_path(teacher_t2)),
        "--init-mode",
        init_mode,
        "--out",
        str(out_dir),
        "--domain-ratios",
        domain_ratios,
        "--domain-loss-weights",
        domain_loss_weights,
        "--topk",
        str(topk),
        "--jsd-weight",
        str(jsd_weight),
        "--steps",
        str(steps),
        "--accum",
        str(accum),
        "--lr",
        str(lr),
        "--entropy-coef",
        str(entropy_coef),
        "--max-len",
        str(max_len),
        "--head-chunk",
        str(head_chunk),
        "--save-every",
        str(save_every),
        "--log-every",
        str(log_every),
        "--seed",
        str(seed),
        "--mask-empty-think" if mask_empty_think else "--no-mask-empty-think",
        "--drop-length-finish" if drop_length_finish else "--no-drop-length-finish",
        "--drop-budget-cutoff" if drop_budget_cutoff else "--no-drop-budget-cutoff",
        "--drop-loops" if drop_loops else "--no-drop-loops",
        "--drop-protocol-broken" if drop_protocol_broken else "--no-drop-protocol-broken",
    ]
    if init_adapter is not None:
        cmd += ["--init-adapter", str(resolve_path(init_adapter))]
    if min_reward is not None:
        cmd += ["--min-reward", str(min_reward)]
    if teacher_cache is not None:
        cmd += ["--teacher-cache", str(resolve_path(teacher_cache))]
    if resolved_vals:
        cmd += ["--eval-vals", resolved_vals]
    if dry_run:
        cmd.append("--dry-run")

    extra_env = {"CUDA_VISIBLE_DEVICES": "" if dry_run else str(gpu)}
    rc = _run_cmd(cmd, out_dir / ("dry.log" if dry_run else "train.log"), extra_env=extra_env)
    if rc != 0:
        raise typer.Exit(code=rc)
    if not dry_run:
        _upsert_timeline(
            runs_root / "train",
            run_name,
            out_dir,
            algo="mopd",
            resume_dir=resolve_path(init_adapter) if init_adapter else None,
            meta={
                "teacher_t1": str(teacher_t1),
                "teacher_t2": str(teacher_t2),
                "init_mode": init_mode,
                "topk": topk,
                "jsd_weight": jsd_weight,
                "domain_ratios": domain_ratios,
            },
        )


@app.command("oapl")
def oapl(
    run_name: Annotated[str, typer.Option("--run-name", help="Output run directory name under runs/train/.")],
    rollouts: Annotated[Path, typer.Option("--rollouts", help="Scored group rollouts JSONL from `rollout`.")],
    resume: Annotated[Path, typer.Option("--resume", help="Starting LoRA adapter (e.g. Stage-2 MOPD final).")],
    weights: Annotated[Path | None, typer.Option("--weights", help="Override base model directory.")] = None,
    epochs: Annotated[float, typer.Option("--epochs")] = 1.0,
    lr: Annotated[float, typer.Option("--lr")] = 1e-5,
    accum_groups: Annotated[int, typer.Option("--accum-groups", min=1)] = 8,
    beta1: Annotated[float, typer.Option("--beta1")] = 0.7,
    beta2: Annotated[float, typer.Option("--beta2")] = 1.2,
    length_norm: Annotated[bool, typer.Option("--length-norm/--no-length-norm")] = True,
    entropy_coef: Annotated[float, typer.Option("--entropy-coef")] = 0.001,
    max_len: Annotated[int, typer.Option("--max-len")] = 8192,
    head_chunk: Annotated[int, typer.Option("--head-chunk")] = 512,
    old_logp_cache: Annotated[Path | None, typer.Option("--old-logp-cache")] = None,
    eval_vals: Annotated[
        str,
        typer.Option("--eval-vals", help="Comma-separated BF16 val JSONLs after training."),
    ] = "data_r6/t1_short_translit/validation/val-r5-core.jsonl,data_r6/t1_short_translit/validation/val-r5-euro6-translit.jsonl,data_r6/t2_long_doc/validation/val-r6-t2-ldoc.jsonl,data_r6/t1_short_translit/validation/val-r5-preserve.jsonl",
    save_every: Annotated[int, typer.Option("--save-every", min=1)] = 40,
    log_every: Annotated[int, typer.Option("--log-every", min=1)] = 2,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    gpu: Annotated[int, typer.Option("--gpu", min=0)] = 0,
) -> None:
    """Stage 3: Reinforced-Verifier OAPL (off-policy optimal advantage regression)."""
    settings = RefinedMLSettings()
    weights_dir = _resolve_weights(settings, weights)
    runs_root = resolve_path(settings.runs_dir)
    out_dir = runs_root / "train" / run_name
    resume_dir = resolve_path(resume)
    if not dry_run and (out_dir / "final" / "adapter_model.safetensors").is_file():
        typer.echo(f"[train:oapl] Refusing to overwrite existing checkpoint: {out_dir / 'final'}", err=True)
        raise typer.Exit(code=1)

    py_bin = _resolve_train_python(settings)
    resolved_vals = ",".join(str(resolve_path(p.strip())) for p in eval_vals.split(",") if p.strip())
    cmd = [
        py_bin,
        "-u",
        str(OAPL_SCRIPT),
        str(weights_dir),
        str(resolve_path(rollouts)),
        "--resume",
        str(resume_dir),
        "--out",
        str(out_dir),
        "--epochs",
        str(epochs),
        "--lr",
        str(lr),
        "--accum-groups",
        str(accum_groups),
        "--beta1",
        str(beta1),
        "--beta2",
        str(beta2),
        "--entropy-coef",
        str(entropy_coef),
        "--max-len",
        str(max_len),
        "--head-chunk",
        str(head_chunk),
        "--save-every",
        str(save_every),
        "--log-every",
        str(log_every),
        "--seed",
        str(seed),
        "--oapl-length-norm" if length_norm else "--no-oapl-length-norm",
    ]
    if old_logp_cache is not None:
        cmd += ["--old-logp-cache", str(resolve_path(old_logp_cache))]
    if resolved_vals:
        cmd += ["--eval-vals", resolved_vals]
    if dry_run:
        cmd.append("--dry-run")

    extra_env = {"CUDA_VISIBLE_DEVICES": "" if dry_run else str(gpu)}
    rc = _run_cmd(cmd, out_dir / ("dry.log" if dry_run else "train.log"), extra_env=extra_env)
    if rc != 0:
        raise typer.Exit(code=rc)
    if not dry_run:
        _upsert_timeline(
            runs_root / "train",
            run_name,
            out_dir,
            algo="oapl",
            resume_dir=resume_dir,
            meta={"beta1": beta1, "beta2": beta2, "length_norm": length_norm, "lr": lr},
        )


@app.command("history")
def history() -> None:
    """Display unified chronological training timeline (SFT, MOPD, OAPL) from runs/train/."""
    settings = RefinedMLSettings()
    train_root = settings.resolve(settings.runs_dir) / "train"
    tl = train_root / "timeline.jsonl"
    typer.echo(f"=== Unified Training Timeline ({train_root}) ===")
    if tl.is_file():
        rows = [json.loads(line) for line in tl.read_text(encoding="utf-8").splitlines() if line.strip()]
        typer.echo(
            f"{'UTC':20s} | {'algo':5s} | {'run_id':16s} | {'final':5s} | {'steps':9s} | {'loss':7s} | detail"
        )
        typer.echo("-" * 92)
        for r in rows:
            algo = str(r.get("algo") or "sft")
            det = ""
            if r.get("dom_gap"):
                det = "dom_fkl=" + ",".join(f"{k}:{v:.3f}" for k, v in sorted(r["dom_gap"].items()))
            elif r.get("delta_abs") is not None:
                det = f"delta_abs={r['delta_abs']:.4f}"
            elif r.get("diag_own_other_t07") is not None:
                det = f"own_oth={r['diag_own_other_t07']} CE={r.get('diag_ce')} H={r.get('diag_h')}"
            typer.echo(
                f"{r.get('updated_utc', '-')!s:20s} | {algo:5s} | {r.get('run_id', '-')!s:16s} | "
                f"{'yes' if r.get('has_final_adapter') else 'no':5s} | {r.get('steps', '-')!s:9s} | "
                f"{r.get('last_loss', '-')!s:7s} | {det}"
            )
    else:
        typer.echo(f"(no timeline.jsonl found yet under {train_root})")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
