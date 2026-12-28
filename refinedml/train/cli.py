"""`refinedml-train`: Typer + Pydantic preflight-gated 3-stage LoRA training launcher."""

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

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_lora.py"

app = typer.Typer(add_completion=False, help="Preflight-gated Qwen4-RefinedML LoRA trainer.")


class TrainStage(StrEnum):
    plan = "plan"
    dry = "dry"
    smoke = "smoke"
    train = "train"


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
    if hp.router_lora_rank > 0:
        args += [
            "--router-lora-rank",
            str(hp.router_lora_rank),
            "--router-lora-alpha",
            str(hp.router_lora_alpha),
            "--router-lr-mult",
            str(hp.router_lr_mult),
        ]
        if hp.router_lora_layers:
            args += ["--router-lora-layers", hp.router_lora_layers]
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
    if hp.static_edit:
        args += ["--static-edit", str(resolve_path(hp.static_edit))]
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
    hp: TrainHyperparams,
    resume_dir: Path | None,
) -> None:
    """Append or update `runs/train/timeline.jsonl` with host-agnostic run metadata."""
    tl_path = train_root / "timeline.jsonl"
    entry: dict[str, Any] = {
        "run_id": run_id,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "has_final_adapter": (out_dir / "final" / "adapter_model.safetensors").is_file(),
        "parent": str(resume_dir) if resume_dir else None,
        "hinge": {
            "ans_scr": hp.script_ban_answer if hp.script_ban_answer is not None else hp.script_ban,
            "cot_scr": hp.script_ban,
            "ans_en": hp.script_ban_english_answer
            if hp.script_ban_english_answer is not None
            else hp.script_ban_english,
            "cot_en": hp.script_ban_english,
            "exempt_tool_calls": hp.exempt_tool_calls,
        },
        "lora": {
            "rank": hp.rank,
            "alpha": hp.alpha,
            "rslora": hp.rslora,
            "no_lm_head": hp.no_lm_head,
            "kl_anchor": hp.kl_anchor,
            "kl_mode": hp.kl_mode,
        },
    }
    log_jsonl = out_dir / "log.jsonl"
    if log_jsonl.is_file():
        step_rows = [json.loads(ln) for ln in log_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if step_rows:
            last = step_rows[-1]
            if "step" in last and ("of" in last or "total_steps" in last):
                entry["steps"] = f"{last['step']}/{last.get('of', last.get('total_steps'))}"
            if "loss" in last:
                entry["last_loss"] = round(float(last["loss"]), 4)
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


@app.command()
def train(
    config: Annotated[
        Path | None, typer.Option("--config", help="TOML training recipe (or set REFINEDML_TRAIN_CONFIG).")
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
    history: Annotated[
        bool,
        typer.Option("--history", help="Display unified chronological training timeline from runs/train/ and exit."),
    ] = False,
    gpu: Annotated[int, typer.Option("--gpu", min=0, help="CUDA GPU index.")] = 0,
) -> None:
    """Run preflight checks and 3-stage LoRA refinement (dry -> smoke -> train -> eval-diag)."""
    settings = RefinedMLSettings()
    if history:
        train_root = settings.resolve(settings.runs_dir) / "train"
        tl = train_root / "timeline.jsonl"
        typer.echo(f"=== Unified Training Timeline ({train_root}) ===")
        if tl.is_file():
            rows = [json.loads(line) for line in tl.read_text(encoding="utf-8").splitlines() if line.strip()]
            typer.echo(
                f"{'UTC':20s} | {'run_id':16s} | {'final':5s} | {'steps':9s} | {'own_oth':7s} | {'CE':6s} | {'H':5s}"
            )
            typer.echo("-" * 82)
            for r in rows:
                typer.echo(
                    f"{r.get('updated_utc', '-')!s:20s} | {r.get('run_id', '-')!s:16s} | "
                    f"{'yes' if r.get('has_final_adapter') else 'no':5s} | {r.get('steps', '-')!s:9s} | "
                    f"{r.get('diag_own_other_t07', '-')!s:7s} | {r.get('diag_ce', '-')!s:6s} | {r.get('diag_h', '-')!s:5s}"
                )
        else:
            typer.echo(f"(no timeline.jsonl found yet under {train_root})")
        raise typer.Exit(code=0)

    cfg_path = config or settings.train_config
    if cfg_path is None:
        raise typer.BadParameter("Pass --config <path> (or set REFINEDML_TRAIN_CONFIG).", param_hint="--config")
    cfg: TrainRecipeConfig = load_typed_toml(cfg_path, TrainRecipeConfig)

    effective_run = run_name or cfg.run.name
    weights_dir = resolve_path(weights or settings.base_model_dir or cfg.paths.weights)
    train_path = resolve_path(train_jsonl or cfg.paths.train_jsonl)
    runs_root = resolve_path(settings.runs_dir or cfg.paths.runs_dir)
    out_dir = runs_root / "train" / effective_run
    resume_raw = resume or (Path(cfg.paths.resume_adapter) if cfg.paths.resume_adapter else None)
    resume_dir = resolve_path(resume_raw) if resume_raw else None
    val_paths = [resolve_path(p) for p in cfg.paths.eval_vals]
    primary_val = val_paths[0] if val_paths else None

    if not train_path.is_file():
        typer.echo(
            f"[train] Missing training JSONL: {train_path}. "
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
        typer.echo("[train] Aborting due to preflight FAIL items. Pass --force to override.", err=True)
        raise typer.Exit(code=1)
    if (out_dir / "final" / "adapter_model.safetensors").is_file():
        typer.echo(f"[train] Refusing to overwrite existing checkpoint: {out_dir / 'final'}", err=True)
        raise typer.Exit(code=1)

    py_bin = settings.train_python or sys.executable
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
            typer.echo(f"[train] Post-train eval-diag failed with exit code {eval_rc} (see {out_dir / 'eval-diag.log'}).", err=True)
            raise typer.Exit(code=eval_rc)

    _upsert_timeline(runs_root / "train", effective_run, out_dir, cfg.train, resume_dir)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
