"""`refinedml-teacher`: Pure OpenAI-API Teacher CLI (Gemma-4 review, judging, Teacher's Eye spans)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from refinedml.client import student_client, teacher_client
from refinedml.config import REPO_ROOT, RefinedMLSettings, resolve_path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "eval" / "scripts"

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Engine-neutral Teacher API workflows (OpenAI-compatible endpoint only).",
)


def _build_env(
    teacher_api: str | None, teacher_model: str | None, student_api: str | None, out_dir: Path | None
) -> tuple[dict[str, str], Path]:
    settings = RefinedMLSettings()
    env_extra: dict[str, str] = {}
    if teacher_api:
        env_extra["TEACHER_API_BASE"] = teacher_api
    if teacher_model:
        env_extra["TEACHER_MODEL"] = teacher_model
    if student_api:
        env_extra["STUDENT_API_BASE"] = student_api
    resolved_out = resolve_path(out_dir) if out_dir else settings.resolve(settings.eval_output_dir)
    resolved_out.mkdir(parents=True, exist_ok=True)
    env_extra["EVAL_OUTPUT_DIR"] = str(resolved_out)
    return env_extra, resolved_out


def _run_script(script_name: str, script_args: list[str], env_extra: dict[str, str]) -> int:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    repo_root_str = str(REPO_ROOT)
    env["PYTHONPATH"] = repo_root_str + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-u", str(SCRIPTS_DIR / script_name), *script_args], cwd=str(REPO_ROOT), env=env
    ).returncode


def _require_teacher(teacher_api: str | None, teacher_model: str | None) -> None:
    tc = teacher_client(api_base=teacher_api, model=teacher_model)
    ok, info = tc.health()
    if not ok:
        typer.echo(f"[teacher] Teacher API unreachable ({tc.endpoint.api_base}): {info}", err=True)
        typer.echo(
            "[teacher] Start a teacher server independently (e.g. `engines/basalt/serve_basalt.py` or vLLM) or set TEACHER_API_BASE.",
            err=True,
        )
        raise typer.Exit(code=1)


@app.command()
def health(
    teacher_api: Annotated[str | None, typer.Option("--teacher-api", help="Override TEACHER_API_BASE.")] = None,
    teacher_model: Annotated[str | None, typer.Option("--teacher-model", help="Override TEACHER_MODEL.")] = None,
) -> None:
    """Probe TEACHER_API_BASE readiness."""
    tc = teacher_client(api_base=teacher_api, model=teacher_model)
    ok, info = tc.health()
    typer.echo(f"TEACHER ({tc.endpoint.api_base}, model={tc.endpoint.model}): {'OK' if ok else 'DOWN'} | {info}")
    raise typer.Exit(code=0 if ok else 1)


@app.command()
def draft(
    tasks: Annotated[Path, typer.Option("--tasks", help="Input tasks JSONL.")],
    out: Annotated[Path, typer.Option("--out", help="Output drafts JSONL.")],
    tag: Annotated[str, typer.Option("--tag", help="Student tag.")] = "student",
    workers: Annotated[int, typer.Option("--workers", min=1)] = 6,
    student_api: Annotated[str | None, typer.Option("--student-api")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir")] = None,
) -> None:
    """Collect on-policy student drafts from STUDENT_API_BASE."""
    env_extra, _ = _build_env(None, None, student_api, out_dir)
    sc = student_client(api_base=student_api)
    ok, info = sc.health()
    if not ok:
        typer.echo(f"[teacher] Student API unreachable ({sc.endpoint.api_base}): {info}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(
        code=_run_script("p4_draft.py", [str(tasks), str(out), "--tag", tag, "--workers", str(workers)], env_extra)
    )


@app.command()
def review(
    tasks: Annotated[Path, typer.Option("--tasks", help="Input tasks JSONL.")],
    drafts: Annotated[Path, typer.Option("--drafts", help="Student drafts JSONL.")],
    out: Annotated[Path, typer.Option("--out", help="Teacher reviews JSONL.")],
    workers: Annotated[int, typer.Option("--workers", min=1)] = 4,
    teacher_api: Annotated[str | None, typer.Option("--teacher-api")] = None,
    teacher_model: Annotated[str | None, typer.Option("--teacher-model")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir")] = None,
) -> None:
    """Run Teacher-Guided On-Policy Review via TEACHER_API_BASE."""
    env_extra, _ = _build_env(teacher_api, teacher_model, None, out_dir)
    _require_teacher(teacher_api, teacher_model)
    raise typer.Exit(
        code=_run_script("p4_review.py", [str(tasks), str(drafts), str(out), "--workers", str(workers)], env_extra)
    )


@app.command()
def judge(
    tags: Annotated[str, typer.Option("--tags", help="Comma-separated tags to judge.")],
    runs: Annotated[
        Path | None, typer.Option("--runs", help="Runs JSONL (default: <EVAL_OUTPUT_DIR>/runs.jsonl).")
    ] = None,
    kinds: Annotated[str, typer.Option("--kinds")] = "instr,general",
    workers: Annotated[int, typer.Option("--workers", min=1)] = 4,
    teacher_api: Annotated[str | None, typer.Option("--teacher-api")] = None,
    teacher_model: Annotated[str | None, typer.Option("--teacher-model")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir")] = None,
) -> None:
    """Score instruction & everyday answers (0-5) via TEACHER_API_BASE."""
    env_extra, resolved_out = _build_env(teacher_api, teacher_model, None, out_dir)
    _require_teacher(teacher_api, teacher_model)
    runs_path = str(runs or (resolved_out / "runs.jsonl"))
    raise typer.Exit(
        code=_run_script(
            "p4_judge.py", [runs_path, "--tags", tags, "--kinds", kinds, "--workers", str(workers)], env_extra
        )
    )


@app.command()
def spans(
    tags: Annotated[str, typer.Option("--tags", help="Comma-separated tags to audit.")],
    limit: Annotated[int, typer.Option("--limit", min=1, help="Max prose answers per tag.")] = 300,
    workers: Annotated[int, typer.Option("--workers", min=1)] = 4,
    teacher_api: Annotated[str | None, typer.Option("--teacher-api")] = None,
    teacher_model: Annotated[str | None, typer.Option("--teacher-model")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir")] = None,
) -> None:
    """Run Teacher's Eye span-level fault auditing via TEACHER_API_BASE."""
    env_extra, _ = _build_env(teacher_api, teacher_model, None, out_dir)
    _require_teacher(teacher_api, teacher_model)
    raise typer.Exit(
        code=_run_script("p4_teacher_spans.py", [tags, "--limit", str(limit), "--workers", str(workers)], env_extra)
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
