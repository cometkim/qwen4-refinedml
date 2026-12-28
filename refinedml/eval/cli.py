"""`refinedml-eval`: Engine-neutral OpenAI-API evaluation CLI powered by Typer."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from refinedml.client import student_client, teacher_client
from refinedml.config import REPO_ROOT, RefinedMLSettings, resolve_path

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
EVAL_DATA_DIR = REPO_ROOT / "data" / "eval_suites"

SUITE_INFO: dict[str, tuple[str, str, str]] = {
    "core": (
        "student-api",
        "1,116 tasks",
        "Core 16-language held-out suite (trans, instr, ldoc, multi, batch, general, math, code)",
    ),
    "core-trans": (
        "student-api",
        "254 tasks",
        "Fast core translation & instruction slice (trans 228 + instr 26; ~4m on RTX 5090)",
    ),
    "core-long": (
        "student-api",
        "133 tasks",
        "Fast core long-doc, batch & multi-turn slice (ldoc 10 + batch 48 + multi 75; ~2.5m on RTX 5090)",
    ),
    "core-preserve": (
        "student-api",
        "719 tasks",
        "Core preservation slice (general 120 + math 150 + hmath 343 + hcode 55 + logic 51)",
    ),
    "core-hcode": (
        "student-api",
        "55 tasks",
        "Multilingual hard coding slice from core suite (55 problems; auxiliary coding diagnostic)",
    ),
    "t1-fast": (
        "student-api",
        "profile",
        "Specialist T1 (short translation + transliteration + format) fast screen (~11m): core-trans,translit,euro6,jaclean-pp0,sandglass-a",
    ),
    "t2-fast": (
        "student-api",
        "profile",
        "Specialist T2 (long-doc + structured batch + format) fast screen (~8m): core-long,toolbatch,rpgbatch,cotstress,insttrans-a",
    ),
    "student-fast": (
        "student-api",
        "profile",
        "Fused student fast screen (~22m): agentic,core-trans,core-long,core-hcode,translit,euro6,jaclean-pp0,humaneval",
    ),
    "euro6": ("student-api", "162 tasks", "6 European languages (nl, pl, cs, sv, el, uk) single-turn & multi-turn"),
    "toolbatch": ("student-api", "24 tasks", "Large-batch & multi-tool Write/Read/Bash stress suite"),
    "translit": ("student-api", "48 tasks", "Proper-noun transliteration, trap terms & 20-language SFX/onomatopoeia"),
    "rpgbatch": ("student-api", "12 tasks", "Synthetic RPG-Maker batch localization & control-code fidelity"),
    "cotstress": ("student-api", "6 tasks", "Dense katakana / rare-vocab / TSV CoT hesitation stress suite"),
    "agentic": (
        "student-api",
        "33 tasks",
        "Fast pre-deploy multilingual coding-agent gate (<=32K): non-ASCII paths, Agent batching, dup-Bash escape, medR>=45",
    ),
    "agentic-70k": (
        "student-api",
        "6 tasks",
        "True 65K-72K long-horizon multilingual stress gate (Spark 128GB / >=96K ctx): 35-turn dup-Bash, 66K paths, 70K EOS",
    ),
    "mmlu": ("student-api", "300 tasks", "MMLU 300 letter-only capability check"),
    "humaneval": ("student-api", "164 tasks", "HumanEval pass@1 (effort=high) coding regression check"),
    "swebench": (
        "student-api",
        "50-100 tasks",
        "Optional air-gapped SWE-bench Verified final coding gate (--network none, --swebench-limit 50..100)",
    ),
    "gsm8k": ("student-api", "40+16 tasks", "GSM8K (40) + everyday thinking-length (16) regression check"),
    "pfgen": ("student-api", "50x30", "Japanese pfgen-bench (Preferred Networks official N-gram score)"),
    "jaclean": ("student-api", "300x2", "qwen4-ja-clean 300 JA dev prompts (pp=1.5 & pp=0.0, charmix.py)"),
    "insttrans": ("student-api", "600 tasks", "Index-Translate-bench InstTrans IF (600 subset, effort=off default recipe)"),
    "insttrans-a": ("student-api", "300 tasks", "InstTrans IF interleaved shard 1/2 (race-free parallel)"),
    "insttrans-b": ("student-api", "300 tasks", "InstTrans IF interleaved shard 2/2 (race-free parallel)"),
    "meme": ("student-api", "1,200 tasks", "Index-Translate-bench MEME translation (1,200 slice, effort=off default recipe)"),
    "sandglass": ("student-api", "3,600 tasks", "Index-Translate-bench Sandglass syllable reward (effort=off default recipe)"),
    "sandglass-a": ("student-api", "1,800 tasks", "Sandglass interleaved shard 1/2 (race-free parallel)"),
    "sandglass-b": ("student-api", "1,800 tasks", "Sandglass interleaved shard 2/2 (race-free parallel)"),
    "ibench": ("student-api", "5,400 tasks", "All 3 Index-Translate-bench suites (insttrans + meme + sandglass)"),
    "metricx": ("cpu-only", "264 pairs", "MetricX-24 hybrid-large QE on trans/instr/ldoc (CPU by default)"),
    "metricx-trans": ("cpu-only", "254 pairs", "MetricX-24 hybrid-large QE on trans/instr only (fast T1 score)"),
    "metricx-ldoc": ("cpu-only", "10 pairs", "MetricX-24 hybrid-large QE on ldoc only (fast T2 score, ~10s)"),
    "meme-judge": ("teacher-api", "1,200 tasks", "Gemma-4 Teacher judge scoring on MEME 1,200 predictions"),
    "meme-judge-a": ("teacher-api", "600 tasks", "Gemma-4 Teacher judge shard 1/2 on MEME 1,200 predictions"),
    "meme-judge-b": ("teacher-api", "600 tasks", "Gemma-4 Teacher judge shard 2/2 on MEME 1,200 predictions"),
    "goals": ("cpu-only", "table", "Unified v2 goals scorecard across tags"),
    "paired": ("cpu-only", "mcnemar", "Exact McNemar paired statistical comparison between two tags"),
}

SUITE_PROFILES: dict[str, tuple[str, ...]] = {
    "t1-fast": ("core-trans", "translit", "euro6", "jaclean-pp0", "sandglass-a"),
    "t2-fast": ("core-long", "toolbatch", "rpgbatch", "cotstress", "insttrans-a"),
    "student-fast": ("agentic", "core-trans", "core-long", "core-hcode", "translit", "euro6", "jaclean-pp0", "humaneval"),
}

SCORE_PROFILES: dict[str, tuple[str, ...]] = {
    "t1-fast": ("metricx-trans", "translit", "euro6", "jaclean", "ibench"),
    "t2-fast": ("metricx-ldoc", "toolbatch", "rpgbatch", "cotstress", "ibench"),
    "student-fast": ("agentic", "metricx", "translit", "euro6", "jaclean", "goals"),
}

CORE_KIND_SUBSUITES: dict[str, str] = {
    "core-trans": "trans,instr",
    "core-long": "ldoc,batch,multi",
    "core-preserve": "general,math,hmath,hcode,logic",
}

CORE_AUX_SUBSUITES: dict[str, str] = {
    "core-hcode": "hcode",
}


def expand_suite_list(raw: str, profiles: dict[str, tuple[str, ...]]) -> list[str]:
    """Expand comma-separated suite/profile names in order with deduplication."""
    out: list[str] = []
    seen: set[str] = set()
    for token in (x.strip() for x in raw.split(",") if x.strip()):
        for item in profiles.get(token, (token,)):
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


app = typer.Typer(add_completion=False, help="Engine-neutral OpenAI-API evaluation runner and CPU scorer.")


def _run_script(script_name: str, script_args: list[str], env_extra: dict[str, str] | None = None) -> int:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    repo_root_str = str(REPO_ROOT)
    env["PYTHONPATH"] = repo_root_str + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-u", str(SCRIPTS_DIR / script_name), *script_args], cwd=str(REPO_ROOT), env=env
    ).returncode


@app.command()
def run(
    list_suites: Annotated[
        bool, typer.Option("--list-suites", help="List available evaluation suites and exit.")
    ] = False,
    health: Annotated[
        bool, typer.Option("--health", help="Probe STUDENT_API_BASE and TEACHER_API_BASE health.")
    ] = False,
    suites: Annotated[
        str, typer.Option("--suites", help="Comma-separated suites to run against STUDENT_API_BASE.")
    ] = "",
    score: Annotated[str, typer.Option("--score", help="Comma-separated suites to score on CPU.")] = "",
    tag: Annotated[str, typer.Option("--tag", help="Model tag when generating runs.")] = "refinedml",
    tags: Annotated[str, typer.Option("--tags", help="Comma-separated tags when scoring (e.g. stock,refinedml).")] = "",
    workers: Annotated[int, typer.Option("--workers", min=1, help="Concurrent HTTP requests.")] = 6,
    seed: Annotated[int, typer.Option("--seed", help="Base sampling seed.")] = 0,
    student_api: Annotated[str | None, typer.Option("--student-api", help="Override STUDENT_API_BASE.")] = None,
    student_model: Annotated[str | None, typer.Option("--student-model", help="Override STUDENT_MODEL.")] = None,
    teacher_api: Annotated[str | None, typer.Option("--teacher-api", help="Override TEACHER_API_BASE.")] = None,
    teacher_model: Annotated[str | None, typer.Option("--teacher-model", help="Override TEACHER_MODEL.")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Override EVAL_OUTPUT_DIR.")] = None,
    min_pass_rate: Annotated[
        float,
        typer.Option("--min-pass-rate", min=0.0, max=1.0, help="Optional stop-loss gate threshold for agentic suite (0.0 disables)."),
    ] = 0.0,
    swebench_limit: Annotated[
        int,
        typer.Option(
            "--swebench-limit",
            min=1,
            max=100,
            help="SWE-bench Verified task count (50-100 recommended; <=50 runs hard50, >50 extends with verified100).",
        ),
    ] = 50,
) -> None:
    """Run held-out suites against OpenAI-compatible STUDENT_API_BASE or compute CPU scorecards."""
    if list_suites:
        typer.echo(f"{'suite':12s} | {'requires':12s} | {'size':11s} | description")
        typer.echo("-" * 96)
        for name, (req, sz, desc) in SUITE_INFO.items():
            typer.echo(f"{name:12s} | {req:12s} | {sz:11s} | {desc}")
        return

    settings = RefinedMLSettings()
    env_extra: dict[str, str] = {}
    api_list: list[str] = []
    if student_api:
        api_list = [u.strip() for u in student_api.split(",") if u.strip()]
        env_extra["STUDENT_API_BASE"] = api_list[0]
        if len(api_list) > 1:
            env_extra["STUDENT_URLS"] = ",".join(api_list)
    if student_model:
        env_extra["STUDENT_MODEL"] = student_model
    if teacher_api:
        env_extra["TEACHER_API_BASE"] = teacher_api
    if teacher_model:
        env_extra["TEACHER_MODEL"] = teacher_model
    resolved_out = resolve_path(out_dir) if out_dir else settings.resolve(settings.eval_output_dir)
    resolved_out.mkdir(parents=True, exist_ok=True)
    env_extra["EVAL_OUTPUT_DIR"] = str(resolved_out)

    if health:
        sc = student_client(api_base=student_api, model=student_model)
        tc = teacher_client()
        s_ok, s_info = sc.health()
        t_ok, t_info = tc.health()
        typer.echo(
            f"STUDENT ({sc.endpoint.api_base}, model={sc.endpoint.model}): {'OK' if s_ok else 'DOWN'} | {s_info}"
        )
        typer.echo(
            f"TEACHER ({tc.endpoint.api_base}, model={tc.endpoint.model}): {'OK' if t_ok else 'DOWN'} | {t_info}"
        )
        raise typer.Exit(code=0 if s_ok else 1)

    if not suites and not score:
        typer.echo("Pass --list-suites, --health, --suites ..., or --score .... Use --help for details.")
        raise typer.Exit(code=0)

    rc = 0
    if suites:
        check_apis = api_list or [student_api]
        sc = student_client(api_base=check_apis[0], model=student_model)
        for ep_url in check_apis:
            ep_c = student_client(api_base=ep_url, model=student_model)
            ok, info = ep_c.health()
            if not ok:
                typer.echo(f"[eval] Student API is not reachable at {ep_c.endpoint.api_base}: {info}", err=True)
                typer.echo(
                    "[eval] Start an inference server first (see `engines/README.md`) or set STUDENT_API_BASE.", err=True
                )
                raise typer.Exit(code=1)
        for suite in expand_suite_list(suites, SUITE_PROFILES):
            t0 = time.time()
            typer.echo(f"\n=== [eval] START {suite} (tag={tag}, workers={workers}, api={sc.endpoint.api_base}) ===")
            all_core_subsuites = {**CORE_KIND_SUBSUITES, **CORE_AUX_SUBSUITES}
            if suite == "core" or suite in all_core_subsuites:
                draft_args = [
                    str(EVAL_DATA_DIR / "tasks_eval.jsonl"),
                    str(resolved_out / "runs.jsonl"),
                    "--tag",
                    tag,
                    "--split",
                    "eval",
                    "--workers",
                    str(workers),
                    "--seed-base",
                    str(seed),
                ]
                if suite in all_core_subsuites:
                    draft_args += ["--kinds", all_core_subsuites[suite]]
                rc |= _run_script("p4_draft.py", draft_args, env_extra)
            elif suite == "euro6":
                rc |= _run_script(
                    "p4_draft.py",
                    [
                        str(EVAL_DATA_DIR / "tasks_euro6_eval.jsonl"),
                        str(resolved_out / "runs_euro6.jsonl"),
                        "--tag",
                        tag,
                        "--split",
                        "eval",
                        "--workers",
                        str(workers),
                        "--seed-base",
                        str(seed),
                    ],
                    env_extra,
                )
            elif suite == "toolbatch":
                rc |= _run_script("p4_toolbatch_eval.py", ["--run", tag, "--workers", str(workers)], env_extra)
            elif suite == "translit":
                rc |= _run_script(
                    "p4_translit_eval.py",
                    [
                        "--run",
                        tag,
                        "--workers",
                        str(workers),
                        "--tasks",
                        str(EVAL_DATA_DIR / "tasks_translit_eval.jsonl"),
                        "--runs",
                        str(resolved_out / "runs_translit.jsonl"),
                    ],
                    env_extra,
                )
            elif suite == "rpgbatch":
                rc |= _run_script("p4_rpgbatch_eval.py", ["--run", tag, "--workers", str(workers)], env_extra)
            elif suite == "cotstress":
                rc |= _run_script("p4_cotstress_eval.py", ["--run", tag, "--workers", str(workers)], env_extra)
            elif suite == "agentic":
                ag_args = ["--run", tag, "--workers", str(workers)]
                if min_pass_rate > 0.0:
                    ag_args += ["--min-pass-rate", str(min_pass_rate)]
                rc |= _run_script("p4_agentic_eval.py", ag_args, env_extra)
            elif suite == "agentic-70k":
                rc |= _run_script(
                    "p4_agentic_eval.py", ["--suite", "70k", "--run", tag, "--workers", str(min(workers, 2))], env_extra
                )
            elif suite == "mmlu":
                rc |= _run_script("mmlu2.py", [tag, "--workers", str(workers)], env_extra)
            elif suite == "humaneval":
                rc |= _run_script("humaneval.py", [tag, "--workers", str(workers)], env_extra)
            elif suite == "swebench":
                rc |= _run_script(
                    "swebench_eval.py",
                    ["--run", tag, "--workers", str(min(workers, 8)), "--limit", str(swebench_limit)],
                    env_extra,
                )
            elif suite == "gsm8k":
                rc |= _run_script("gsm8k.py", [tag, "--workers", str(workers)], env_extra)
            elif suite == "pfgen":
                rc |= _run_script("p4_pfgen_eval.py", ["--run", tag, "--pfgen", "--workers", str(workers)], env_extra)
            elif suite == "pfgen-a":
                rc |= _run_script(
                    "p4_pfgen_eval.py",
                    ["--run", tag, "--pfgen", "--trial-start", "1", "--trial-end", "15", "--workers", str(workers)],
                    env_extra,
                )
            elif suite == "pfgen-b":
                rc |= _run_script(
                    "p4_pfgen_eval.py",
                    ["--run", tag, "--pfgen", "--trial-start", "16", "--trial-end", "30", "--workers", str(workers)],
                    env_extra,
                )
            elif suite == "jaclean":
                rc |= _run_script(
                    "p4_pfgen_eval.py", ["--run", tag, "--jaclean-dev", "--workers", str(workers)], env_extra
                )
            elif suite == "jaclean-pp15":
                rc |= _run_script(
                    "p4_pfgen_eval.py",
                    ["--run", tag, "--jaclean-dev", "--jaclean-config", "pp15", "--workers", str(workers)],
                    env_extra,
                )
            elif suite == "jaclean-pp0":
                rc |= _run_script(
                    "p4_pfgen_eval.py",
                    ["--run", tag, "--jaclean-dev", "--jaclean-config", "pp0", "--workers", str(workers)],
                    env_extra,
                )
            elif suite in ("insttrans", "insttrans-a", "insttrans-b", "meme", "sandglass", "sandglass-a", "sandglass-b", "ibench"):
                ib_root = resolved_out.parent / "ibench"
                shard_map = {
                    "insttrans-a": ("insttrans", "1/2"),
                    "insttrans-b": ("insttrans", "2/2"),
                    "sandglass-a": ("sandglass", "1/2"),
                    "sandglass-b": ("sandglass", "2/2"),
                }
                if suite in shard_map:
                    sb, sh = shard_map[suite]
                    sub_items = [(sb, sh)]
                elif suite == "ibench":
                    sub_items = [("insttrans", ""), ("meme", ""), ("sandglass", "")]
                else:
                    sub_items = [(suite, "")]
                for sb, sh in sub_items:
                    ib_args = [sb, tag, "--effort", "off", "--recipe", "default", "--workers", str(workers)]
                    if sb == "insttrans":
                        sub_in = ib_root / "insttrans" / "inputs.sub.jsonl"
                        if sub_in.is_file():
                            ib_args += ["--inputs", str(sub_in)]
                    elif sb == "meme":
                        ib_args += ["--limit", "1200"]
                    if sh:
                        ib_args += ["--shard", sh]
                    rc |= _run_script("ib_predict.py", ib_args, env_extra)
            else:
                typer.echo(f"[eval] Unknown suite: {suite}", err=True)
                rc = 1
            typer.echo(f"=== [eval] DONE {suite} in {(time.time() - t0) / 60:.1f} min ===")

    if score:
        tag_list = tags or tag
        for s in expand_suite_list(score, SCORE_PROFILES):
            if s == "goals":
                rc |= _run_script("p4_goals_table.py", ["--tags", tag_list], env_extra)
            elif s == "euro6":
                rc |= _run_script(
                    "p4_euro6_eval.py",
                    [
                        "--tags",
                        tag_list,
                        "--tasks",
                        str(EVAL_DATA_DIR / "tasks_euro6_eval.jsonl"),
                        "--runs",
                        str(resolved_out / "runs_euro6.jsonl"),
                    ],
                    env_extra,
                )
            elif s == "toolbatch":
                rc |= _run_script("p4_toolbatch_eval.py", ["--score", tag_list], env_extra)
            elif s == "translit":
                rc |= _run_script(
                    "p4_translit_eval.py",
                    [
                        "--score",
                        tag_list,
                        "--tasks",
                        str(EVAL_DATA_DIR / "tasks_translit_eval.jsonl"),
                        "--runs",
                        str(resolved_out / "runs_translit.jsonl"),
                    ],
                    env_extra,
                )
            elif s == "rpgbatch":
                rc |= _run_script("p4_rpgbatch_eval.py", ["--score", tag_list], env_extra)
            elif s == "cotstress":
                rc |= _run_script("p4_cotstress_eval.py", ["--score", tag_list], env_extra)
            elif s == "agentic":
                rc |= _run_script("p4_agentic_eval.py", ["--score", tag_list], env_extra)
            elif s == "agentic-70k":
                rc |= _run_script("p4_agentic_eval.py", ["--suite", "70k", "--score", tag_list], env_extra)
            elif s == "swebench":
                rc |= _run_script("swebench_eval.py", ["--score", tag_list, "--limit", str(swebench_limit)], env_extra)
            elif s in ("pfgen", "jaclean"):
                rc |= _run_script("p4_pfgen_eval.py", ["--score", tag_list], env_extra)
            elif s == "ibench":
                rc |= _run_script("p4_ibench_score.py", ["--score", tag_list], env_extra)
            elif s in ("meme-judge", "meme-judge-a", "meme-judge-b"):
                mj_args = ["--judge-meme", tag_list, "--workers", str(workers)]
                if s == "meme-judge-a":
                    mj_args += ["--shard", "1/2"]
                elif s == "meme-judge-b":
                    mj_args += ["--shard", "2/2"]
                rc |= _run_script("p4_ibench_score.py", mj_args, env_extra)
            elif s in ("metricx", "metricx-trans", "metricx-ldoc"):
                t_args = [t.strip() for t in tag_list.split(",") if t.strip()]
                qe_args = [",".join(t_args), "--device", "cpu"]
                if s == "metricx-trans":
                    qe_args += ["--kinds", "trans,instr"]
                elif s == "metricx-ldoc":
                    qe_args += ["--kinds", "ldoc"]
                rc |= _run_script("p4_qe.py", qe_args, env_extra)
            elif s == "paired":
                pair = [t.strip() for t in tag_list.split(",") if t.strip()]
                if len(pair) != 2:
                    typer.echo("[eval] `paired` requires exactly 2 tags in --tags A,B", err=True)
                    rc = 1
                else:
                    rc |= _run_script("p4_paired.py", pair, env_extra)
            else:
                typer.echo(f"[eval] Unknown score suite: {s}", err=True)
                rc = 1
        if rc == 0:
            for tname in [x.strip() for x in tag_list.split(",") if x.strip()]:
                if tname != "stock":
                    marker = resolved_out / f"scorecard-{tname}.done"
                    with contextlib.suppress(OSError):
                        marker.write_text(f"scored={score}\ntags={tag_list}\n", encoding="utf-8")

    raise typer.Exit(code=rc)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
