"""Lossless cross-host collection of tag/run-scoped evaluation & gate artifacts.

Remote SSH nodes (e.g. DGX Spark) write evaluation output to their own `runs/` tree.  The
scheduler/scorecard runs on the controller host (RTX 5090), so those files must be brought back
without clobbering the large cumulative local ledgers (`runs.jsonl` currently holds 280+ MB of
historical tag rows).

Rules:
  * Shared ledgers ``runs/eval/runs*.jsonl`` are **merged**, never overwritten: only rows whose
    ``"tag"`` equals the requested tag are pulled from the peer, and new rows are appended only
    when their ``(tag, id)`` key is not already present locally. Historical tags stay untouched.
  * Tag-isolated artifacts (pfgen shards, jaclean_dev, ibench predictions/runs, records JSONs,
    the requested run's loop diagnostic) are copied by relative path into the local ``runs/`` tree.
  * All remote access uses the scheduler's native Windows OpenSSH resolution.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.dashboard import resolve_node_transport, resolve_scp_bin, resolve_ssh_bin
from refinedml.proctree import run_capture

_MANIFEST_TEMPLATE = r'''
import glob, json, os
workdir = os.path.expanduser(__WORKDIR__)
os.chdir(workdir)
tag = __TAG__
run_name = __RUN__
repo = os.getcwd()
data_root = None
envf = os.path.join(repo, ".env")
if os.path.isfile(envf):
    for line in open(envf, encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("REFINEDML_DATA_DIR="):
            data_root = s.split("=", 1)[1].strip().strip('"').strip("'")
if data_root:
    data_root = os.path.expanduser(data_root)
    if not os.path.isabs(data_root):
        data_root = os.path.abspath(os.path.join(repo, data_root))
    runs_dir = os.path.join(data_root, "runs")
else:
    runs_dir = os.path.join(repo, "runs")
out = {"runs_dir": runs_dir, "shared": [], "judge_shared": False, "files": []}
if os.path.isdir(runs_dir):
    eval_dir = os.path.join(runs_dir, "eval")
    if os.path.isdir(eval_dir):
        for p in sorted(glob.glob(os.path.join(eval_dir, "runs*.jsonl"))):
            if os.path.isfile(p):
                out["shared"].append(os.path.basename(p))
        if os.path.isfile(os.path.join(eval_dir, "spans.jsonl")):
            out["shared"].append("spans.jsonl")
        if os.path.isfile(os.path.join(eval_dir, "judge.json")):
            out["judge_shared"] = True
    patterns = [
        "ext/pfgen-bench/result/p4-" + tag + "/**/*",
        "eval/jaclean_dev/" + tag + "/**/*",
        "ibench/*/pred." + tag + "*.jsonl*",
        "ibench/*/runs." + tag + "*.jsonl*",
        "ibench/*/eval." + tag + "-nd/**/*",
        "ibench/meme/judge." + tag + "-nd/**/*",
        "records/*-" + tag + ".json",
    ]
    if run_name:
        patterns.append("train/" + run_name + "/loop-diag-64k.json")
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(runs_dir, pat), recursive=True)):
            if os.path.isfile(p):
                rel = os.path.relpath(p, runs_dir).replace(os.sep, "/")
                if rel not in out["files"]:
                    out["files"].append(rel)
print(json.dumps(out))
'''

_FILTER_TEMPLATE = r'''
import json, sys
path = __PATH__
tag = __TAG__
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
with open(path, "rb") as fh:
    for raw in fh:
        s = raw.decode("utf-8", errors="replace").strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except Exception:
            continue
        if row.get("tag") == tag:
            sys.stdout.write(s + "\n")
'''


_FILTER_JUDGE_TEMPLATE = r'''
import json, sys
path = __PATH__
tag = __TAG__
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
with open(path, "rb") as fh:
    for raw in fh:
        s = raw.decode("utf-8", errors="replace").strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except Exception:
            continue
        scores = row.get("scores")
        if isinstance(scores, dict) and tag in scores:
            sys.stdout.write(s + "\n")
'''

_REMOTE_MERGE_TAGGED_TEMPLATE = r'''
import json, os
target_path = __TARGET__
incoming_path = __INCOMING__
tags = set(__TAGS__)
seen = set()
if os.path.isfile(target_path):
    with open(target_path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
            except Exception:
                continue
            t = r.get("tag")
            if t in tags and r.get("id") is not None:
                seen.add((str(t), str(r.get("id"))))
add = []
dup = 0
with open(incoming_path, encoding="utf-8", errors="replace") as fh:
    for ln in fh:
        s = ln.strip()
        if not s:
            continue
        try:
            r = json.loads(s)
        except Exception:
            continue
        t = r.get("tag")
        if t not in tags:
            continue
        ident = r.get("id")
        if ident is not None:
            k = (str(t), str(ident))
            if k in seen:
                dup += 1
                continue
            seen.add(k)
        add.append(s)
if add:
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    need_nl = False
    if os.path.isfile(target_path) and os.path.getsize(target_path) > 0:
        with open(target_path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            need_nl = fh.read(1) != b"\n"
    with open(target_path, "a", encoding="utf-8", newline="\n") as fh:
        if need_nl:
            fh.write("\n")
        for s in add:
            fh.write(s + "\n")
try:
    os.remove(incoming_path)
except OSError:
    pass
print(json.dumps({"added": len(add), "duplicates": dup}))
'''


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def _remote_cmd(script: str) -> str:
    return f"echo {_b64(script)} | base64 -d | python3 -"


def _manifest_script(tag: str, run_name: str, workdir: str) -> str:
    return (
        _MANIFEST_TEMPLATE.replace("__WORKDIR__", json.dumps(workdir))
        .replace("__TAG__", json.dumps(tag))
        .replace("__RUN__", json.dumps(run_name))
    )


def _filter_script(path: str, tag: str) -> str:
    return _FILTER_TEMPLATE.replace("__PATH__", json.dumps(path)).replace("__TAG__", json.dumps(tag))


def _filter_judge_script(path: str, tag: str) -> str:
    return _FILTER_JUDGE_TEMPLATE.replace("__PATH__", json.dumps(path)).replace("__TAG__", json.dumps(tag))


def _remote_merge_tagged_script(target_path: str, incoming_path: str, tags: list[str] | str) -> str:
    tag_list = [tags] if isinstance(tags, str) else list(tags)
    return (
        _REMOTE_MERGE_TAGGED_TEMPLATE.replace("__TARGET__", json.dumps(target_path))
        .replace("__INCOMING__", json.dumps(incoming_path))
        .replace("__TAGS__", json.dumps(tag_list))
    )


def _ssh_capture(ssh_bin: str, host: str, script: str, timeout_s: int = 300, attempts: int = 2) -> str:
    cmd = [ssh_bin, "-o", "BatchMode=yes", host, _remote_cmd(script)]
    for attempt in range(attempts):
        try:
            # Never the bare `subprocess.run`: its post-timeout drain waits forever on the orphaned
            # ProxyCommand helper (the 08:51 stall of the r2a evaluation DAG, see HANDOFF).
            proc = run_capture(cmd, timeout_s=timeout_s)
        except subprocess.TimeoutExpired as exc:
            # A connection that stalls after login is retried once over a fresh helper.
            if attempt + 1 >= attempts:
                raise RuntimeError(f"ssh {host} timed out after {timeout_s}s ({exc.stderr!r})") from exc
            time.sleep(1.0)
            continue
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(f"ssh {host} failed (rc={proc.returncode}): {err}")
        return proc.stdout.decode("utf-8", errors="replace")
    raise AssertionError("unreachable")


def merge_tagged_jsonl(
    local_path: Path,
    tag: str,
    incoming_lines: list[str],
    *,
    key_fields: tuple[str, ...] = ("id",),
) -> dict[str, int]:
    """Append only new ``(tag, *key_fields)`` rows for ``tag``; leave every existing line untouched.

    Returns counts of added rows and skipped duplicate rows.  Non-matching or malformed remote lines
    are ignored defensively; this helper never rewrites the existing cumulative ledger.
    """
    local_path = Path(local_path)

    def _row_key(row: dict[str, Any]) -> tuple[str, ...] | None:
        if row.get("id") is None:
            return None
        return tuple(str(row.get(f, "")) for f in key_fields)

    seen: set[tuple[str, ...]] = set()
    if local_path.is_file():
        with local_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                if row.get("tag") == tag:
                    rk = _row_key(row)
                    if rk is not None:
                        seen.add(rk)
    new_lines: list[str] = []
    duplicates = 0
    for raw in incoming_lines:
        s = raw.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except ValueError:
            continue
        if row.get("tag") != tag:
            continue
        rk = _row_key(row)
        if rk is not None:
            if rk in seen:
                duplicates += 1
                continue
            seen.add(rk)
        new_lines.append(s)
    if new_lines:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if local_path.is_file() and local_path.stat().st_size > 0:
            with local_path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                needs_newline = fh.read(1) != b"\n"
        with local_path.open("a", encoding="utf-8", newline="\n") as fh:
            if needs_newline:
                fh.write("\n")
            for s in new_lines:
                fh.write(s + "\n")
    return {"added": len(new_lines), "duplicates": duplicates}


def merge_judge_json(local_path: Path, tag: str, incoming_lines: list[str]) -> dict[str, int]:
    """Losslessly append new ``judge.json`` JSONL rows containing ``scores[tag]`` (deduped by ``(id, tag)``)."""
    local_path = Path(local_path)
    seen: set[str] = set()
    if local_path.is_file():
        with local_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                scores = row.get("scores")
                if isinstance(scores, dict) and tag in scores and row.get("id") is not None:
                    seen.add(str(row["id"]))
    new_lines: list[str] = []
    duplicates = 0
    for raw in incoming_lines:
        s = raw.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except ValueError:
            continue
        scores = row.get("scores")
        if not isinstance(scores, dict) or tag not in scores or row.get("id") is None:
            continue
        ident = str(row["id"])
        if ident in seen:
            duplicates += 1
            continue
        seen.add(ident)
        new_lines.append(json.dumps({"id": row["id"], "kind": row.get("kind", ""), "scores": {tag: scores[tag]}}, ensure_ascii=False))
    if new_lines:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if local_path.is_file() and local_path.stat().st_size > 0:
            with local_path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                needs_newline = fh.read(1) != b"\n"
        with local_path.open("a", encoding="utf-8", newline="\n") as fh:
            if needs_newline:
                fh.write("\n")
            for s in new_lines:
                fh.write(s + "\n")
    return {"added": len(new_lines), "duplicates": duplicates}


def _manifest_for_node(node: Any, host: str, tag: str, run_name: str, ssh_bin: str) -> dict[str, Any]:
    workdir = node.remote_workdir or "."
    out = _ssh_capture(ssh_bin, host, _manifest_script(tag, run_name, workdir), timeout_s=120)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        return {
            "runs_dir": str(data.get("runs_dir") or ""),
            "shared": list(data.get("shared") or []),
            "judge_shared": bool(data.get("judge_shared")),
            "files": list(data.get("files") or []),
        }
    raise RuntimeError(f"sync-results: no JSON manifest returned by {host}: {out[-300:]!r}")


def sync_results_from_remote(
    cfg: Any,
    *,
    tag: str,
    run_name: str = "",
    dry_run: bool = False,
    emit: Any = None,
) -> dict[str, Any]:
    """Collect tag/run-scoped remote artifacts from every enabled SSH node into the local runs tree."""
    say = emit or (lambda msg: print(msg, flush=True))
    local_runs = Path(resolve_path("runs"))
    ssh_bin = resolve_ssh_bin()
    scp_bin = resolve_scp_bin()
    summary: dict[str, Any] = {
        "tag": tag,
        "run_name": run_name,
        "rows_added": 0,
        "shared_files": 0,
        "files_copied": 0,
        "nodes": [],
    }
    for node in cfg.nodes:
        if not getattr(node, "enabled", False):
            continue
        mode, detail, _ = resolve_node_transport(node)
        if mode != "ssh":
            continue
        host = detail
        manifest = _manifest_for_node(node, host, tag, run_name, ssh_bin)
        node_summary = {
            "node_id": node.id,
            "host": host,
            "shared": {},
            "files": [],
            "rows_added": 0,
            "files_copied": 0,
        }
        for rel in manifest["shared"]:
            remote_path = f"{manifest['runs_dir']}/eval/{rel}".replace("//", "/")
            lines = _ssh_capture(ssh_bin, host, _filter_script(remote_path, tag), timeout_s=300).splitlines()
            if dry_run:
                node_summary["shared"][rel] = {"would_fetch_rows": len(lines)}
                say(f"[sync-results] DRY-RUN {node.id}: {rel}: {len(lines)} row(s) for tag={tag}")
                continue
            local_path = local_runs / "eval" / rel
            kfields = ("id", "turn") if rel == "spans.jsonl" else ("id",)
            stats = merge_tagged_jsonl(local_path, tag, lines, key_fields=kfields)
            node_summary["shared"][rel] = stats
            node_summary["rows_added"] += stats["added"]
            if stats["added"] or stats["duplicates"]:
                say(
                    f"[sync-results] {node.id}: {rel}: +{stats['added']} row(s) for tag={tag} "
                    f"({stats['duplicates']} duplicate key(s) skipped)"
                )
        if manifest.get("judge_shared"):
            remote_j = f"{manifest['runs_dir']}/eval/judge.json".replace("//", "/")
            j_lines = _ssh_capture(ssh_bin, host, _filter_judge_script(remote_j, tag), timeout_s=300).splitlines()
            if dry_run:
                node_summary["shared"]["judge.json"] = {"would_fetch_rows": len(j_lines)}
                say(f"[sync-results] DRY-RUN {node.id}: judge.json: {len(j_lines)} row(s) for tag={tag}")
            else:
                j_stats = merge_judge_json(local_runs / "eval" / "judge.json", tag, j_lines)
                node_summary["shared"]["judge.json"] = j_stats
                node_summary["rows_added"] += j_stats["added"]
                if j_stats["added"] or j_stats["duplicates"]:
                    say(
                        f"[sync-results] {node.id}: judge.json: +{j_stats['added']} row(s) for tag={tag} "
                        f"({j_stats['duplicates']} duplicate key(s) skipped)"
                    )
        for rel in manifest["files"]:
            node_summary["files"].append(rel)
            if dry_run:
                say(f"[sync-results] DRY-RUN {node.id}: would copy runs/{rel}")
                continue
            dest = local_runs / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".sync-part")
            remote_spec = f"{host}:{manifest['runs_dir']}/{rel}".replace("//", "/")
            rc = run_capture([scp_bin, "-q", "-o", "BatchMode=yes", remote_spec, str(tmp)], timeout_s=600).returncode
            if rc != 0 or not tmp.is_file():
                raise RuntimeError(f"sync-results: scp failed ({rc}) for {remote_spec}")
            os.replace(tmp, dest)
            node_summary["files_copied"] += 1
        summary["rows_added"] += node_summary["rows_added"]
        summary["shared_files"] += len(manifest["shared"])
        summary["files_copied"] += node_summary["files_copied"]
        summary["nodes"].append(node_summary)
        if not dry_run:
            say(
                f"[sync-results] {node.id}: merged {len(manifest['shared'])} shared ledger(s) "
                f"(+{node_summary['rows_added']} rows) and copied {node_summary['files_copied']} file(s)"
            )
    if not summary["nodes"]:
        say("[sync-results] no enabled remote SSH nodes in topology — nothing to collect")
    return summary


def push_tag_inputs_to_remote(
    cfg: Any,
    *,
    node_id: str,
    tag: str,
    extra_tags: list[str] | None = None,
    dry_run: bool = False,
    emit: Any = None,
) -> dict[str, Any]:
    """Push tag-scoped evaluation outputs (`runs.jsonl` rows & `meme` predictions) from local controller to an SSH node.

    Used automatically before dispatching remote `teacher` tasks (`teacher-judge`, `teacher-eye`, `teacher-meme-*`)
    so a peer GPU node can judge answers (including paired reference baselines such as `stock`) that were
    originally generated on the controller host.
    """
    say = emit or (lambda msg: print(msg, flush=True))
    local_runs = Path(resolve_path("runs"))
    ssh_bin = resolve_ssh_bin()
    scp_bin = resolve_scp_bin()
    node = next((n for n in cfg.nodes if n.id == node_id and getattr(n, "enabled", False)), None)
    if node is None:
        return {"node_id": node_id, "tag": tag, "rows_pushed": 0, "files_pushed": 0}
    mode, host, _ = resolve_node_transport(node)
    if mode != "ssh" or not host:
        return {"node_id": node_id, "tag": tag, "rows_pushed": 0, "files_pushed": 0}

    manifest = _manifest_for_node(node, host, tag, "", ssh_bin)
    remote_runs = manifest["runs_dir"]
    rows_pushed = 0
    files_pushed = 0
    wanted_tags: list[str] = []
    for t_name in [tag, *(extra_tags or [])]:
        t_clean = str(t_name).strip()
        if t_clean and t_clean not in wanted_tags:
            wanted_tags.append(t_clean)
    wanted_set = set(wanted_tags)

    # 1) Push tag-filtered rows of local runs/eval/runs.jsonl (losslessly merged into remote runs/eval/runs.jsonl)
    local_runs_jsonl = local_runs / "eval" / "runs.jsonl"
    if local_runs_jsonl.is_file():
        tag_lines: list[str] = []
        with local_runs_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not any(f'"{t_name}"' in ln for t_name in wanted_tags):
                    continue
                s = ln.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except ValueError:
                    continue
                if row.get("tag") in wanted_set:
                    tag_lines.append(s)
        if tag_lines:
            tags_label = ",".join(wanted_tags)
            if dry_run:
                say(f"[sync-inputs] DRY-RUN -> {node_id}: would push {len(tag_lines)} runs.jsonl row(s) for tags={tags_label}")
                rows_pushed += len(tag_lines)
            else:
                tmp_local = local_runs / "eval" / f".push-{tag}-{node_id}.jsonl"
                tmp_local.write_text("\n".join(tag_lines) + "\n", encoding="utf-8", newline="\n")
                remote_eval_dir = f"{remote_runs}/eval".replace("//", "/")
                remote_tmp = f"{remote_eval_dir}/.push-{tag}.jsonl"
                remote_target = f"{remote_eval_dir}/runs.jsonl"
                try:
                    _ssh_capture(ssh_bin, host, f"import os; os.makedirs({json.dumps(remote_eval_dir)}, exist_ok=True)", timeout_s=30)
                    rc = run_capture(
                        [scp_bin, "-q", "-o", "BatchMode=yes", str(tmp_local), f"{host}:{remote_tmp}"],
                        timeout_s=300,
                    ).returncode
                    if rc != 0:
                        raise RuntimeError(f"sync-inputs: scp failed ({rc}) pushing runs.jsonl slice to {host}")
                    out = _ssh_capture(
                        ssh_bin,
                        host,
                        _remote_merge_tagged_script(remote_target, remote_tmp, wanted_tags),
                        timeout_s=180,
                    )
                    stats = json.loads(out.strip().splitlines()[-1])
                    rows_pushed += int(stats.get("added", 0))
                    say(
                        f"[sync-inputs] -> {node_id}: runs.jsonl +{stats.get('added', 0)} row(s) for tags={tags_label} "
                        f"({stats.get('duplicates', 0)} already present)"
                    )
                finally:
                    tmp_local.unlink(missing_ok=True)

    # 2) Push deduplicated MEME predictions (`runs/ibench/meme/pred.<tag>-nd.jsonl`) if present locally
    nd = tag if tag.endswith("-nd") else f"{tag}-nd"
    local_meme = local_runs / "ibench" / "meme" / f"pred.{nd}.jsonl"
    if local_meme.is_file():
        if dry_run:
            say(f"[sync-inputs] DRY-RUN -> {node_id}: would push runs/ibench/meme/pred.{nd}.jsonl")
            files_pushed += 1
        else:
            remote_meme_dir = f"{remote_runs}/ibench/meme".replace("//", "/")
            remote_meme = f"{remote_meme_dir}/pred.{nd}.jsonl"
            _ssh_capture(ssh_bin, host, f"import os; os.makedirs({json.dumps(remote_meme_dir)}, exist_ok=True)", timeout_s=30)
            rc = run_capture(
                [scp_bin, "-q", "-o", "BatchMode=yes", str(local_meme), f"{host}:{remote_meme}"],
                timeout_s=300,
            ).returncode
            if rc != 0:
                raise RuntimeError(f"sync-inputs: scp failed ({rc}) pushing pred.{nd}.jsonl to {host}")
            files_pushed += 1
            say(f"[sync-inputs] -> {node_id}: synced runs/ibench/meme/pred.{nd}.jsonl")

    return {"node_id": node_id, "tag": tag, "rows_pushed": rows_pushed, "files_pushed": files_pushed}


def sync_pipeline_artifacts(
    cfg: Any,
    *,
    run_name: str,
    node_id: str,
    direction: str = "push",
    dry_run: bool = False,
    emit: Any = None,
) -> dict[str, Any]:
    """Sync `runs/pipeline/<run_name>/*.jsonl` (MOPD/OAPL prompts & rollouts) between controller and an SSH node.

    Enables seamless multi-node pipelining where a fast inference GPU generates on-policy rollouts
    and a high-memory training GPU consumes them for Stage-2 MOPD or Stage-3 OAPL without manual `scp`.
    """
    say = emit or (lambda msg: print(msg, flush=True))
    if direction not in ("push", "pull"):
        raise ValueError(f"sync_pipeline_artifacts: invalid direction {direction!r}")
    node = next((n for n in cfg.nodes if n.id == node_id and getattr(n, "enabled", False)), None)
    if node is None:
        return {"node_id": node_id, "direction": direction, "files": []}
    mode, host, _ = resolve_node_transport(node)
    if mode != "ssh" or not host:
        return {"node_id": node_id, "direction": direction, "files": []}

    ssh_bin = resolve_ssh_bin()
    scp_bin = resolve_scp_bin()
    local_dir = Path(resolve_path("runs")) / "pipeline" / run_name
    manifest = _manifest_for_node(node, host, "", run_name, ssh_bin)
    remote_dir = f"{manifest['runs_dir']}/pipeline/{run_name}".replace("//", "/")
    synced: list[str] = []

    if direction == "push":
        if not local_dir.is_dir():
            return {"node_id": node_id, "direction": direction, "files": []}
        files = sorted(p for p in local_dir.glob("*.jsonl") if p.is_file())
        if not files:
            return {"node_id": node_id, "direction": direction, "files": []}
        if not dry_run:
            _ssh_capture(ssh_bin, host, f"import os; os.makedirs({json.dumps(remote_dir)}, exist_ok=True)", timeout_s=30)
        for fp in files:
            synced.append(fp.name)
            if dry_run:
                say(f"[sync-pipeline] DRY-RUN push -> {node_id}: runs/pipeline/{run_name}/{fp.name}")
                continue
            rc = run_capture(
                [scp_bin, "-q", "-o", "BatchMode=yes", str(fp), f"{host}:{remote_dir}/{fp.name}"],
                timeout_s=300,
            ).returncode
            if rc != 0:
                raise RuntimeError(f"sync-pipeline: scp push failed ({rc}) for {fp.name} -> {host}")
        if not dry_run and synced:
            say(f"[sync-pipeline] -> {node_id}: pushed {len(synced)} file(s) ({', '.join(synced)})")
    else:
        list_sc = (
            f"import glob, json, os; d = {json.dumps(remote_dir)}; "
            "print(json.dumps(sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, '*.jsonl')) if os.path.isfile(p))))"
        )
        out = _ssh_capture(ssh_bin, host, list_sc, timeout_s=60)
        names = json.loads(out.strip().splitlines()[-1]) if out.strip() else []
        if not names:
            return {"node_id": node_id, "direction": direction, "files": []}
        local_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            synced.append(name)
            if dry_run:
                say(f"[sync-pipeline] DRY-RUN pull <- {node_id}: runs/pipeline/{run_name}/{name}")
                continue
            dest = local_dir / name
            tmp = dest.with_name(dest.name + ".sync-part")
            rc = run_capture(
                [scp_bin, "-q", "-o", "BatchMode=yes", f"{host}:{remote_dir}/{name}", str(tmp)],
                timeout_s=300,
            ).returncode
            if rc != 0 or not tmp.is_file():
                raise RuntimeError(f"sync-pipeline: scp pull failed ({rc}) for {name} <- {host}")
            os.replace(tmp, dest)
        if not dry_run and synced:
            say(f"[sync-pipeline] <- {node_id}: pulled {len(synced)} file(s) ({', '.join(synced)})")
    return {"node_id": node_id, "direction": direction, "files": synced}
