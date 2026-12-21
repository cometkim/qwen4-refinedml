"""Unit tests for lossless remote eval/gate result collection."""

from __future__ import annotations

import json
import subprocess
import sys

from refinedml.result_sync import (
    _filter_judge_script,
    _filter_script,
    _manifest_script,
    merge_judge_json,
    merge_tagged_jsonl,
)


def _write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_merge_tagged_jsonl_is_lossless_and_dedupes(tmp_path) -> None:
    local = tmp_path / "runs.jsonl"
    local.write_text(
        "\n".join(
            [
                json.dumps({"tag": "stock", "id": "x", "v": 1}),
                json.dumps({"tag": "r1b0", "id": "y", "v": 2}),
                json.dumps({"tag": "r2a0", "id": "a", "v": 3}),
            ]
        ),
        encoding="utf-8",
    )
    incoming = [
        json.dumps({"tag": "r2a0", "id": "a", "v": 99}),
        json.dumps({"tag": "r2a0", "id": "b", "v": 4}),
        json.dumps({"tag": "r1b0", "id": "z", "v": 5}),
    ]
    stats = merge_tagged_jsonl(local, "r2a0", incoming)
    assert stats == {"added": 1, "duplicates": 1}
    rows = [json.loads(ln) for ln in local.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key = {(r["tag"], r["id"]): r for r in rows}
    # Prior tags untouched; duplicate r2a0 id kept once (original local row); new id appended.
    assert by_key[("stock", "x")]["v"] == 1
    assert by_key[("r1b0", "y")]["v"] == 2
    assert ("r1b0", "z") not in by_key
    assert by_key[("r2a0", "a")]["v"] == 3
    assert by_key[("r2a0", "b")]["v"] == 4
    assert len(rows) == 4
    stats2 = merge_tagged_jsonl(local, "r2a0", incoming)
    assert stats2 == {"added": 0, "duplicates": 2}
    assert len(local.read_text(encoding="utf-8").splitlines()) == 4


def test_merge_handles_missing_trailing_newline(tmp_path) -> None:
    local = tmp_path / "runs_agentic.jsonl"
    _write(local, json.dumps({"tag": "stock", "id": "a"}))  # no newline
    stats = merge_tagged_jsonl(local, "r2a0", [json.dumps({"tag": "r2a0", "id": "b"})])
    assert stats["added"] == 1
    lines = local.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["tag"] for x in lines] == ["stock", "r2a0"]


def test_manifest_and_filter_scripts_are_tag_and_run_scoped(tmp_path) -> None:
    repo = tmp_path / "repo"
    _write(
        repo / "runs/eval/runs_agentic.jsonl",
        json.dumps({"tag": "r2a0", "id": "ag-1"}) + "\n" + json.dumps({"tag": "r2b0", "id": "ag-1"}) + "\n",
    )
    _write(repo / "runs/eval/runs_agentic_70k.jsonl", json.dumps({"tag": "r2a0", "id": "ag70k-1"}) + "\n")
    _write(repo / "runs/ext/pfgen-bench/result/p4-r2a0/abc/trial_001.jsonl", "{}\n")
    _write(repo / "runs/ext/pfgen-bench/result/p4-r2b0/abc/trial_001.jsonl", "{}\n")
    _write(repo / "runs/eval/jaclean_dev/r2a0/official_nothink_pp15.jsonl", "{}\n")
    _write(repo / "runs/eval/jaclean_dev/r2b0/official_nothink_pp15.jsonl", "{}\n")
    _write(repo / "runs/ibench/insttrans/pred.r2a0-nd.s1of2.jsonl", "{}\n")
    _write(repo / "runs/ibench/insttrans/runs.r2a0-nd.s1of2.jsonl", "{}\n")
    _write(repo / "runs/ibench/meme/pred.r2a0-nd.jsonl", "{}\n")
    _write(repo / "runs/ibench/insttrans/pred.r2b0-nd.jsonl", "{}\n")
    _write(repo / "runs/records/humaneval-r2a0.json", "{}\n")
    _write(repo / "runs/records/humaneval-r2b0.json", "{}\n")
    _write(repo / "runs/train/r2a/loop-diag-64k.json", "{}\n")
    _write(repo / "runs/train/r2b/loop-diag-64k.json", "{}\n")

    out = subprocess.run(
        [sys.executable, "-c", _manifest_script("r2a0", "r2a", str(repo))],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    manifest = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(manifest["shared"]) == {"runs_agentic.jsonl", "runs_agentic_70k.jsonl"}
    files = set(manifest["files"])
    assert "ext/pfgen-bench/result/p4-r2a0/abc/trial_001.jsonl" in files
    assert "eval/jaclean_dev/r2a0/official_nothink_pp15.jsonl" in files
    assert "ibench/insttrans/pred.r2a0-nd.s1of2.jsonl" in files
    assert "ibench/insttrans/runs.r2a0-nd.s1of2.jsonl" in files
    assert "ibench/meme/pred.r2a0-nd.jsonl" in files
    assert "records/humaneval-r2a0.json" in files
    assert "train/r2a/loop-diag-64k.json" in files
    # Nothing for other tags / other runs is ever selected.
    assert not [f for f in files if "r2b0" in f or "r2b/" in f]

    filt = subprocess.run(
        [sys.executable, "-c", _filter_script(str(repo / "runs/eval/runs_agentic.jsonl"), "r2a0")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rows = [json.loads(x) for x in filt.stdout.splitlines() if x.strip()]
    assert rows == [{"tag": "r2a0", "id": "ag-1"}]


def test_teacher_judge_json_and_spans_lossless_merge(tmp_path) -> None:
    # 1) judge.json merges per (id, tag) without touching other tags' rows
    jpath = tmp_path / "judge.json"
    _write(
        jpath,
        "\n".join(
            [
                json.dumps({"id": "p1", "kind": "instr", "scores": {"stock": {"follows": 4, "content": 4, "language": 4}}}),
                json.dumps({"id": "p1", "kind": "instr", "scores": {"r3a0": {"follows": 5, "content": 5, "language": 5}}}),
            ]
        )
        + "\n",
    )
    incoming = [
        json.dumps({"id": "p1", "kind": "instr", "scores": {"r3a0": {"follows": 1, "content": 1, "language": 1}}}),
        json.dumps({"id": "p2", "kind": "general", "scores": {"r3a0": {"follows": 4.5, "content": 4.5, "language": 5.0}}}),
        json.dumps({"id": "p3", "kind": "general", "scores": {"other": {"follows": 3, "content": 3, "language": 3}}}),
    ]
    st = merge_judge_json(jpath, "r3a0", incoming)
    assert st == {"added": 1, "duplicates": 1}
    jrows = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(jrows) == 3
    assert jrows[2]["id"] == "p2" and jrows[2]["scores"]["r3a0"]["language"] == 5.0

    # _filter_judge_script selects only rows containing the requested tag in scores
    out = subprocess.run(
        [sys.executable, "-c", _filter_judge_script(str(jpath), "r3a0")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    filtered = [json.loads(ln) for ln in out.stdout.splitlines() if ln.strip()]
    assert {r["id"] for r in filtered} == {"p1", "p2"}

    # 2) spans.jsonl deduplicates by (tag, id, turn) so multi-turn items keep every turn!
    sp = tmp_path / "spans.jsonl"
    _write(sp, json.dumps({"tag": "r3a0", "id": "m1", "turn": 0, "issues": []}) + "\n")
    s_in = [
        json.dumps({"tag": "r3a0", "id": "m1", "turn": 0, "issues": [{"kind": "dup"}]}),
        json.dumps({"tag": "r3a0", "id": "m1", "turn": 1, "issues": []}),
    ]
    s_st = merge_tagged_jsonl(sp, "r3a0", s_in, key_fields=("id", "turn"))
    assert s_st == {"added": 1, "duplicates": 1}
    srows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [(r["id"], r["turn"]) for r in srows] == [("m1", 0), ("m1", 1)]
