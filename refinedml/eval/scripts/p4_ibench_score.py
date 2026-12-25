"""Score Index-Translate-bench suites (InstTrans IF 600, MEME 1200, Sandglass 3600) cleanly via env_paths.

Usage:
  python p4_ibench_score.py --score stock,p4zeh0,p4zfh0,p4zgh0
  python p4_ibench_score.py --judge-meme r2a0 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_paths import HF_IBENCH_DIR, PILOT_DIR, TEACHER_MODEL, TEACHER_URL  # noqa: E402

IBENCH_RUNS = Path(PILOT_DIR) / "ibench"
IBENCH_REPO = Path(HF_IBENCH_DIR)


def _nd_tag(tag: str) -> str:
    return tag if tag.endswith("-nd") else f"{tag}-nd"


def merge_shards(bench_dir: Path, nd: str, key: str) -> Path:
    """Merge shard files (`pred.<nd>.s*of*.jsonl`) and deduplicate resumed `pred.<nd>.jsonl` cleanly by `key`."""
    merged_pred = bench_dir / f"pred.{nd}.jsonl"
    shard_preds = sorted(bench_dir.glob(f"pred.{nd}.s*of*.jsonl"))
    sources_pred = ([merged_pred] if merged_pred.is_file() else []) + shard_preds
    if sources_pred:
        by_key: dict[str, dict] = {}
        raw_total = 0
        for sp in sources_pred:
            for ln in sp.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                raw_total += 1
                try:
                    row = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                k = str(row.get(key, ""))
                if k:
                    by_key[k] = row
        existing_n = (
            sum(1 for ln in merged_pred.read_text(encoding="utf-8").splitlines() if ln.strip())
            if merged_pred.is_file()
            else 0
        )
        # Rewrite when shards add rows OR when an unsharded resumed file contains duplicate keys.
        if by_key and (len(by_key) > existing_n or (not shard_preds and existing_n != len(by_key))):
            merged_pred.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in by_key.values()) + "\n",
                encoding="utf-8",
            )
    merged_runs = bench_dir / f"runs.{nd}.jsonl"
    shard_runs = sorted(bench_dir.glob(f"runs.{nd}.s*of*.jsonl"))
    if shard_runs:
        by_id: dict[str, dict] = {}
        sources = ([merged_runs] if merged_runs.is_file() else []) + shard_runs
        for sp in sources:
            for ln in sp.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                k = str(row.get("id", ""))
                if k:
                    by_id[k] = row
        existing_n = (
            sum(1 for ln in merged_runs.read_text(encoding="utf-8").splitlines() if ln.strip())
            if merged_runs.is_file()
            else 0
        )
        if len(by_id) > existing_n:
            merged_runs.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in by_id.values()) + "\n",
                encoding="utf-8",
            )
    return merged_pred


def _merge_meme_judge_shards(tag: str, limit: int = 1200) -> None:
    """Merge sharded `judge_cache.s*of*.jsonl` into `judge_cache.jsonl` and materialize `eval_summary.json` offline."""
    nd = _nd_tag(tag)
    mm_dir = IBENCH_RUNS / "meme"
    out_dir = mm_dir / f"judge.{nd}"
    summary_p = out_dir / "eval_summary.json"
    if summary_p.is_file():
        return
    shard_caches = sorted(out_dir.glob("judge_cache.s*of*.jsonl"))
    if not shard_caches:
        return
    merged_cache = out_dir / "judge_cache.jsonl"
    by_key: dict[str, dict] = {}
    sources = ([merged_cache] if merged_cache.is_file() else []) + shard_caches
    for cp in sources:
        for ln in cp.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            k = str(row.get("key", ""))
            if k:
                by_key[k] = row
    if not by_key:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_cache.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in by_key.values()) + "\n",
        encoding="utf-8",
    )
    mm_pred = merge_shards(mm_dir, nd, "sentence_id")
    mm_eval = IBENCH_REPO / "meme" / "evaluate.py"
    if not mm_pred.is_file() or not mm_eval.is_file():
        return
    lines = [ln for ln in mm_pred.read_text(encoding="utf-8").splitlines() if ln.strip()]
    want_n = min(limit, len(lines))
    shard_summaries = list(out_dir.glob("_s*of*/eval_summary.json"))
    all_shards_done = len(shard_summaries) >= len(shard_caches)
    if len(by_key) < want_n and not (all_shards_done and len(by_key) >= int(want_n * 0.95)):
        return
    pred_for_eval = mm_pred
    if len(lines) > limit:
        lim_path = mm_dir / f"pred.{nd}.jsonl.lim.jsonl"
        lim_path.write_text("\n".join(lines[:limit]) + "\n", encoding="utf-8")
        pred_for_eval = lim_path
    # Reuse the exact judge model & base_url recorded by the shard summaries so JudgeClient cache keys match 100%.
    judge_model = TEACHER_MODEL
    base_url = TEACHER_URL.rstrip("/")
    for sp in sorted(out_dir.glob("_s*of*/eval_summary.json")):
        meta = _read_json(sp)
        if meta and isinstance(meta.get("judge"), dict):
            jm = meta["judge"].get("model")
            bu = meta["judge"].get("base_url")
            if isinstance(jm, str) and jm:
                judge_model = jm
            if isinstance(bu, str) and bu and bu != "<redacted>":
                base_url = bu.rstrip("/")
            break
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    env = dict(os.environ)
    if not env.get("JUDGE_API_KEY"):
        env["JUDGE_API_KEY"] = env.get("TEACHER_API_KEY") or "local"
    subprocess.run(
        [
            sys.executable,
            str(mm_eval),
            "--predictions",
            str(pred_for_eval),
            "--output-dir",
            str(out_dir),
            "--limit",
            str(limit),
            "--judge-model",
            judge_model,
            "--judge-base-url",
            base_url,
            "--judge-cache",
            str(merged_cache),
            "--num-processes",
            "4",
        ],
        check=False,
        env=env,
    )


def _ensure_rule_scores(tag: str) -> None:
    nd = _nd_tag(tag)
    _merge_meme_judge_shards(tag)
    # 1) InstTrans (600 subset, rule-based IF via --skip-judge)
    it_dir = IBENCH_RUNS / "insttrans"
    it_pred = merge_shards(it_dir, nd, "case_id")
    it_out = it_dir / f"eval.{nd}"
    it_sum = it_out / "summary.json"
    it_eval = IBENCH_REPO / "insttrans" / "evaluate.py"
    if it_pred.is_file() and not it_sum.is_file() and it_eval.is_file():
        data_file = it_dir / "test.sub.jsonl"
        if not data_file.is_file():
            data_file = IBENCH_REPO / "insttrans" / "data" / "test.jsonl"
        subprocess.run(
            [
                sys.executable,
                str(it_eval),
                "--predictions",
                str(it_pred),
                "--output-dir",
                str(it_out),
                "--data-file",
                str(data_file),
                "--skip-judge",
            ],
            check=False,
        )

    # 2) Sandglass (3600 full, rule-based syllable reward via --skip-judge)
    sg_dir = IBENCH_RUNS / "sandglass"
    sg_pred = merge_shards(sg_dir, nd, "case_id")
    sg_out = sg_dir / f"eval.{nd}"
    sg_sum = sg_out / "summary.json"
    sg_eval = IBENCH_REPO / "sandglass" / "evaluate.py"
    if sg_pred.is_file() and not sg_sum.is_file() and sg_eval.is_file():
        subprocess.run(
            [
                sys.executable,
                str(sg_eval),
                "--predictions",
                str(sg_pred),
                "--output-dir",
                str(sg_out),
                "--skip-judge",
            ],
            check=False,
        )


def _judge_meme(tag: str, workers: int = 4, limit: int = 1200, shard: str = "") -> int:
    nd = _nd_tag(tag)
    mm_dir = IBENCH_RUNS / "meme"
    mm_pred = merge_shards(mm_dir, nd, "sentence_id")
    mm_eval = IBENCH_REPO / "meme" / "evaluate.py"
    if not mm_pred.is_file():
        print(f"[ibench] meme predictions missing: {mm_pred}", file=sys.stderr)
        return 1
    if not mm_eval.is_file():
        print(f"[ibench] meme evaluator missing (check IBENCH_DIR): {mm_eval}", file=sys.stderr)
        return 1
    # Match exact 1,200-row slice convention (`pred.<tag>-nd.jsonl.lim.jsonl`)
    lines = [ln for ln in mm_pred.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
    out_dir = mm_dir / f"judge.{nd}"
    base_url = TEACHER_URL.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    extra_args: list[str] = []
    if shard:
        try:
            k_str, n_str = shard.split("/", 1)
            k_idx, n_tot = int(k_str), int(n_str)
            assert 1 <= k_idx <= n_tot
        except Exception:
            print(f"[ibench] invalid --shard {shard!r}; expected K/N (e.g. 1/2)", file=sys.stderr)
            return 2
        lo = (k_idx - 1) * len(lines) // n_tot
        hi = k_idx * len(lines) // n_tot
        shard_tag = f"s{k_idx}of{n_tot}"
        pred_for_eval = mm_dir / f"pred.{nd}.lim.{shard_tag}.jsonl"
        pred_for_eval.write_text("\n".join(lines[lo:hi]) + "\n", encoding="utf-8")
        cache_path = out_dir / f"judge_cache.{shard_tag}.jsonl"
        eff_out_dir = out_dir / f"_{shard_tag}"
        extra_args = ["--judge-cache", str(cache_path)]
    else:
        pred_for_eval = mm_dir / f"pred.{nd}.jsonl.lim.jsonl"
        pred_for_eval.write_text("\n".join(lines) + "\n", encoding="utf-8")
        eff_out_dir = out_dir
    cmd = [
        sys.executable,
        str(mm_eval),
        "--predictions",
        str(pred_for_eval),
        "--output-dir",
        str(eff_out_dir),
        "--limit",
        str(limit),
        "--judge-model",
        TEACHER_MODEL,
        "--judge-base-url",
        base_url,
        "--num-processes",
        str(workers),
        *extra_args,
    ]
    env = dict(os.environ)
    if not env.get("JUDGE_API_KEY"):
        env["JUDGE_API_KEY"] = env.get("TEACHER_API_KEY") or "local"
    lbl = f"MEME-{limit} ({shard})" if shard else f"MEME-{limit}"
    print(f"[ibench] Running {lbl} judge for {nd} via {base_url} ({TEACHER_MODEL})...")
    rc = subprocess.run(cmd, check=False, env=env).returncode
    if rc == 0 and shard:
        _merge_meme_judge_shards(tag, limit=limit)
    return rc


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _print_scorecard(tags: list[str]) -> int:
    print("Index-Translate-bench (non-thinking default recipe -nd): InstTrans IF (600) | MEME (1,200) | Sandglass (3,600)")
    print(f"{'tag':14s} | {'InstTrans IF':>14s} | {'MEME 1200':>12s} | {'Sandglass syl':>14s}")
    print("-" * 64)
    for tag in tags:
        _ensure_rule_scores(tag)
        nd = _nd_tag(tag)
        it = _read_json(IBENCH_RUNS / "insttrans" / f"eval.{nd}" / "summary.json")
        mm = _read_json(IBENCH_RUNS / "meme" / f"judge.{nd}" / "eval_summary.json")
        sg = _read_json(IBENCH_RUNS / "sandglass" / f"eval.{nd}" / "summary.json")
        it_s = f"{it['if_score']:.3f} ({it.get('total', 0)})" if it and it.get("if_score") is not None else "-"
        mm_s = f"{mm['mean_score']:.3f} ({mm.get('judged', 0)})" if mm and mm.get("mean_score") is not None else "-"
        sg_val = (sg.get("overall") or {}).get("syllable_reward") if sg else None
        sg_n = (sg.get("overall") or {}).get("cases", 0) if sg else 0
        sg_s = f"{sg_val:.3f} ({sg_n})" if sg_val is not None else "-"
        print(f"{tag:14s} | {it_s:>14s} | {mm_s:>12s} | {sg_s:>14s}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", default="", help="Comma-separated tags to score & tabulate.")
    ap.add_argument("--judge-meme", default="", help="Comma-separated tags to judge MEME-1200 via TEACHER_API_BASE.")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent teacher judge workers for MEME.")
    ap.add_argument("--meme-limit", type=int, default=1200, help="Number of MEME cases to judge (default: 1200).")
    ap.add_argument("--shard", default="", help="Optional shard `K/N` (e.g. `1/2`, `2/2`) for distributed MEME judging.")
    a = ap.parse_args()
    rc = 0
    if a.judge_meme:
        for t in [x.strip() for x in a.judge_meme.split(",") if x.strip()]:
            rc |= _judge_meme(t, workers=a.workers, limit=a.meme_limit, shard=a.shard)
    if a.score:
        tags = [x.strip() for x in a.score.split(",") if x.strip()]
        rc |= _print_scorecard(tags)
    if not a.judge_meme and not a.score:
        ap.print_help()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
