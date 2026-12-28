"""rollout_rl.py --prompts PROMPTS.jsonl --out ROLLOUTS.jsonl --api http://127.0.0.1:8096/v1 [options]

Concurrent rollout sampler & deterministic verifiable scorer for Stage 2/3 MOPD & OAPL.

Generates `G` candidate responses per prompt from a running OpenAI-compatible inference server (e.g. Basalt
serving the current stock or fused student checkpoint), scores every rollout via `rl_rewards.score_rollout`,
and writes group-structured JSONL consumed directly by `train_mopd.py` or `train_rl.py` (OAPL).

Resumable: existing completed prompt IDs in `--out` are preserved and skipped on restart.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from refinedml.train.rl_rewards import build_pilot_prompts, score_rollout, strip_harmless_wrapper
from refinedml.train.train_lora import WRITE as DEFAULT_WRITE_TOOL


def _build_chat_messages(prompt_turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for t in prompt_turns:
        role = t.get("role")
        if role in ("system", "user"):
            msgs.append({"role": role, "content": str(t.get("content") or "")})
        elif role == "assistant":
            m: dict[str, Any] = {"role": "assistant", "content": str(t.get("answer") or t.get("content") or "")}
            if t.get("think"):
                m["reasoning_content"] = str(t["think"])
            if t.get("tool_calls"):
                tcs = []
                for idx, tc in enumerate(t["tool_calls"]):
                    args = tc.get("arguments")
                    arg_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                    tcs.append(
                        {
                            "id": tc.get("id") or f"call_{idx}",
                            "type": "function",
                            "function": {"name": tc.get("name") or "", "arguments": arg_str},
                        }
                    )
                m["tool_calls"] = tcs
            msgs.append(m)
        elif role == "tool":
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": str(t.get("tool_call_id") or "call_0"),
                    "content": str(t.get("content") or ""),
                }
            )
    return msgs


def _build_tools(tools_spec: Any) -> list[dict[str, Any]] | None:
    if not tools_spec:
        return None
    raw = tools_spec if isinstance(tools_spec, list) else [DEFAULT_WRITE_TOOL]
    out: list[dict[str, Any]] = []
    for td in raw:
        if "function" in td:
            out.append(td)
        else:
            out.append({"type": "function", "function": td})
    return out


def _sample_one(
    api_base: str,
    model: str,
    prompt_rec: dict[str, Any],
    *,
    temperature: float,
    top_p: float,
    seed: int,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    effort = str(prompt_rec.get("effort", "high"))
    payload: dict[str, Any] = {
        "model": model,
        "messages": _build_chat_messages(prompt_rec["prompt_turns"]),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": int(prompt_rec.get("max_tokens") or 2048),
        "presence_penalty": float(prompt_rec.get("presence_penalty") or 0.0),
        "seed": seed,
        "chat_template_kwargs": {
            "reasoning_effort": effort,
            "enable_thinking": effort != "off",
        },
        "reasoning_effort": effort,
    }
    tools = _build_tools(prompt_rec.get("tools"))
    if tools:
        payload["tools"] = tools

    url = f"{api_base.rstrip('/')}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            with opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            think = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            answer = str(msg.get("content") or "")
            finish = str(ch.get("finish_reason") or "")
            tcs_out = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = raw_args
                tcs_out.append({"name": fn.get("name") or "", "arguments": parsed_args})
            rtok = int(details.get("reasoning_tokens") or (len(think.split()) if think else 0))
            ctok = int(usage.get("completion_tokens") or 0)
            return {
                "seed": seed,
                "think": think,
                "answer": answer,
                "tool_calls": tcs_out,
                "finish": finish,
                "reasoning_tokens": rtok,
                "completion_tokens": ctok,
            }
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    return {
        "seed": seed,
        "think": "",
        "answer": "",
        "tool_calls": [],
        "finish": f"error:{type(last_err).__name__}",
        "reasoning_tokens": 0,
        "completion_tokens": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, required=True, help="Input prompts JSONL (auto-built if --build-from set)")
    ap.add_argument("--build-from", type=Path, default=None, help="Optional data_r5 dir to build prompts first")
    ap.add_argument("--n-trans", type=int, default=96)
    ap.add_argument("--n-ja", type=int, default=48)
    ap.add_argument("--n-translit", type=int, default=48)
    ap.add_argument("--n-preserve", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True, help="Output scored rollouts JSONL")
    ap.add_argument("--api", default="http://127.0.0.1:8096/v1", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of prompts")
    ap.add_argument("--reinforced", action="store_true", help="Use R6 reinforced verifier [-1.0, +1.0] penalties")
    ap.add_argument("--metricx", action="store_true", help="Attach wrapper-stripped MetricX-24 QE to trans/ldoc rollouts")
    ap.add_argument("--metricx-device", default="cpu")
    ap.add_argument("--metricx-batch", type=int, default=8)
    a = ap.parse_args()

    if a.build_from is not None:
        built = build_pilot_prompts(
            a.build_from.resolve(),
            a.prompts.resolve(),
            n_trans=a.n_trans,
            n_ja=a.n_ja,
            n_translit=a.n_translit,
            n_preserve=a.n_preserve,
            seed=a.seed,
        )
        print(f"[rollout] Built {len(built)} pilot prompts -> {a.prompts}", flush=True)

    prompts = [json.loads(ln) for ln in a.prompts.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.limit > 0:
        prompts = prompts[: a.limit]

    done_ids: set[str] = set()
    if a.out.is_file():
        for ln in a.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    todo = [p for p in prompts if p["id"] not in done_ids]
    print(
        f"[rollout] {len(prompts)} prompts total ({len(done_ids)} cached, {len(todo)} todo) x G={a.group_size} "
        f"on {a.api} (workers={a.workers}, temp={a.temperature}, top_p={a.top_p})",
        flush=True,
    )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Flatten (prompt_idx, g_idx) jobs so all workers stay saturated across prompts
    jobs: list[tuple[int, int, dict[str, Any], int]] = []
    for pi, p in enumerate(todo):
        for g in range(a.group_size):
            jobs.append((pi, g, p, a.seed * 10000 + pi * 100 + g))

    results_by_pi: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    completed_prompts = 0
    total_rollouts_done = 0

    with (
        a.out.open("a", encoding="utf-8", newline="\n") as out_fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool,
    ):
        fut_map = {
            pool.submit(
                _sample_one,
                a.api,
                a.model,
                p,
                temperature=a.temperature,
                top_p=a.top_p,
                seed=sd,
            ): (pi, g, p)
            for pi, g, p, sd in jobs
        }
        for fut in concurrent.futures.as_completed(fut_map):
            pi, _g, p = fut_map[fut]
            raw = fut.result()
            scored = score_rollout(p, raw, reinforced=a.reinforced)
            raw.update(scored)
            results_by_pi[pi].append(raw)
            total_rollouts_done += 1
            if len(results_by_pi[pi]) == a.group_size:
                grp = sorted(results_by_pi.pop(pi), key=lambda x: x["seed"])
                rec = {
                    "id": p["id"],
                    "source_id": p.get("source_id"),
                    "domain": p.get("domain"),
                    "slice": p["slice"],
                    "lang": p.get("lang"),
                    "effort": p["effort"],
                    "tools": p.get("tools", False),
                    "reference": p.get("reference", ""),
                    "prompt_turns": p["prompt_turns"],
                    "rollouts": grp,
                }
                if p.get("expect_tool_call"):
                    rec["expect_tool_call"] = True
                if p.get("expect_no_tool_call"):
                    rec["expect_no_tool_call"] = True
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fh.flush()
                completed_prompts += 1
                if completed_prompts % 16 == 0 or completed_prompts == len(todo):
                    el = time.time() - t0
                    print(
                        f"[rollout] {completed_prompts}/{len(todo)} prompts ({total_rollouts_done}/{len(jobs)} rollouts) "
                        f"in {el:.1f}s ({total_rollouts_done / max(0.1, el):.2f} rollouts/s)",
                        flush=True,
                    )

    # Optional wrapper-stripped MetricX-24 QE scoring pass on clean trans/ldoc/translit rollouts
    all_groups = [json.loads(ln) for ln in a.out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.metricx and all_groups:
        import os as _os
        import sys as _sys

        _scripts = str(Path(__file__).resolve().parents[1] / "eval" / "scripts")
        if _scripts not in _sys.path:
            _sys.path.insert(0, _scripts)
        _cwd = _os.getcwd()
        try:
            import p4_qe as P4QE
        finally:
            _os.chdir(_cwd)

        pairs: list[tuple[str, str]] = []
        refs_idx: list[tuple[int, int]] = []
        for gi, g in enumerate(all_groups):
            if g.get("slice") not in ("trans_high", "trans_long", "translit"):
                continue
            u0 = next((str(t.get("content") or "") for t in g["prompt_turns"] if t.get("role") == "user"), "")
            src = u0.split("\n\n", 1)[1].strip() if "\n\n" in u0 else u0.strip()
            if not src:
                continue
            # Truncate long-doc source/hyp to first ~1600 chars (4 paragraphs) matching p4_qe.py ldoc convention
            if len(src) > 1800:
                src_ps = [p.strip() for p in src.split("\n\n") if p.strip()]
                src_head, acc_n = [], 0
                for p_txt in src_ps:
                    src_head.append(p_txt)
                    acc_n += len(p_txt)
                    if acc_n > 1600 or len(src_head) == 4:
                        break
                src = "\n\n".join(src_head)
            for ri, r in enumerate(g["rollouts"]):
                if not r.get("passed") or r.get("metricx_mqm") is not None:
                    continue
                hyp = strip_harmless_wrapper(str(r.get("answer") or ""))
                if not hyp:
                    continue
                if len(hyp) > 2000:
                    hyp_ps = [p.strip() for p in hyp.split("\n\n") if p.strip()]
                    hyp = "\n\n".join(hyp_ps[:4])
                pairs.append((src, hyp))
                refs_idx.append((gi, ri))
        if pairs:
            t_mq = time.time()
            print(
                f"[rollout] Scoring {len(pairs)} wrapper-stripped translation rollouts with MetricX-24 QE "
                f"(device={a.metricx_device}, batch={a.metricx_batch})...",
                flush=True,
            )
            mq_scores = P4QE.score_pairs(pairs, a.metricx_device, a.metricx_batch)
            for (gi, ri), sc in zip(refs_idx, mq_scores, strict=True):
                all_groups[gi]["rollouts"][ri]["metricx_mqm"] = round(float(sc), 4)
                rescored = score_rollout(all_groups[gi], all_groups[gi]["rollouts"][ri], reinforced=a.reinforced)
                all_groups[gi]["rollouts"][ri].update(rescored)
            tmp_out = a.out.with_suffix(".jsonl.tmp")
            with tmp_out.open("w", encoding="utf-8", newline="\n") as fh:
                for g in all_groups:
                    fh.write(json.dumps(g, ensure_ascii=False) + "\n")
            tmp_out.replace(a.out)
            print(
                f"[rollout] MetricX-24 QE complete ({len(pairs)} pairs in {time.time() - t_mq:.1f}s, "
                f"mean_mqm={sum(mq_scores)/len(mq_scores):.2f})",
                flush=True,
            )

    # Print pre-training reward & contrast distribution diagnostic
    by_slice: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for g in all_groups:
        by_slice[g["slice"]].append(g)
    print("\n=== Pre-Training Rollout Reward & Contrast Diagnostic ===", flush=True)
    for sl in sorted(by_slice):
        gs = by_slice[sl]
        rews = [r["reward"] for g in gs for r in g["rollouts"]]
        passes = [r["passed"] for g in gs for r in g["rollouts"]]
        contrast = sum(
            1 for g in gs if max(r["reward"] for r in g["rollouts"]) - min(r["reward"] for r in g["rollouts"]) > 1e-4
        )
        all_zero = sum(1 for g in gs if max(r["reward"] for r in g["rollouts"]) <= 1e-6)
        all_one = sum(1 for g in gs if min(r["reward"] for r in g["rollouts"]) >= 1.0 - 1e-6)
        fail_reasons = collections.Counter(
            rsn.split(":")[0] for g in gs for r in g["rollouts"] for rsn in (r.get("reasons") or [])
        )
        mean_ctok = sum(r.get("completion_tokens", 0) for g in gs for r in g["rollouts"]) / max(1, len(rews))
        print(
            f"  {sl:14s} groups={len(gs):3d} mean_r={sum(rews)/max(1,len(rews)):.3f} "
            f"pass={sum(passes)/max(1,len(passes))*100:5.1f}% contrast={contrast:3d}/{len(gs):3d} "
            f"all0={all_zero:2d} all1={all_one:2d} mean_ctok={mean_ctok:6.1f} top_fails={fail_reasons.most_common(4)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
