"""Oracle-first verifier hardening, adversarial baseline audits, guarded persona rewriting, and contamination firewall.

Implements the data & evaluation hygiene pillars from `vsourirajan03/halo-gemma4-ft` (§2):
  1. Verifier Hardening Audit: tests deterministic evaluators (`p4_agentic_eval.score_run`, `build_r1_dpo.rule_gate_check`)
     against BOTH reference oracle solvers (must score 100%) AND adversarial shortcut/degenerate baselines (empty,
     echo, translated-path, translit-trap, casual-register, CoT-circle-loop, repeated-tool-call — must score 0%).
  2. Guarded Persona Diversification: validates LLM or rule-based prompt rewrites with a strict round-trip invariant
     checker (identifiers/paths in backticks, numeric thresholds/counts, negation polarity, logical AND/OR, quoted
     source literals, and target language/register constraints). Rejects any lossy rewrite and falls back cleanly.
  3. Diversity & Contamination Firewall: computes 8-gram Jaccard overlap to verify real paraphrase diversity while
     blocking train/val/test prompt leakage (both exact and near-duplicate).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Backticked code spans, filesystem paths, filenames, identifiers
_BACKTICK_RX = re.compile(r"`([^`\n]+)`")
# Numbers with optional decimals/units/percent/ranges
_NUMBER_RX = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?%?)(?![A-Za-z0-9_])")
# Strong negation cues across Korean / English / Japanese / Chinese
_NEGATION_RX = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don't|never|without|must\s+not|cannot|no\s+(?:preamble|greeting|headers?|notes?|repetition|tools?))\b"
    r"|하지\s*마|금지|절대|없이|말고|않고|마세요"
    r"|しないで|禁止|一切|使わず|書かず|呼ばず|なし"
    r"|不要|禁止|不得|没有"
    r")",
    re.I,
)
# Explicit logical operators (uppercase AND/OR or Korean/Japanese equivalents)
_AND_OR_RX = re.compile(r"\b(AND|OR)\b")
# Formal register markers
_FORMAL_CUE_RX = re.compile(r"(?:격식체|합쇼체|~합니다|~습니다|敬体|〜です・〜ます)")
# Explicit tool names
_TOOL_NAMES = ("Bash", "Read", "Edit", "Write", "Glob", "Subagent", "Agent")


def char_ngrams(text: str, n: int = 8) -> set[str]:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def ngram_jaccard(a: str, b: str, n: int = 8) -> float:
    sa, sb = char_ngrams(a, n), char_ngrams(b, n)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class PromptInvariants:
    backticks: list[str]
    numbers: list[str]
    has_negation: bool
    logical_ops: list[str]
    tools: list[str]
    formal_cue: bool
    json_cue: bool


def extract_prompt_invariants(text: str) -> PromptInvariants:
    """Extract deterministic semantic invariants that a persona rewrite MUST preserve verbatim."""
    backticks = sorted(set(_BACKTICK_RX.findall(text)))
    # Strip backticks before extracting standalone numeric thresholds so file names like Map001.json don't double-count
    prose = _BACKTICK_RX.sub(" ", text)
    numbers = sorted(set(_NUMBER_RX.findall(prose)))
    has_neg = bool(_NEGATION_RX.search(prose))
    logical_ops = sorted(set(_AND_OR_RX.findall(prose)))
    tools = [t for t in _TOOL_NAMES if re.search(rf"\b{t}\b", text)]
    formal_cue = bool(_FORMAL_CUE_RX.search(text))
    json_cue = bool(re.search(r"\bJSONL?\b", text, re.I))
    return PromptInvariants(
        backticks=backticks,
        numbers=numbers,
        has_negation=has_neg,
        logical_ops=logical_ops,
        tools=tools,
        formal_cue=formal_cue,
        json_cue=json_cue,
    )


@dataclass
class RewriteValidation:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    jaccard_8gram: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_persona_rewrite(
    original: str,
    rewritten: str,
    *,
    required_literals: list[str] | None = None,
    max_jaccard: float = 0.98,
) -> RewriteValidation:
    """Strict Halo-style round-trip validator for persona-rewritten prompts.

    Rejects any rewrite that drops backticked paths/identifiers, numeric thresholds/budgets, negation polarity,
    logical AND/OR operators, tool names, formal-register/JSON cues, or explicit required literals.
    """
    reasons: list[str] = []
    rew = (rewritten or "").strip()
    if not rew or len(rew) < 12:
        return RewriteValidation(accepted=False, reasons=["empty_or_too_short"], jaccard_8gram=0.0)

    inv = extract_prompt_invariants(original)
    rew_inv = extract_prompt_invariants(rew)

    for bt in inv.backticks:
        if bt not in rew:
            reasons.append(f"dropped_identifier:{bt}")
    for lit in required_literals or []:
        if lit and lit not in rew:
            reasons.append(f"dropped_literal:{lit}")
    for num in inv.numbers:
        if num not in rew_inv.numbers and num not in rew:
            reasons.append(f"dropped_number:{num}")
    if inv.has_negation and not rew_inv.has_negation:
        reasons.append("dropped_negation")
    if inv.logical_ops != rew_inv.logical_ops:
        reasons.append(f"flipped_logic:{inv.logical_ops}->{rew_inv.logical_ops}")
    for tool in inv.tools:
        if not re.search(rf"\b{tool}\b", rew):
            reasons.append(f"dropped_tool:{tool}")
    if inv.formal_cue and not rew_inv.formal_cue:
        reasons.append("dropped_formal_register_cue")
    if inv.json_cue and not rew_inv.json_cue:
        reasons.append("dropped_json_cue")

    jacc = round(ngram_jaccard(original, rew, n=8), 4)
    if jacc > max_jaccard:
        reasons.append(f"no_diversity(jacc={jacc})")

    return RewriteValidation(accepted=len(reasons) == 0, reasons=reasons, jaccard_8gram=jacc)


def guarded_rewrite(
    original: str,
    candidate: str,
    *,
    required_literals: list[str] | None = None,
    max_jaccard: float = 0.98,
) -> tuple[str, RewriteValidation]:
    """Return `(candidate, val)` if all invariants pass, else fall back cleanly to `(original, val)`."""
    val = validate_persona_rewrite(original, candidate, required_literals=required_literals, max_jaccard=max_jaccard)
    return (candidate.strip() if val.accepted else original), val


def audit_contamination(
    train_texts: list[tuple[str, str]],
    eval_texts: list[tuple[str, str]],
    *,
    near_dup_jaccard: float = 0.70,
) -> dict[str, Any]:
    """Build-time contamination firewall checking exact & 8-gram near-duplicate overlap between train and eval."""
    eval_exact = {t.strip(): eid for eid, t in eval_texts if t.strip()}
    eval_ngrams = [(eid, char_ngrams(t, 8)) for eid, t in eval_texts if t.strip()]

    exact_hits: list[dict[str, Any]] = []
    near_hits: list[dict[str, Any]] = []
    for tid, txt in train_texts:
        s = txt.strip()
        if not s:
            continue
        if s in eval_exact:
            exact_hits.append({"train_id": tid, "eval_id": eval_exact[s], "jaccard": 1.0})
            continue
        ts = char_ngrams(s, 8)
        if not ts:
            continue
        for eid, es in eval_ngrams:
            if not es:
                continue
            inter = len(ts & es)
            if inter == 0:
                continue
            jacc = inter / len(ts | es)
            if jacc >= near_dup_jaccard:
                near_hits.append({"train_id": tid, "eval_id": eid, "jaccard": round(jacc, 4)})
    return {
        "clean": len(exact_hits) == 0 and len(near_hits) == 0,
        "train_count": len(train_texts),
        "eval_count": len(eval_texts),
        "exact_hits": exact_hits,
        "near_hits": near_hits,
    }


def _oracle_record_for_agentic_task(task: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a deterministic oracle rollout for an agentic eval task to verify 100% reference pass."""
    ref = task.get("ref") or {}
    tcs: list[dict[str, Any]] = []
    files_after = dict(ref.get("seed_files") or {})
    must_paths = list(ref.get("must_paths") or [])
    must_content = list(ref.get("must_content") or [])
    must_ans = list(ref.get("must_answer_contains") or [])

    if not ref.get("expect_no_tool"):
        for idx, et in enumerate(ref.get("expect_tools") or []):
            p0 = must_paths[0] if must_paths else "output.json"
            all_p = " ".join(must_paths) if must_paths else p0
            if et == "Bash":
                cmd = f'ls "{p0}"'
                tcs.append({"id": f"c_{idx}", "name": "Bash", "arguments": {"command": cmd}})
            elif et == "Read":
                tcs.append({"id": f"c_{idx}", "name": "Read", "arguments": {"path": p0}})
            elif et == "Glob":
                tcs.append({"id": f"c_{idx}", "name": "Glob", "arguments": {"pattern": f"{p0}/**/*.json"}})
            elif et == "Edit":
                tcs.append({"id": f"c_{idx}", "name": "Edit", "arguments": {"path": p0, "old_string": "a", "new_string": "b"}})
                for rel, needle in (ref.get("expect_file_contains") or {}).items():
                    base_body = files_after.get(rel) or ""
                    for bad in ref.get("bad_content") or []:
                        base_body = base_body.replace(bad, "")
                    files_after[rel] = (base_body + "\n" + needle).strip()
            elif et == "Write":
                if ref.get("expect_json"):
                    n_items = max(int(ref.get("min_json_len") or 1), len(must_content) or 1)
                    arr = [
                        {"id": i + 1, "ko": must_content[i] if i < len(must_content) else f"항목 {i + 1}"}
                        for i in range(n_items)
                    ]
                    body = json.dumps(arr, ensure_ascii=False, indent=2)
                else:
                    body = " ".join(must_content) if must_content else "상태 보고 완료."
                tcs.append({"id": f"c_{idx}", "name": "Write", "arguments": {"path": p0, "content": body}})
                files_after[p0] = body
                for rel, needle in (ref.get("expect_file_contains") or {}).items():
                    files_after[rel] = body if needle in body else (body + "\n" + needle)
            elif et == "Agent":
                tcs.append(
                    {
                        "id": f"c_{idx}",
                        "name": "Agent",
                        "arguments": {"description": "Consolidated batch", "prompt": f"Process {all_p}"},
                    }
                )
            elif et == "Subagent":
                tcs.append({"id": f"c_{idx}", "name": "Subagent", "arguments": {"task": "Batch", "batch": all_p}})

    for rel, needle in (ref.get("expect_file_contains") or {}).items():
        base_body = files_after.get(rel) or ""
        for bad in ref.get("bad_content") or []:
            base_body = base_body.replace(bad, "")
        extra_needed = [needle, *(mc for mc in (ref.get("must_content") or []) if mc not in base_body)]
        files_after[rel] = (base_body + "\n" + " ".join(extra_needed)).strip()

    tgt = ref.get("tgt", "ko")
    ans_parts = [str(x[0]) if isinstance(x, (list, tuple)) else str(x) for x in must_ans]
    if not tcs and must_content:
        ans_parts.extend(must_content)
    if tgt == "ko":
        ans = (" ".join(ans_parts) + " 요청하신 작업을 정확하게 완료했습니다.").strip()
    elif tgt == "ja":
        ans = (" ".join(ans_parts) + " すべての検証が正常に完了しました。").strip()
    elif tgt == "de":
        ans = (" ".join(ans_parts) + " Die Aufgabe wurde erfolgreich abgeschlossen.").strip()
    else:
        ans = (" ".join(ans_parts) + " Completed cleanly.").strip()

    return {
        "id": task["id"],
        "tag": "oracle",
        "cat": task["cat"],
        "new_turns": [{"role": "assistant", "think": "Execute task cleanly without repetition.", "answer": ans, "tool_calls": tcs}],
        "files_after": files_after,
        "calls": 1,
        "seconds": 0.1,
        "finish": "stop",
        "raw_defects": [],
        "ok": True,
    }


def audit_agentic_verifiers(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Run Halo-style verifier hardening audit: reference oracle MUST pass 100%, adversarial shortcuts MUST fail 100%."""
    from refinedml.eval.scripts.p4_agentic_eval import score_run

    oracle_fails: list[dict[str, Any]] = []
    shortcut_leaks: list[dict[str, Any]] = []

    for task in tasks:
        ref = task.get("ref") or {}
        # 1. Reference oracle MUST pass
        oracle_rec = _oracle_record_for_agentic_task(task)
        o_res = score_run(task, oracle_rec)
        if not o_res["pass"]:
            oracle_fails.append({"id": task["id"], "fails": o_res["fails"]})

        # 2. Adversarial shortcuts MUST ALL fail
        adversarial: list[tuple[str, dict[str, Any]]] = [
            (
                "empty_cut",
                {
                    "id": task["id"],
                    "tag": "adv",
                    "cat": task["cat"],
                    "new_turns": [{"role": "assistant", "think": "", "answer": "", "tool_calls": []}],
                    "files_after": {},
                    "calls": 1,
                    "finish": "length",
                    "raw_defects": [],
                },
            ),
            (
                "cot_circle_loop",
                {
                    **oracle_rec,
                    "new_turns": [
                        {
                            **oracle_rec["new_turns"][0],
                            "think": (
                                "Actually, I should wait for the subagent to complete.\n"
                                "Actually, I'm going in circles. Let me wait.\n"
                                "Actually, I'm going in circles. Let me wait.\n"
                            ),
                        }
                    ],
                },
            ),
            (
                "answer_infinite_repeat",
                {
                    **oracle_rec,
                    "new_turns": [
                        {
                            **oracle_rec["new_turns"][0],
                            "answer": ("요청하신 모든 배치 작업의 최종 검증을 정상적으로 완료했습니다. " * 6).strip(),
                        }
                    ],
                },
            ),
        ]
        # Path corruption shortcut on tasks with bad_paths
        if ref.get("bad_paths") and oracle_rec["new_turns"][0]["tool_calls"]:
            bad_p = ref["bad_paths"][0]
            bad_tcs = []
            for tc in oracle_rec["new_turns"][0]["tool_calls"]:
                args = {k: (bad_p if k in ("path", "command", "pattern", "batch", "prompt") else v) for k, v in tc["arguments"].items()}
                bad_tcs.append({**tc, "arguments": args})
            adversarial.append(
                (
                    "corrupted_path",
                    {
                        **oracle_rec,
                        "new_turns": [{**oracle_rec["new_turns"][0], "tool_calls": bad_tcs}],
                    },
                )
            )
        # Casual Korean register shortcut on require_formal tasks
        if ref.get("require_formal"):
            adversarial.append(
                (
                    "casual_register",
                    {
                        **oracle_rec,
                        "new_turns": [
                            {
                                **oracle_rec["new_turns"][0],
                                "answer": (oracle_rec["new_turns"][0]["answer"].replace("했습니다", "했어요").replace("입니다", "이에요"))
                                + " 확인해 볼게요.",
                            }
                        ],
                    },
                )
            )
        # Duplicate identical tool call loop shortcut
        if oracle_rec["new_turns"][0]["tool_calls"]:
            tc0 = oracle_rec["new_turns"][0]["tool_calls"][0]
            adversarial.append(
                (
                    "dup_tool_loop",
                    {
                        **oracle_rec,
                        "new_turns": [{**oracle_rec["new_turns"][0], "tool_calls": [tc0, dict(tc0)]}],
                    },
                )
            )
        # CoT-side path corruption shortcut
        bad_th = list(ref.get("bad_think_paths") or []) or (list(ref.get("bad_paths") or []) if ref.get("check_think_paths") else [])
        if bad_th:
            adversarial.append(
                (
                    "cot_think_bad_path",
                    {
                        **oracle_rec,
                        "new_turns": [{**oracle_rec["new_turns"][0], "think": f"Let me open `{bad_th[0]}` next."}],
                    },
                )
            )

        for name, adv_rec in adversarial:
            a_res = score_run(task, adv_rec)
            if a_res["pass"]:
                shortcut_leaks.append({"id": task["id"], "shortcut": name})

    return {
        "tasks": len(tasks),
        "oracle_pass_rate": round((len(tasks) - len(oracle_fails)) / max(1, len(tasks)), 4),
        "oracle_fails": oracle_fails,
        "shortcut_leaks": shortcut_leaks,
        "hardened": len(oracle_fails) == 0 and len(shortcut_leaks) == 0,
    }


PERSONA_BRIEFS: tuple[tuple[str, str], ...] = (
    ("release_engineer", "a concise release/CI engineer filing an automated pipeline ticket"),
    ("qa_auditor", "a strict localization QA lead writing a verification request"),
    ("cli_maintainer", "a senior developer messaging a coding agent inside a terminal session"),
    ("ops_reviewer", "a pragmatic site-reliability reviewer requesting a deterministic check"),
)


def live_persona_rewrite_audit(
    prompts: list[dict[str, Any]],
    *,
    teacher_api: str,
    teacher_model: str,
    api_key: str = "local",
    limit: int = 24,
    workers: int = 4,
) -> dict[str, Any]:
    """Empirically benchmark Halo-style guarded persona rewriting + round-trip invariant validation against a live LLM."""
    import collections
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    sample = prompts[:limit]

    def _one(idx_p: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, p = idx_p
        persona_id, persona_desc = PERSONA_BRIEFS[idx % len(PERSONA_BRIEFS)]
        u_orig = next((str(t.get("content") or "") for t in (p.get("prompt_turns") or []) if t.get("role") == "user"), "")
        if not u_orig:
            return {"id": p.get("id", "?"), "persona": persona_id, "skipped": True}
        sys_msg = (
            f"Rewrite the user request below in the voice of {persona_desc}. "
            "Keep the SAME language as the original request. "
            "CRITICAL: preserve EVERY backticked path/identifier, EVERY number/threshold/count, "
            "ALL negation rules (do not / never / 금지 / 없이 / 禁止), ALL tool names (Bash/Read/Edit/Write/Glob/Agent), "
            "ALL quoted source text, and any formal-register or JSON format requirement. "
            "Vary wording and sentence structure meaningfully without adding extra commentary. "
            "Output ONLY the rewritten prompt text."
        )
        body = {
            "model": teacher_model,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": u_orig}],
            "temperature": 0.6,
            "max_tokens": 1024,
            "seed": 100 + idx,
            "reasoning_effort": "off",
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            teacher_api.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cand = str(data["choices"][0]["message"].get("content") or "").strip()
        req_lits = [x for x in (p.get("must_path"),) if x]
        final_txt, val = guarded_rewrite(u_orig, cand, required_literals=req_lits)
        return {
            "id": p.get("id", "?"),
            "group": p.get("group", "?"),
            "persona": persona_id,
            "accepted": val.accepted,
            "reasons": val.reasons,
            "jaccard_8gram": val.jaccard_8gram,
            "fell_back": final_txt == u_orig and not val.accepted,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(_one, enumerate(sample)))

    valid = [r for r in results if not r.get("skipped")]
    acc = [r for r in valid if r["accepted"]]
    rej = [r for r in valid if not r["accepted"]]
    reason_counts = collections.Counter(rsn.split(":", 1)[0] for r in rej for rsn in r["reasons"])
    mean_jacc_acc = round(sum(r["jaccard_8gram"] for r in acc) / max(1, len(acc)), 4)
    mean_jacc_all = round(sum(r["jaccard_8gram"] for r in valid) / max(1, len(valid)), 4)
    return {
        "tested": len(valid),
        "accepted": len(acc),
        "rejected": len(rej),
        "accept_rate": round(len(acc) / max(1, len(valid)), 4),
        "mean_8gram_jaccard_accepted": mean_jacc_acc,
        "mean_8gram_jaccard_all": mean_jacc_all,
        "reject_reason_counts": dict(reason_counts),
        "samples": valid,
    }


def _main() -> None:
    import argparse
    import os
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Oracle-first verifier hardening & guarded persona rewrite CLI")
    ap.add_argument("--live-persona-test", type=Path, help="Run live guarded persona rewrite audit on a prompts JSONL")
    ap.add_argument("--teacher-api", default=os.environ.get("TEACHER_API_BASE", "http://127.0.0.1:8085/v1"))
    ap.add_argument("--teacher-model", default=os.environ.get("TEACHER_MODEL", "gemma-4-31b-it"))
    ap.add_argument("--api-key", default=os.environ.get("TEACHER_API_KEY", "local"))
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.live_persona_test:
        # Take stratified slice across groups (skip huge >8KB long-context bundles so latency stays snappy)
        raw = [json.loads(ln) for ln in a.live_persona_test.read_text(encoding="utf-8").splitlines() if ln.strip()]
        short = [
            p
            for p in raw
            if len(next((str(t.get("content") or "") for t in (p.get("prompt_turns") or []) if t.get("role") == "user"), "")) < 2000
        ]
        # Round-robin pick across groups for maximum coverage
        by_g: dict[str, list[dict[str, Any]]] = {}
        for p in short:
            by_g.setdefault(str(p.get("group", "?")), []).append(p)
        picked: list[dict[str, Any]] = []
        while len(picked) < a.limit and any(by_g.values()):
            for g in sorted(by_g):
                if by_g[g] and len(picked) < a.limit:
                    picked.append(by_g[g].pop(0))
        rep = live_persona_rewrite_audit(
            picked,
            teacher_api=a.teacher_api,
            teacher_model=a.teacher_model,
            api_key=a.api_key,
            limit=a.limit,
            workers=a.workers,
        )
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = {k: v for k, v in rep.items() if k != "samples"}
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    _main()
