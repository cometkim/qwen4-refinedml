"""Variance-aware `pass@k` difficulty filtering & straggler trimming for DPO / RLVR rollout pools.

Implements the data-curation recipe from `vsourirajan03/halo-gemma4-ft` (§2 "Difficulty filtering and training data mix"):
  - Computes unbiased `pass@k` estimator: 1 - C(n - c, k) / C(n, k) per prompt and per subdomain.
  - Computes Bernoulli reward variance `p(1 - p)` (peaks at p = 0.5, zero at all-fail 0/n and all-pass n/n).
  - Separates prompts into:
      * `frontier` (1..max_pass out of n, weighted by Bernoulli variance `p(1 - p)`): maximal on-policy DPO/RL signal.
      * `all_fail` (0/n): zero on-policy advantage; eligible ONLY for teacher-edited / minimal-edit rescue (e.g. Gemma-4).
      * `all_pass` (n/n): zero advantage; dropped to save training & judging compute.
      * `straggler`: dropped when median completion length exceeds `max_median_tokens` (prevents noisy truncated credit
        assignment and async rollout tail latency).
"""

from __future__ import annotations

import collections
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) pass@k estimator: 1 - comb(n - c, k) / comb(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def bernoulli_variance(p: float) -> float:
    """Bernoulli outcome variance p(1 - p), peaking at 0.25 when p = 0.5."""
    p_clamped = max(0.0, min(1.0, float(p)))
    return p_clamped * (1.0 - p_clamped)


def estimate_rollout_tokens(rollout: dict[str, Any]) -> int:
    """Estimate completion token count from explicit usage field or text length (~3.2 chars/tok)."""
    ct = rollout.get("completion_tokens")
    if isinstance(ct, (int, float)) and ct > 0:
        return int(ct)
    text_len = len(rollout.get("think") or "") + len(rollout.get("answer") or "")
    for tc in rollout.get("tool_calls") or []:
        text_len += len(str(tc.get("name") or "")) + len(str(tc.get("arguments") or ""))
    return max(1, round(text_len / 3.2))


@dataclass
class PromptDifficultyStats:
    id: str
    group: str
    is_multiturn: bool
    n: int
    c: int
    pass_rate: float
    pass_at_1: float
    pass_at_k: float
    variance: float
    median_tokens: int
    bucket: str  # "frontier" | "all_fail" | "all_pass" | "straggler" | "above_cap"
    keep_for_onpolicy: bool
    recommended_repeats: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_prompt_difficulty(
    prompt: dict[str, Any],
    rollouts: list[dict[str, Any]],
    *,
    single_turn_max_pass_frac: float = 0.875,  # 7/8
    multi_turn_max_pass_frac: float = 0.50,  # 4/8 (tighter filter for expensive multi-turn tool rollouts)
    max_median_tokens: int = 24000,
    max_repeats: int = 3,
) -> PromptDifficultyStats:
    """Classify one prompt's rollout pool using Halo-style variance-aware pass@k rules."""
    n = len(rollouts)
    c = sum(1 for r in rollouts if r.get("rule_ok"))
    p = (c / n) if n > 0 else 0.0
    var = bernoulli_variance(p)
    toks = [estimate_rollout_tokens(r) for r in rollouts] if rollouts else [0]
    med_tok = round(statistics.median(toks))

    turns = prompt.get("prompt_turns") or prompt.get("turns") or []
    is_multiturn = bool(prompt.get("expect_tool") or prompt.get("tools") or len(turns) > 2)
    max_frac = multi_turn_max_pass_frac if is_multiturn else single_turn_max_pass_frac

    if med_tok > max_median_tokens:
        bucket = "straggler"
        keep = False
    elif c == 0:
        bucket = "all_fail"
        keep = False
    elif c >= n:
        bucket = "all_pass"
        keep = False
    elif p > max_frac:
        bucket = "above_cap"
        keep = False
    else:
        bucket = "frontier"
        keep = True

    # Allocate repeats in [1, max_repeats] proportional to Bernoulli variance (max 0.25 at p = 0.5)
    repeats = max(1, min(max_repeats, round((var / 0.25) * max_repeats))) if keep else 0

    return PromptDifficultyStats(
        id=str(prompt.get("id", "?")),
        group=str(prompt.get("group", "unknown")),
        is_multiturn=is_multiturn,
        n=n,
        c=c,
        pass_rate=round(p, 4),
        pass_at_1=round(unbiased_pass_at_k(n, c, 1), 4),
        pass_at_k=round(unbiased_pass_at_k(n, c, n), 4),
        variance=round(var, 4),
        median_tokens=med_tok,
        bucket=bucket,
        keep_for_onpolicy=keep,
        recommended_repeats=repeats,
    )


def summarize_rollout_pool(
    prompts_by_id: dict[str, dict[str, Any]],
    rollout_records: list[dict[str, Any]],
    *,
    single_turn_max_pass_frac: float = 0.875,
    multi_turn_max_pass_frac: float = 0.50,
    max_median_tokens: int = 24000,
    max_repeats: int = 3,
) -> dict[str, Any]:
    """Compute full subdomain & global pass@k difficulty report over a rollout pool."""
    rows: list[PromptDifficultyStats] = []
    by_group: dict[str, list[PromptDifficultyStats]] = collections.defaultdict(list)
    for rec in rollout_records:
        pid = str(rec.get("id", ""))
        p = prompts_by_id.get(pid)
        if not p:
            continue
        st = score_prompt_difficulty(
            p,
            rec.get("rollouts") or [],
            single_turn_max_pass_frac=single_turn_max_pass_frac,
            multi_turn_max_pass_frac=multi_turn_max_pass_frac,
            max_median_tokens=max_median_tokens,
            max_repeats=max_repeats,
        )
        rows.append(st)
        by_group[st.group].append(st)

    def _agg(items: list[PromptDifficultyStats]) -> dict[str, Any]:
        if not items:
            return {"count": 0}
        buckets = collections.Counter(x.bucket for x in items)
        return {
            "count": len(items),
            "k": max(x.n for x in items),
            "mean_pass1": round(sum(x.pass_at_1 for x in items) / len(items), 4),
            "mean_passk": round(sum(x.pass_at_k for x in items) / len(items), 4),
            "mean_variance": round(sum(x.variance for x in items) / len(items), 4),
            "frontier": buckets["frontier"],
            "all_fail": buckets["all_fail"],
            "all_pass": buckets["all_pass"],
            "above_cap": buckets["above_cap"],
            "straggler": buckets["straggler"],
            "weighted_rows": sum(x.recommended_repeats for x in items),
        }

    return {
        "overall": _agg(rows),
        "by_group": {g: _agg(items) for g, items in sorted(by_group.items())},
        "items": [r.to_dict() for r in rows],
    }
