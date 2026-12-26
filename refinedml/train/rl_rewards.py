"""Deterministic, wrapper-invariant verifiable rewards & pilot prompt builder for Stage 2 RL (GSPO / OAPL).

Design principles:
  - Zero benchmark-wrapper hacking: harmless chat wrappers (`**Translation:**`, trailing notes) are NEVER
    penalized in the translation quality reward (stripped strictly before reference chrF scoring).
  - Targets empirically observed real weaknesses only:
      1. Other-script leakage & untranslated English / mixed-script words in non-Latin answers
      2. Prose & CoT repetition loops and budget-truncation stalls (including Japanese pp=0 prose loops)
      3. Transliteration / SFX accuracy on held-out-clean training prompts
      4. Verbatim file-path preservation & non-collapsed CoT on general/agentic anchors
  - 100% contamination-free: samples exclusively from verified `data_r5/` training shards (0 overlap with
    the 18 evaluation benchmarks).
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Reuse battle-tested script & English-leakage detectors from the eval suite.
# Preserve CWD because legacy p4_* scripts call os.chdir() at import time.
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "eval" / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

_ORIG_CWD = os.getcwd()
try:
    from p4_english_slips import NOT_LATIN as _BASE_NOT_LATIN
    from p4_english_slips import SPACED as _BASE_SPACED
    from p4_english_slips import WORD, bare, mixed_words, words_of
    from p4_lang import foreign_where
finally:
    os.chdir(_ORIG_CWD)

NOT_LATIN_EXT = set(_BASE_NOT_LATIN) | {"uk", "el"}
SPACED_EXT = {
    **_BASE_SPACED,
    "uk": "\u0400-\u052f",
    "el": "\u0370-\u03ff",
}
_SPACELESS_LANGS = {"ja", "zh", "th"}
_SENT_SPLIT = re.compile(r"[.!?\u3002\uff01\uff1f\n]+")
_PATH_RE = re.compile(r"`([^`\n]{3,160}[/\\][^`\n]{1,160})`")


def strip_harmless_wrapper(text: str) -> str:
    """Strip optional leading heading line (`**Translation:**` / `Aquí tienes...\n\n---`) or trailing notes section
    before semantic scoring so the RL reward measures actual translation quality without hacking chat wrappers.
    """
    s = (text or "").strip()
    if not s:
        return ""
    # 1. Strip single leading preamble line (and optional horizontal-rule divider immediately after it)
    lines = s.splitlines()
    if len(lines) >= 2 and len(lines[0].strip()) < 110:
        l0 = lines[0].strip()
        if l0.endswith((":", "\uff1a")) or (l0.startswith("**") and l0.endswith("**")):
            rest = "\n".join(lines[1:]).strip()
            rest = re.sub(r"^(?:---+|\*{3,})\s*\n+", "", rest).strip()
            if rest:
                s = rest
    # 2. Cut trailing notes/commentary section (bare horizontal rule only when substantial body precedes it)
    m_notes = re.search(
        r"\n\s*(?:(?:---+|\*{3,})\s*\n\s*)?(?:###+\s*(?:Notes|Translation|Key|참고|메모|주석|注|解説)"
        r"|\*\*(?:Notes|Translation [Nn]otes|Key|참고|해설|注釈)[^*\n]*\*\*)",
        s,
    )
    if m_notes and m_notes.start() >= 4:
        s = s[: m_notes.start()].strip()
    m_hr = re.search(r"\n\s*(?:---+|\*{3,})\s*\n", s)
    if m_hr and m_hr.start() >= 60:
        s = s[: m_hr.start()].strip()
    s = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", s).strip()
    return s


def detect_repetition_loop(answer: str, think: str = "") -> tuple[bool, str]:
    """Detect word n-gram, CJK/spaceless char n-gram, or sentence-level repetition loops."""
    for label, txt in (("ans", answer or ""), ("think", think or "")):
        if not txt:
            continue
        # 1. Word 6-gram repeats >= 4 (spaced languages & CoT)
        toks = re.findall(r"\S+", txt)
        if len(toks) >= 24:
            ngrams = Counter(tuple(toks[i : i + 6]) for i in range(len(toks) - 5))
            if ngrams and ngrams.most_common(1)[0][1] >= 4:
                return True, f"{label}_word6_rep>={ngrams.most_common(1)[0][1]}"
        # 2. Non-whitespace char 28-gram repeats >= 4 (catches Japanese/Chinese/Thai prose loops)
        compact = re.sub(r"\s+", "", txt)
        if len(compact) >= 120:
            step = 4
            cgrams = Counter(compact[i : i + 28] for i in range(0, len(compact) - 27, step))
            if cgrams and cgrams.most_common(1)[0][1] >= 4:
                return True, f"{label}_char28_rep>={cgrams.most_common(1)[0][1]}"
        # 3. Exact repeated sentences >= 3 in answer (catches ja-clean pp0 sentence loops)
        if label == "ans":
            sents = [re.sub(r"\s+", " ", p).strip() for p in _SENT_SPLIT.split(txt)]
            sents = [p for p in sents if len(p) >= 14]
            if sents:
                sc = Counter(sents)
                if sc.most_common(1)[0][1] >= 3:
                    return True, f"ans_sent_rep>={sc.most_common(1)[0][1]}"
    return False, ""


def _mixed_words_ext(text: str, tgt: str) -> list[str]:
    if tgt in _BASE_SPACED:
        return mixed_words(text, tgt)
    if tgt not in SPACED_EXT:
        return []
    own = re.compile("[" + SPACED_EXT[tgt] + "]+")
    out = []
    for raw_tok in re.findall(r"[^\s{}()\"'“”«»*/·|]+", bare(text)):
        if raw_tok.startswith("#"):
            continue
        for tok in re.split(r"[-\u2013\u2014]+", raw_tok):
            if own.search(tok) and re.search(r"[A-Za-z]{2,}", tok):
                out.append(tok)
    return out


def extract_prompt_paths(prompt_turns: list[dict[str, Any]]) -> list[str]:
    """Extract backticked file/directory paths from user & tool prompt turns for verbatim preservation checks."""
    found: list[str] = []
    seen: set[str] = set()
    for t in prompt_turns:
        if t.get("role") not in ("user", "tool"):
            continue
        txt = str(t.get("content") or "")
        for m in _PATH_RE.findall(txt):
            p = m.strip()
            if p and p not in seen and not p.startswith("http"):
                seen.add(p)
                found.append(p)
    return found


def _sentence_chrf(hyp: str, ref: str) -> float:
    import sacrebleu

    if not hyp.strip() or not ref.strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref]).score)


def score_rollout(prompt_rec: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score one candidate rollout for a pilot prompt.

    Returns dict with keys: `reward` (float in [0, 1]), `passed` (bool), `reasons` (list[str]), `metrics` (dict).
    """
    slice_name = str(prompt_rec.get("slice", "trans_high"))
    effort = str(prompt_rec.get("effort", "high"))
    tgt = prompt_rec.get("lang")
    ref = str(prompt_rec.get("reference") or "")
    prompt_turns = prompt_rec.get("prompt_turns") or []
    user_text = "\n".join(str(t.get("content") or "") for t in prompt_turns if t.get("role") == "user")
    user_words = {w.lower() for w in WORD.findall(user_text)}

    answer = str(rollout.get("answer") or "")
    think = str(rollout.get("think") or "")
    tool_calls = rollout.get("tool_calls") or []
    finish = str(rollout.get("finish") or "")
    rtok = int(rollout.get("reasoning_tokens") or 0)

    reasons: list[str] = []
    metrics: dict[str, Any] = {"rtok": rtok, "ans_chars": len(answer)}

    # Universal reliability gates
    if finish not in ("stop", "tool_calls") and not (
        slice_name == "preserve" and finish == "length" and answer.strip()
    ):
        reasons.append(f"bad_finish:{finish or 'none'}")
    if not answer.strip() and not tool_calls:
        reasons.append("empty_output")
    if "</think>" in answer or "<think>" in answer:
        reasons.append("stray_think_tag")
    looped, loop_why = detect_repetition_loop(answer, think)
    if looped:
        reasons.append(f"loop:{loop_why}")

    if slice_name in ("trans_high", "translit", "ja_conv_pp0"):
        body = strip_harmless_wrapper(answer) if slice_name in ("trans_high", "translit") else answer
        if not body.strip():
            reasons.append("empty_body")
        if tgt:
            f_runs = [r for r in foreign_where(body, tgt, user_text) if len(r) >= 2]
            metrics["foreign_runs"] = len(f_runs)
            if f_runs:
                reasons.append(f"other_script:{f_runs[0][:24]}")
            if tgt in NOT_LATIN_EXT:
                # For translations into non-Latin scripts, do NOT whitelist every English source word — only allow
                # lowercase Latin words that legitimately appear in the clean reference (or user text for ja_conv).
                ref_words = {w.lower() for w in WORD.findall(bare(ref))}
                allowed_latin = (user_words | ref_words) if slice_name == "ja_conv_pp0" else ref_words
                en_slips = sorted(words_of(body, allowed_latin))
                mx = _mixed_words_ext(body, tgt)
                metrics["en_slips"] = len(en_slips)
                metrics["mixed_words"] = len(mx)
                if en_slips:
                    reasons.append(f"en_leak:{en_slips[0]}")
                if mx:
                    reasons.append(f"mixed_word:{mx[0][:24]}")

        if reasons:
            return {"reward": 0.0, "passed": False, "reasons": reasons, "metrics": metrics}

        if slice_name == "ja_conv_pp0":
            # Pure binary RLVR for Japanese pp=0 prose purity & non-repetition
            return {"reward": 1.0, "passed": True, "reasons": [], "metrics": metrics}

        # Wrapper-invariant semantic fidelity bonus in [0.50, 1.00]
        if ref.strip():
            chrf = _sentence_chrf(body, ref)
            metrics["stripped_chrf"] = round(chrf, 2)
            # Soft linear scaling on [30, 80] -> [0.50, 1.00]; clean answers always beat any failed rollout (0.0)
            bonus = max(0.0, min(1.0, (chrf - 30.0) / 50.0))
            reward = round(0.50 + 0.50 * bonus, 4)
        else:
            reward = 1.0
        return {"reward": reward, "passed": True, "reasons": [], "metrics": metrics}

    if slice_name == "preserve":
        # Genuine empty-think collapse on high/xhigh reasoning prompts (allow concise final-summary thinking >=1 word)
        if effort in ("high", "xhigh") and not think.strip():
            reasons.append(f"cot_collapsed:rtok={rtok}")
        # Verbatim path preservation check: if a basename from prompt paths appears in output/tools,
        # verify no corrupted/mangled variant replaced it when the full path is referenced.
        prompt_paths = extract_prompt_paths(prompt_turns)
        if prompt_paths:
            out_blob = answer + "\n" + json.dumps(tool_calls, ensure_ascii=False)
            for pp in prompt_paths:
                base = pp.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                # Only flag if the exact path is missing while another path with the same basename was invented
                if (
                    len(base) >= 5
                    and base in out_blob
                    and "/" in pp
                    and pp not in out_blob
                    and re.search(r"[^\s`\"']/" + re.escape(base), out_blob)
                ):
                    reasons.append(f"path_mutated:{pp[:48]}")
                    break
        if reasons:
            return {"reward": 0.0, "passed": False, "reasons": reasons, "metrics": metrics}
        return {"reward": 1.0, "passed": True, "reasons": [], "metrics": metrics}

    raise ValueError(f"Unknown RL pilot slice: {slice_name}")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_prompt_and_ref(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    turns = row.get("turns") or []
    # Find last assistant turn as reference; everything before it is prompt_turns
    last_a = -1
    for i in range(len(turns) - 1, -1, -1):
        if turns[i].get("role") == "assistant":
            last_a = i
            break
    if last_a <= 0:
        return [], ""
    prompt_turns = turns[:last_a]
    ref = str(turns[last_a].get("answer") or turns[last_a].get("content") or "")
    return prompt_turns, ref


def _stratified_sample_by_lang(
    rows: list[dict[str, Any]], n: int, rng: random.Random, *, preferred_langs: set[str] | None = None
) -> list[dict[str, Any]]:
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        lg = str(r.get("lang") or "unk")
        if preferred_langs is not None and lg not in preferred_langs:
            continue
        by_lang.setdefault(lg, []).append(r)
    for v in by_lang.values():
        rng.shuffle(v)
    picked: list[dict[str, Any]] = []
    langs = sorted(by_lang)
    while len(picked) < n and any(by_lang[lg] for lg in langs):
        for lg in langs:
            if by_lang[lg] and len(picked) < n:
                picked.append(by_lang[lg].pop())
    return picked


def build_pilot_prompts(
    data_dir: Path,
    out_path: Path,
    *,
    n_trans: int = 96,
    n_ja: int = 48,
    n_translit: int = 48,
    n_preserve: int = 32,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a balanced, contamination-free Stage 2 RL pilot prompt set from verified `data_r5/` shards."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(row: dict[str, Any], *, slice_name: str, effort: str, presence_penalty: float, max_tokens: int) -> None:
        rid = str(row["id"])
        if rid in seen_ids:
            return
        pt, ref = _extract_prompt_and_ref(row)
        if not pt:
            return
        seen_ids.add(rid)
        prompts.append(
            {
                "id": f"rlp-{slice_name}-{rid}",
                "source_id": rid,
                "slice": slice_name,
                "lang": row.get("lang"),
                "effort": effort,
                "tools": row.get("tools", False),
                "presence_penalty": presence_penalty,
                "max_tokens": max_tokens,
                "prompt_turns": pt,
                "reference": ref,
            }
        )

    # 1. Multilingual high-effort translations (weighted toward non-Latin & Euro6 where real language/high gaps live)
    core_rows = (
        _load_jsonl(data_dir / "core_translation" / "05_r5_curated_core_high.jsonl")
        + _load_jsonl(data_dir / "core_translation" / "05_r5_starved_core_high.jsonl")
        + _load_jsonl(data_dir / "euro6_multilingual" / "05_r5_starved_euro6_high.jsonl")
    )
    # Exclude ->en from trans_high slice so 100% of trans_high prompts target non-English languages
    non_en_langs = {str(r.get("lang")) for r in core_rows if r.get("lang") and r.get("lang") != "en"}
    for r in _stratified_sample_by_lang(core_rows, n_trans, rng, preferred_langs=non_en_langs):
        _add(r, slice_name="trans_high", effort="high", presence_penalty=0.0, max_tokens=2048)

    # 2. Japanese pp=0 conversational anti-loop & script purity
    ja_rows = _load_jsonl(data_dir / "core_translation" / "05_r5_ja_clean_conv.jsonl")
    rng.shuffle(ja_rows)
    for r in ja_rows[:n_ja]:
        _add(r, slice_name="ja_conv_pp0", effort="off", presence_penalty=0.0, max_tokens=1536)

    # 3. Transliteration & SFX (half high, half off)
    tl_high = _load_jsonl(data_dir / "transliteration_sfx" / "05_r5_curated_translit_high.jsonl")
    tl_off = _load_jsonl(data_dir / "transliteration_sfx" / "05_r5_curated_translit_off.jsonl")
    for r in _stratified_sample_by_lang(tl_high, n_translit // 2, rng):
        _add(r, slice_name="translit", effort="high", presence_penalty=0.0, max_tokens=1536)
    for r in _stratified_sample_by_lang(tl_off, n_translit - n_translit // 2, rng):
        _add(r, slice_name="translit", effort="off", presence_penalty=0.0, max_tokens=1024)

    # 4. General & agentic preservation anchors (kept short enough for clean 2K-3K rollouts)
    gen_rows = [
        r
        for r in _load_jsonl(data_dir / "capability_anchors" / "05_r5_preserve_general_kl.jsonl")
        if r.get("effort") in ("high", "xhigh")
    ]
    ag_rows = [
        r
        for r in _load_jsonl(data_dir / "tool_calling_batch" / "05_r5_preserve_agentic_kl.jsonl")
        if len(json.dumps(r.get("turns") or [], ensure_ascii=False)) < 16000
    ]
    rng.shuffle(gen_rows)
    rng.shuffle(ag_rows)
    n_ag = min(len(ag_rows), n_preserve // 2)
    n_gen = n_preserve - n_ag
    for r in gen_rows[:n_gen]:
        _add(r, slice_name="preserve", effort=str(r.get("effort") or "high"), presence_penalty=0.0, max_tokens=2048)
    for r in ag_rows[:n_ag]:
        _add(r, slice_name="preserve", effort=str(r.get("effort") or "high"), presence_penalty=0.0, max_tokens=2048)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    return prompts
