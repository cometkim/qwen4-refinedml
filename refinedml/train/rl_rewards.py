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
_SENT_SPLIT = re.compile(r"[.!?\u3002\uff1f\uff01\n]+")
_PATH_RE = re.compile(r"`([^`\n]{3,160}[/\\][^`\n]{1,160})`")
_PLACEHOLDER_RE = re.compile(r"(?:\\[CVNIGP]\[\d+\]|%[-+0-9.]*[sdif]|(?<!\{)\{[a-zA-Z_][a-zA-Z0-9_]{0,30}\}(?!\}))")
_THINK_ECHO_RE = re.compile(
    r"(?:^|\n)\s*(?:Wait\s*[\u2014\u2013\-:]\s*I\s+need\s+to\s+re-?check|Let\s+me\s+double-?check\s+the\s+path|"
    r"Wait,\s*let\s+me\s+check\s+again)",
    re.I,
)
_THINK_HESITATION_RE = re.compile(
    r"(?:^|\n)\s*Let\s+me\s+(?:now\s+)?(?:write|apply|save|proceed|do\s+this|finish|output|start\s+writing|create\s+the\s+file)\b",
    re.I,
)
BASALT_BUDGET_CUTOFF_MARKER = "I have thought about this long enough; time to give my answer."
_PLAIN_ID_OR_PATH_RE = re.compile(r"^[A-Za-z0-9_./:@\\\-]+$")
_NON_TRANSLATABLE_JSON_KEYS = frozenset(
    {"id", "key", "keys", "path", "file_path", "speaker_id", "code", "tag", "type", "lang", "locale", "sha", "hash", "url"}
)
_GLUED_MIXED_RX = re.compile(
    r"(?:[A-Za-z]{2,}[\u0370-\u03ff\u0400-\u052f]{2,}|[\u0370-\u03ff\u0400-\u052f]{2,}[A-Za-z]{2,})"
)
_UK_RU_ONLY_RX = re.compile(r"[ыэъёЫЭЪЁ]")
_KNOWN_TRANSLIT_TRAPS: tuple[tuple[str, str], ...] = (
    ("saga", "서가"),
    ("grimoire", "그리모와르"),
    ("グリモワール", "그리모와르"),
    ("revenant", "리버넌트"),
    ("berserker", "베르세르커"),
    ("chiaroscuro", "키아로스크로"),
    ("ザアザア", "자아자아"),
)

try:
    from p4_lang import _load_zh_simp_only as _load_simp_hanzi

    _SIMP_HANZI: set[str] = _load_simp_hanzi()
except Exception:
    _SIMP_HANZI = set()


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
    """Detect word n-gram, CJK/spaceless char n-gram, sentence-level, or think-echo repetition loops.

    Never penalizes healthy long reasoning — strictly detects genuine repetitive loops/tics.
    """
    if think:
        echo_hits = len(_THINK_ECHO_RE.findall(think))
        if echo_hits >= 5:
            return True, f"think_open_echo>={echo_hits}"
        hes_hits = len(_THINK_HESITATION_RE.findall(think))
        if hes_hits >= 8:
            return True, f"think_hesitation>={hes_hits}"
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


def _missing_placeholders(source_text: str, output_text: str) -> list[str]:
    """Return structural placeholders/RPG control codes present in source/prompt but dropped from output."""
    src_ph = set(_PLACEHOLDER_RE.findall(source_text or ""))
    if not src_ph:
        return []
    return sorted(ph for ph in src_ph if ph not in (output_text or ""))


def _detect_translit_traps(user_text: str, body: str, ref: str) -> list[str]:
    """Detect known literal-transliteration traps when source contains the trigger and clean reference avoids it."""
    u_low = (user_text or "").casefold()
    hits: list[str] = []
    for src_trig, bad_ko in _KNOWN_TRANSLIT_TRAPS:
        if src_trig.casefold() in u_low and bad_ko in body and bad_ko not in (ref or ""):
            hits.append(f"{src_trig}->{bad_ko}")
    return hits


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


def _find_mutated_path(prompt_turns: list[dict[str, Any]], answer: str, tool_calls: list[dict[str, Any]]) -> str | None:
    """Return the first backticked prompt path whose parent directory was mutated in answer or tool calls."""
    prompt_paths = extract_prompt_paths(prompt_turns)
    if not prompt_paths:
        return None
    out_blob = (answer or "") + "\n" + json.dumps(tool_calls or [], ensure_ascii=False)
    for pp in prompt_paths:
        base = pp.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if (
            len(base) >= 5
            and base in out_blob
            and "/" in pp
            and pp not in out_blob
            and re.search(r"[^\s`\"']/" + re.escape(base), out_blob)
        ):
            return pp
    return None


def _collect_json_translatable_strings(obj: Any, out: list[str], *, parent_key: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            if ks in _NON_TRANSLATABLE_JSON_KEYS:
                continue
            _collect_json_translatable_strings(v, out, parent_key=ks)
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_translatable_strings(item, out, parent_key=parent_key)
    elif isinstance(obj, str):
        s = obj.strip()
        if not s:
            return
        # Skip short pure-ASCII keys/paths/IDs so structured JSON metadata never false-positives
        if len(s) < 48 and _PLAIN_ID_OR_PATH_RE.fullmatch(s):
            return
        out.append(s)


def _extract_batch_eval_text(answer: str, tool_calls: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Extract translated payload text from `Write`/`Edit` tool calls (and answer) plus any JSON syntax errors."""
    pieces: list[str] = []
    errors: list[str] = []
    for tc in tool_calls or []:
        fn = str(tc.get("name") or "")
        args = tc.get("arguments")
        if isinstance(args, str):
            errors.append(f"invalid_tool_args_json:{fn or 'tool'}")
            continue
        if not isinstance(args, dict):
            continue
        if fn in ("Write", "Edit"):
            content = args.get("content") if fn == "Write" else args.get("new_string")
            fp = str(args.get("file_path") or args.get("path") or "")
            if not isinstance(content, str) or not content.strip():
                continue
            cs = content.strip()
            if fp.endswith(".json") or cs.startswith(("{", "[")):
                try:
                    parsed = json.loads(cs)
                except json.JSONDecodeError:
                    errors.append(f"invalid_json_payload:{(fp or fn)[:32]}")
                    pieces.append(cs)
                else:
                    _collect_json_translatable_strings(parsed, pieces)
            else:
                pieces.append(cs)
    if pieces:
        if answer and answer.strip():
            pieces.append(answer.strip())
        return "\n".join(pieces), errors
    return answer or "", errors


def _sentence_chrf(hyp: str, ref: str) -> float:
    import sacrebleu

    if not hyp.strip() or not ref.strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref]).score)


def score_rollout(prompt_rec: dict[str, Any], rollout: dict[str, Any], *, reinforced: bool = False) -> dict[str, Any]:
    """Deterministically score one candidate rollout for a prompt.

    - `reinforced=False` (legacy pilot): binary pass/fail gate in `[0, 1]`.
    - `reinforced=True` (R6 Stage-3 OAPL reinforced verifier): graded penalty hierarchy in `[-1.0, +1.0]` with
      severe loop/stall floor (`-1.00`), script-mixing penalty (`-0.65`), EN/3rd-lang leakage penalty (`-0.45..-0.70`),
      path/placeholder/translit-trap penalty (`-0.75`), and wrapper-stripped MetricX-24 QE quality reward (`[0.50, 1.00]`).
      Never penalizes healthy long CoT or harmless `**Translation:**` chat wrappers.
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
    penalty = 0.0
    hard_loop_floor = False

    # 1. Universal reliability, protocol integrity & heavy loop gates (NEVER penalizes healthy long CoT!)
    if finish not in ("stop", "tool_calls"):
        reasons.append(f"bad_finish:{finish or 'none'}")
        hard_loop_floor = True
    if BASALT_BUDGET_CUTOFF_MARKER in think or BASALT_BUDGET_CUTOFF_MARKER in answer:
        reasons.append("budget_cutoff")
        hard_loop_floor = True
    if not answer.strip() and not tool_calls:
        reasons.append("empty_output")
        penalty += 0.90
    if "</think>" in answer or "<think>" in answer:
        reasons.append("stray_think_tag")
        penalty += 0.75
    if "<tool_call>" in think or "</tool_call>" in think:
        reasons.append("think_tool_call_leak")
        penalty += 0.85
    if prompt_rec.get("expect_no_tool_call") and tool_calls:
        reasons.append("spurious_tool_call")
        penalty += 0.85
    if prompt_rec.get("expect_tool_call") and not tool_calls:
        reasons.append("missing_tool_call")
        penalty += 0.75
    looped, loop_why = detect_repetition_loop(answer, think)
    if looped:
        reasons.append(f"loop:{loop_why}")
        hard_loop_floor = True

    if slice_name in ("trans_high", "trans_long", "translit", "ja_conv_pp0", "batch"):
        is_trans = slice_name in ("trans_high", "trans_long", "translit")
        if slice_name == "batch":
            body, batch_errs = _extract_batch_eval_text(answer, tool_calls)
            for be in batch_errs:
                reasons.append(be)
                penalty += 0.75
            mutated = _find_mutated_path(prompt_turns, answer, tool_calls)
            if mutated is not None:
                reasons.append(f"path_mutated:{mutated[:48]}")
                penalty += 0.75
        else:
            body = strip_harmless_wrapper(answer) if is_trans else answer
        if not body.strip() and not tool_calls:
            reasons.append("empty_body")
            penalty += 0.90
        if tgt and body.strip():
            # 2. Script mixing penalty (문자 혼입 감점)
            f_runs = [r for r in foreign_where(body, tgt, user_text) if len(r) >= 2]
            metrics["foreign_runs"] = len(f_runs)
            if f_runs:
                reasons.append(f"other_script:{f_runs[0][:24]}")
                penalty += 0.65
            if tgt == "ja" and _SIMP_HANZI and any(ch in _SIMP_HANZI for ch in body if ch not in user_text):
                reasons.append("ja_simp_hanzi")
                penalty += 0.65
            if tgt == "uk" and _UK_RU_ONLY_RX.search(body) and not _UK_RU_ONLY_RX.search(user_text):
                reasons.append("uk_ru_letters")
                penalty += 0.65
            glued = _GLUED_MIXED_RX.search(body)
            if glued and glued.group(0) not in user_text:
                reasons.append(f"glued_script:{glued.group(0)[:24]}")
                penalty += 0.65

            # 3. Leakage penalty (누수 감점: untranslated EN on non-Latin + mixed words)
            if tgt in NOT_LATIN_EXT:
                ref_words = {w.lower() for w in WORD.findall(bare(ref))}
                allowed_latin = (user_words | ref_words) if slice_name == "ja_conv_pp0" else ref_words
                en_slips = sorted(words_of(body, allowed_latin))
                mx = _mixed_words_ext(body, tgt)
                metrics["en_slips"] = len(en_slips)
                metrics["mixed_words"] = len(mx)
                if en_slips:
                    reasons.append(f"en_leak:{en_slips[0]}")
                    penalty += 0.45 if len(en_slips) == 1 else 0.70
                if mx:
                    reasons.append(f"mixed_word:{mx[0][:24]}")
                    penalty += 0.65

            # 4. Placeholder / control-code & transliteration-trap penalty (구조·음차 함정 감점)
            if reinforced:
                out_blob = body + "\n" + json.dumps(tool_calls, ensure_ascii=False)
                miss_ph = _missing_placeholders(user_text, out_blob)
                if miss_ph:
                    reasons.append(f"placeholder_lost:{miss_ph[0]}")
                    penalty += 0.75
                traps = _detect_translit_traps(user_text, body, ref)
                if traps:
                    reasons.append(f"translit_trap:{traps[0]}")
                    penalty += 0.75

        if reasons:
            if not reinforced:
                return {"reward": 0.0, "passed": False, "reasons": reasons, "metrics": metrics}
            rew = -1.0 if hard_loop_floor else round(max(-0.65, 0.30 - penalty), 4)
            return {"reward": rew, "passed": False, "reasons": reasons, "metrics": metrics}

        if slice_name in ("ja_conv_pp0", "batch"):
            return {"reward": 1.0, "passed": True, "reasons": [], "metrics": metrics}

        # 5. Wrapper-invariant true translation quality bonus in [0.50, 1.00]:
        # Prefer wrapper-stripped MetricX-24 QE (`metricx_mqm` in [0, 25], lower=better) when scored!
        mqm = rollout.get("metricx_mqm")
        if mqm is not None:
            mqm_f = max(0.0, min(25.0, float(mqm)))
            metrics["metricx_mqm"] = round(mqm_f, 3)
            # Linear quality map: mqm 0 -> 1.00, mqm 5 -> 0.833, mqm 10 -> 0.667, mqm >= 15 -> 0.50
            reward = round(1.0 - min(1.0, mqm_f / 15.0) * 0.50, 4)
        elif ref.strip():
            chrf = _sentence_chrf(body, ref)
            metrics["stripped_chrf"] = round(chrf, 2)
            bonus = max(0.0, min(1.0, (chrf - 30.0) / 50.0))
            reward = round(0.50 + 0.50 * bonus, 4)
        else:
            reward = 1.0
        return {"reward": reward, "passed": True, "reasons": [], "metrics": metrics}

    if slice_name == "preserve":
        if effort in ("high", "xhigh") and not think.strip():
            reasons.append(f"cot_collapsed:rtok={rtok}")
            penalty += 0.75
        mutated = _find_mutated_path(prompt_turns, answer, tool_calls)
        if mutated is not None:
            reasons.append(f"path_mutated:{mutated[:48]}")
            penalty += 0.75
        if reasons:
            if not reinforced:
                return {"reward": 0.0, "passed": False, "reasons": reasons, "metrics": metrics}
            rew = -1.0 if hard_loop_floor else round(max(-0.65, 0.30 - penalty), 4)
            return {"reward": rew, "passed": False, "reasons": reasons, "metrics": metrics}
        return {"reward": 1.0, "passed": True, "reasons": [], "metrics": metrics}

    raise ValueError(f"Unknown RL slice: {slice_name}")


def score_rollout_reinforced(prompt_rec: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper for R6 Stage-3 OAPL reinforced verifier scoring (`[-1.0, +1.0]`)."""
    return score_rollout(prompt_rec, rollout, reinforced=True)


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


def _extract_prompt_and_ref_for_batch(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str, bool]:
    """For structured tool-calling batch rows, target the substantive `Write`/`Edit` turn instead of only the final
    1-sentence confirmation turn. Returns `(prompt_turns, reference, expect_tool_call)`."""
    turns = row.get("turns") or []
    best_idx = -1
    best_len = -1
    for i, t in enumerate(turns):
        if t.get("role") != "assistant":
            continue
        tcs = t.get("tool_calls") or []
        for tc in tcs:
            if tc.get("name") in ("Write", "Edit"):
                args = tc.get("arguments")
                arg_len = len(json.dumps(args, ensure_ascii=False)) if isinstance(args, dict) else len(str(args or ""))
                if arg_len > best_len:
                    best_len = arg_len
                    best_idx = i
    if best_idx > 0:
        ref = str(turns[best_idx].get("answer") or turns[best_idx].get("content") or "")
        return turns[:best_idx], ref, True
    pt, ref = _extract_prompt_and_ref(row)
    return pt, ref, False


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


def build_r6_mopd_prompts(
    t1_dir: Path,
    t2_dir: Path,
    r5_dir: Path,
    out_path: Path,
    *,
    n_t1: int = 168,
    n_t2: int = 168,
    n_t3: int = 144,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build balanced 3-domain on-policy prompt set (`t1`, `t2`, `t3`) for Stage-2 MOPD 3-teacher fusion."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(
        row: dict[str, Any],
        *,
        domain: str,
        slice_name: str,
        effort: str,
        max_tokens: int,
        batch_tool_turn: bool = False,
    ) -> None:
        rid = str(row["id"])
        if rid in seen_ids:
            return
        expect_tc = False
        if batch_tool_turn:
            pt, ref, expect_tc = _extract_prompt_and_ref_for_batch(row)
        else:
            pt, ref = _extract_prompt_and_ref(row)
        if not pt:
            return
        seen_ids.add(rid)
        rec: dict[str, Any] = {
            "id": f"mopd-{domain}-{rid}",
            "source_id": rid,
            "domain": domain,
            "slice": slice_name,
            "lang": row.get("lang"),
            "effort": effort,
            "tools": row.get("tools", False),
            "presence_penalty": 0.0,
            "max_tokens": max_tokens,
            "prompt_turns": pt,
            "reference": ref,
        }
        if expect_tc:
            rec["expect_tool_call"] = True
        prompts.append(rec)

    # Domain t1: Short 22-lang translations + transliteration/SFX + JA clean + light format
    t1_short = (
        _load_jsonl(t1_dir / "core_translation" / "05_r5_curated_core_off.jsonl")
        + _load_jsonl(t1_dir / "core_translation" / "05_r5_starved_core_high.jsonl")
        + _load_jsonl(t1_dir / "euro6_multilingual" / "05_r5_starved_euro6_high.jsonl")
    )
    t1_tr = (
        _load_jsonl(t1_dir / "transliteration_sfx" / "06_t1_translit_off.jsonl")
        + _load_jsonl(t1_dir / "transliteration_sfx" / "06_t1_translit_high.jsonl")
        + _load_jsonl(t1_dir / "transliteration_sfx" / "06_t1_translit_extra_off.jsonl")
    )
    t1_ja = _load_jsonl(t1_dir / "core_translation" / "05_r5_ja_clean_conv.jsonl")
    t1_fmt = _load_jsonl(t1_dir / "core_translation" / "06_t1_format_light_off.jsonl")
    rng.shuffle(t1_ja)
    rng.shuffle(t1_fmt)
    n_t1_tr = int(n_t1 * 0.30)
    n_t1_ja = int(n_t1 * 0.15)
    n_t1_fmt = int(n_t1 * 0.10)
    n_t1_core = n_t1 - n_t1_tr - n_t1_ja - n_t1_fmt
    for idx, r in enumerate(_stratified_sample_by_lang(t1_short, n_t1_core, rng)):
        eff = "high" if (idx % 3 == 0) else "off"
        _add(r, domain="t1", slice_name="trans_high", effort=eff, max_tokens=1536 if eff == "high" else 1024)
    for idx, r in enumerate(_stratified_sample_by_lang(t1_tr, n_t1_tr, rng)):
        eff = "high" if (idx % 2 == 0) else "off"
        _add(r, domain="t1", slice_name="translit", effort=eff, max_tokens=1536 if eff == "high" else 1024)
    for r in t1_ja[:n_t1_ja]:
        _add(r, domain="t1", slice_name="ja_conv_pp0", effort="off", max_tokens=1024)
    for r in t1_fmt[:n_t1_fmt]:
        _add(r, domain="t1", slice_name="trans_high", effort="off", max_tokens=768)

    # Domain t2: Long-document 22-lang translations + structured batch localization + multiturn
    t2_ldoc = _load_jsonl(t2_dir / "core_translation" / "06_t2_ldoc_train.jsonl")
    t2_batch = _load_jsonl(t2_dir / "tool_calling_batch" / "06_t2_batch_curated.jsonl")
    t2_mt = _load_jsonl(t2_dir / "multiturn_conversation" / "06_t2_multiturn.jsonl")
    rng.shuffle(t2_batch)
    rng.shuffle(t2_mt)
    n_t2_ldoc = int(n_t2 * 0.55)
    n_t2_batch = int(n_t2 * 0.30)
    n_t2_mt = n_t2 - n_t2_ldoc - n_t2_batch
    for r in _stratified_sample_by_lang(t2_ldoc, n_t2_ldoc, rng):
        eff = str(r.get("effort") or "high")
        _add(r, domain="t2", slice_name="trans_long", effort=eff, max_tokens=4096)
    for r in t2_batch[:n_t2_batch]:
        _add(r, domain="t2", slice_name="batch", effort=str(r.get("effort") or "high"), max_tokens=4096, batch_tool_turn=True)
    for r in t2_mt[:n_t2_mt]:
        _add(r, domain="t2", slice_name="trans_high", effort=str(r.get("effort") or "off"), max_tokens=1536)

    # Domain t3: Unmodified stock self (coding, math, reasoning, general, agentic)
    t3_gen = _load_jsonl(r5_dir / "capability_anchors" / "05_r5_preserve_general_kl.jsonl")
    t3_ag = [
        r
        for r in _load_jsonl(r5_dir / "tool_calling_batch" / "05_r5_preserve_agentic_kl.jsonl")
        if len(json.dumps(r.get("turns") or [], ensure_ascii=False)) < 16000
    ]
    rng.shuffle(t3_gen)
    rng.shuffle(t3_ag)
    n_t3_ag = min(len(t3_ag), n_t3 // 3)
    n_t3_gen = n_t3 - n_t3_ag
    for r in t3_gen[:n_t3_gen]:
        _add(r, domain="t3", slice_name="preserve", effort=str(r.get("effort") or "high"), max_tokens=4096)
    for r in t3_ag[:n_t3_ag]:
        _add(r, domain="t3", slice_name="preserve", effort=str(r.get("effort") or "high"), max_tokens=4096)

    rng.shuffle(prompts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    return prompts


build_mopd_prompts = build_r6_mopd_prompts


def build_oapl_prompts(
    t1_dir: Path,
    t2_dir: Path,
    r5_dir: Path,
    out_path: Path,
    *,
    n_trans: int = 100,
    n_long: int = 36,
    n_translit: int = 48,
    n_ja: int = 64,
    n_batch: int = 24,
    n_preserve: int = 48,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build balanced 6-slice contamination-free prompt set for Stage-3 Reinforced-Verifier OAPL."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(
        row: dict[str, Any],
        *,
        slice_name: str,
        effort: str,
        max_tokens: int,
        batch_tool_turn: bool = False,
    ) -> None:
        rid = str(row["id"])
        if rid in seen_ids:
            return
        expect_tc = False
        if batch_tool_turn:
            pt, ref, expect_tc = _extract_prompt_and_ref_for_batch(row)
        else:
            pt, ref = _extract_prompt_and_ref(row)
        if not pt:
            return
        seen_ids.add(rid)
        rec: dict[str, Any] = {
            "id": f"oapl-{slice_name}-{rid}",
            "source_id": rid,
            "slice": slice_name,
            "lang": row.get("lang"),
            "effort": effort,
            "tools": row.get("tools", False),
            "presence_penalty": 0.0,
            "max_tokens": max_tokens,
            "prompt_turns": pt,
            "reference": ref,
        }
        if expect_tc:
            rec["expect_tool_call"] = True
        prompts.append(rec)

    # 1. Multilingual high-effort translations (non-EN targets)
    core_rows = (
        _load_jsonl(t1_dir / "core_translation" / "05_r5_curated_core_off.jsonl")
        + _load_jsonl(t1_dir / "core_translation" / "05_r5_starved_core_high.jsonl")
        + _load_jsonl(t1_dir / "euro6_multilingual" / "05_r5_starved_euro6_high.jsonl")
    )
    non_en = {str(r.get("lang")) for r in core_rows if r.get("lang") and r.get("lang") != "en"}
    for r in _stratified_sample_by_lang(core_rows, n_trans, rng, preferred_langs=non_en):
        _add(r, slice_name="trans_high", effort="high", max_tokens=2048)

    # 2. Long-document 22-lang translations
    ldoc_rows = _load_jsonl(t2_dir / "core_translation" / "06_t2_ldoc_train.jsonl")
    for r in _stratified_sample_by_lang(ldoc_rows, n_long, rng):
        _add(r, slice_name="trans_long", effort=str(r.get("effort") or "high"), max_tokens=4096)

    # 3. Transliteration & SFX (half high, half off)
    tr_hi = _load_jsonl(t1_dir / "transliteration_sfx" / "06_t1_translit_high.jsonl")
    tr_off = _load_jsonl(t1_dir / "transliteration_sfx" / "06_t1_translit_off.jsonl") + _load_jsonl(
        t1_dir / "transliteration_sfx" / "06_t1_translit_extra_off.jsonl"
    )
    for r in _stratified_sample_by_lang(tr_hi, n_translit // 2, rng):
        _add(r, slice_name="translit", effort="high", max_tokens=1536)
    for r in _stratified_sample_by_lang(tr_off, n_translit - n_translit // 2, rng):
        _add(r, slice_name="translit", effort="off", max_tokens=1024)

    # 4. Japanese pp=0 conversational anti-loop & script purity
    ja_rows = _load_jsonl(t1_dir / "core_translation" / "05_r5_ja_clean_conv.jsonl")
    rng.shuffle(ja_rows)
    for r in ja_rows[:n_ja]:
        _add(r, slice_name="ja_conv_pp0", effort="off", max_tokens=1536)

    # 5. Structured batch localization targeting real Write/Edit tool turns
    batch_rows = _load_jsonl(t2_dir / "tool_calling_batch" / "06_t2_batch_curated.jsonl")
    rng.shuffle(batch_rows)
    for r in batch_rows[:n_batch]:
        _add(r, slice_name="batch", effort=str(r.get("effort") or "high"), max_tokens=4096, batch_tool_turn=True)

    # 6. General & agentic preservation anchors (4096 max_tokens so xhigh/high reasoning never truncates)
    gen_rows = [
        r
        for r in _load_jsonl(r5_dir / "capability_anchors" / "05_r5_preserve_general_kl.jsonl")
        if r.get("effort") in ("high", "xhigh")
    ]
    ag_rows = [
        r
        for r in _load_jsonl(r5_dir / "tool_calling_batch" / "05_r5_preserve_agentic_kl.jsonl")
        if len(json.dumps(r.get("turns") or [], ensure_ascii=False)) < 16000
    ]
    rng.shuffle(gen_rows)
    rng.shuffle(ag_rows)
    n_ag = min(len(ag_rows), n_preserve // 2)
    n_gen = n_preserve - n_ag
    for r in gen_rows[:n_gen]:
        _add(r, slice_name="preserve", effort=str(r.get("effort") or "high"), max_tokens=4096)
    for r in ag_rows[:n_ag]:
        _add(r, slice_name="preserve", effort=str(r.get("effort") or "high"), max_tokens=4096)

    rng.shuffle(prompts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    return prompts
