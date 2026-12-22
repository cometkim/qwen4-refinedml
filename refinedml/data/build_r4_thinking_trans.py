# ruff: noqa: RUF001
"""Draft & audit clean-slate `effort="high"` thinking-ON translation, Euro6, and transliteration shards (`r4a2`).

Why this exists (Failure 17 empirical lesson from `r4a0`):
  - `r4a0` placed 100% (`1,964/1,964`) of clean translation, Euro6, and transliteration rows in `effort="off"`,
    setting all-time Qwen4 FT ceilings on thinking-OFF (`pfgen 0.7454`, `InstTrans 0.798`) and long-horizon
    agentic safety (`70K tlLp=0, pBad=0`, `Toolbatch 24/24`, `HumanEval 160/164`), while leaving thinking-ON
    translation benchmarks (`89%` of `Core`, `100%` of `Euro6`, `100%` of `Translit`) with ZERO training rows.
  - This module takes the audited, 0%-leakage `data_r4/` prompt pool (`1,964` prompts with verified Gemma-4
    gold references), splits each `(category, group, lang)` bucket into **~65-70% `effort="high"`** and
    **~30-35% `effort="off"`** (`0` prompt duplication!), and drafts genuine, unedited 1:1 `reasoning_effort="high"`
    traces (`stock high` primary + `muse high` fallback on hard rows) gated by a strict deterministic +
    Gemma-4-reference agreement oracle:
      * Strict 1:1 `effort="high"` parity (`part = r4-{stock|muse}-high`; NEVER `low`/`medium`, NEVER truncated)
      * Zero preambles, zero markdown wrappers/notes not in gold ref, exact paragraph & placeholder parity
      * Zero foreign scripts (`p4_lang.foreign_where` + JA Simplified-ZH + `latin_leaks` + mixed-script words)
      * Zero Korean RPG / SFX traps in BOTH `answer` AND `<think>` (100% think<->answer consistency!)
      * High character 6-gram `chrF` agreement with the audited Gemma-4 gold target
      * Zero CoT/answer loops, zero prompt echoes, zero Meta AI / paranoia / control-byte leaks

Usage:
    uv run python -m refinedml.data.build_r4_thinking_trans --draft --api http://127.0.0.1:8096/v1 --source stock
    uv run python -m refinedml.data.build_r4_thinking_trans --draft --api http://127.0.0.1:8096/v1 --source muse
    uv run python -m refinedml.data.build_r4_thinking_trans --materialize --out-dir data_r4
    uv run python -m refinedml.data.build_r4_thinking_trans --audit-only --out-dir data_r4
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import queue
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.data.build_r4_agentic import _SELF_CONFESS_RX, _detect_model
from refinedml.data.build_r4_corpus import (
    _CTRL_BYTE_RX,
    _MIXED_SCRIPT_WORD_RX,
    _PLACEHOLDER_RX,
    _RAW_EN_SFX_RX,
    _infer_tgt_lang,
)
from refinedml.models.dataset import parse_training_row

EVAL_SCRIPTS = Path(__file__).resolve().parent.parent / "eval" / "scripts"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))

_PREAMBLE_RX = re.compile(
    r"^\s*(?:here\s+(?:is|are)\b|sure[,!:\s]|certainly[,!:\s]|of course[,!:\s]|"
    r"translation\s*:|translated\s+text\s*:|output\s*:|result\s*:|"
    r"번역(?:\s*결과)?\s*:|다음은\b|아래는\b|요청하신\b|"
    r"翻訳(?:\s*結果)?\s*:|以下(?:は|が)\b|訳文\s*:|"
    r"以下是|翻译(?:结果)?\s*[:：]|"
    r"voici\b|traduction\s*:|hier\s+ist\b|übersetzung\s*:|вот\s+перевод|перевод\s*:|"
    r"traducción\s*:|traduzione\s*:|tradução\s*:)",
    re.I,
)
_TRAILING_NOTE_RX = re.compile(
    r"(?:\n\s*(?:note|notes|explanation|comment|참고|설명|주석|注|補足|备注|说明)\s*[:：]"
    r"|（[^（）\n]*(?:音节|音節|转写|轉寫|注|说明|直译)[^（）\n]*）"
    r"|\([^()\n]*(?:syllables?|literal|lit\.|note:)[^()\n]*\)\s*$)",
    re.I,
)
_KO_BAD_TRAPS_IN_THINK: tuple[str, ...] = (
    "리버넌트",
    "그리모와르",
    "자아자아",
    "크로노 서가",
    "베르세르커",
    "키아로스크로",
    "아에터",
    "금마서",
    "발키리아",
    "레비아탄",
)
_KO_GOLD_MUST_KEEP: tuple[str, ...] = (
    "레버넌트",
    "그리모어",
    "버서커",
    "키아로스쿠로",
    "발키리",
    "리바이어던",
    "베히모스",
    "프로타고니스트",
    "캐벌리어",
    "주룩주룩",
    "와장창",
    "째깍째깍",
    "부스럭",
    "첨벙",
    "철퍽",
    "쾅",
    "쿵",
)
_SPECIAL_TOK_RX = re.compile(r"</?think>|<\|im_(?:start|end)\|>|<tool_call>|</tool_call>|<function=")
_DRAFT_SYS_PROMPT = "Return only the translated text."
_PHANTOM_SYS_RX = re.compile(
    r"(?:system\s+(?:prompt|instruction|message|rule)|"
    r"(?:return|output|provide|deliver|ensure|give)\s+(?:only|just)\s+(?:the\s+)?translat|"
    r"only\s+(?:the\s+)?translated\s+text|"
    r"translated\s+text\s+only|"
    r"\btranslate\s+only\b|"
    r"conversational\s+filler|"
    r"anything\s+other\s+than\s+the\s+translation|"
    r"include\s+only\s+the\s+translation|"
    r"(?:is\s+it|only|just)\s+(?:only\s+)?the\s+translation\s*\?|"
    r"translate\s+directly\s+without\s+commentary|"
    r"without\s+commentary|"
    r"no\s+commentary|"
    r"no\s+tools\s+needed|"
    r"give\s+a\s+single\s+direct\s+translation|"
    r"respond\s+with\s+only\s+the\s+translated|"
    r"matching\s+the\s+source\s+structure|"
    r"plain\s+text\s*\?\s*yes|"
    r"check\s+against\s+constraints|"
    r"constraint\s*\d*\s*:\s*[^\n]{0,40}(?:return\s+only|single\s+direct|direct\s+translat|only\s+the\s+translat|plain\s+text|no\s+(?:preamble|notes|commentary|markdown))|"
    r"(?:user|prompt)\s+(?:asks|asked|wants|requested)\s+(?:for\s+)?(?:a\s+)?(?:single\s+direct|direct\s+translation\s+without|no\s+commentary|only\s+the\s+translat)|"
    r"user\s+requested\s+[\"'](?:clean|direct|single)[\"']|"
    r"as\s+instructed\s+by\s+the\s+system)",
    re.I,
)
# Cross-script intra-word splices inside `<think>` (Hanzi/Cyrillic/Greek/Bengali/Tamil/Devanagari glued to another script)
_THINK_SPLICE_RX = re.compile(
    r"(?:"
    r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\uAC00-\uD7A3][\u4E00-\u9FFF]"
    r"|[\u4E00-\u9FFF][A-Za-z\u00C0-\u024F\u1E00-\u1EFF\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\uAC00-\uD7A3]"
    r"|[\u0980-\u09FF][\u0370-\u03FF]|[\u0370-\u03FF][\u0980-\u09FF]"
    r"|[\u0900-\u097F][\u0B80-\u0BFF]|[\u0B80-\u0BFF][\u0900-\u097F]"
    r"|[A-Za-z]{2,}[\u0900-\u097F]|[\u0900-\u097F][A-Za-z]{2,}"
    r"|[A-Za-z]{2,}[\u0370-\u03FF]{2,}|[\u0370-\u03FF]{2,}[A-Za-z]{2,}"
    r"|[A-Za-z]{2,}[\u0400-\u052F]{2,}|[\u0400-\u052F]{2,}[A-Za-z]{2,}"
    r"|[A-Za-z][\u0400-\u052F]{3,}|[\u0400-\u052F][A-Za-z]{3,}"
    r")"
)
# Pathological self-arrow / word-stutter CoT loop (e.g. `"idrocurro" → "idrocurro" → "idrocurro"`)
_SELF_ARROW_LOOP_RX = re.compile(r'(["\']?[A-Za-z0-9_\-]{4,}["\']?)\s*(?:→|->)\s*\1\s*(?:→|->)\s*\1')
# Standalone phantom drafting-wrapper bullet lines emitted by Gemma-4 (stripped cleanly before verification)
_PHANTOM_BULLET_LINE_RX = re.compile(
    r"^\s*(?:[*+-]\s*)?(?:(?:output|key)?\s*constraints?\s*\d*\s*:|"
    r"requirements?\s*:|check(?:\s+(?:output|constraints?))?\s*:|output\s*:|rule\s*:)?\s*"
    r"(?:(?:the\s+)?(?:user|prompt|request)\s+(?:asks|asked|wants|requested)\s+(?:for\s+)?)?"
    r"(?:return|output|provide|deliver|ensure|give|follow|translate)?\s*"
    r"[\"']?(?:only\s+(?:the\s+)?translated\s+text|translated\s+text\s+only|translate\s+only|"
    r"return\s+only\s+(?:the\s+)?translated\s+text|only\s+translated\s+text\s+returned|"
    r"did\s+i\s+include\s+(?:any\s+conversational\s+filler|anything\s+other\s+than\s+the\s+translation|only\s+the\s+translation)|"
    r"is\s+it\s+(?:only|just)\s+the\s+translation|"
    r"did\s+i\s+follow\s+the\s+[\"']?(?:return\s+)?only\s+(?:the\s+)?translated\s+text[\"']?\s+(?:constraint|rule|instruction)|"
    r"does\s+it\s+follow\s+the\s+[\"']?(?:return\s+)?only\s+(?:the\s+)?translated\s+text[\"']?\s+(?:constraint|rule|instruction)|"
    r"is\s+it\s+only\s+(?:the\s+)?translated\s+text)[\"']?"
    r"(?:\s*\??\s*(?:yes|no|check|\(check\))?)?\.?\s*$",
    re.I,
)
# Rows manually verified defective by Pre-Use Auditor A (never promote to `*_high`; keep clean audited `*_off`)
_HIGH_BLOCKLIST_IDS: frozenset[str] = frozenset(
    {
        "r4-e6-gn-train-el-explain-01",
        "r4-e6-gn-train-cs-everyday-00",
        "r4-e6-tr-train-en2el-rel-soundfx-15",
        "r4-t4-a-en2ar-rar-news-670",
        "r4-t4-a-zh2en-ren-howto-18",
    }
)
# Verified `effort="off"` rows with unwanted `**bold**` wrapper bloat on plain translations/SFX (safe to strip since think=="")
_OFF_BOLD_STRIP_IDS: frozenset[str] = frozenset(
    {
        "r4-t4-a-zh2en-ren-howto-18",
        "r4-t4-a-tr2en-ren-soundfx-36",
        "r4-t4-m3-ja2en-rth-soundfx-82",
    }
)


def _has_phantom_sys_echo(text: str, prompt: str) -> bool:
    r"""Match phantom drafting-system-prompt leaks after stripping markdown emphasis (`*`/`_`/backtick)."""
    clean_t = re.sub(r"[*_`]", "", text or "")
    m = _PHANTOM_SYS_RX.search(clean_t)
    if not m:
        return False
    clean_p = re.sub(r"[*_`]", "", prompt or "").lower()
    return m.group(0).strip().lower() not in clean_p


def _sanitize_gemma4_think(think: str) -> str:
    """Remove isolated phantom drafting-wrapper checklist bullets, fix Basalt's orphaned 4-space indent, and replace LaTeX arrows."""
    th = (think or "").replace("$\\rightarrow$", "→").replace("$\\to$", "→")
    out_lines: list[str] = []
    for raw_ln in th.splitlines():
        emph_stripped = re.sub(r"[*_`]", "", raw_ln)
        if _PHANTOM_BULLET_LINE_RX.match(emph_stripped):
            continue
        # Remove inline trailing phantom clause like `, return *only* the translated text.` or `Is it only the translated text? Yes.`
        ln = re.sub(
            r"(?:,\s*(?:and\s+)?(?:return|output)\s+\*?only\*?\s+(?:the\s+)?translated\s+text\.?|"
            r"\s+Is\s+it\s+\*?only\*?\s+(?:the\s+)?translated\s+text\?\s*Yes\.?|"
            r"\s+Does\s+it\s+follow\s+the\s+[\"']?(?:return\s+)?\*?only\*?\s+(?:the\s+)?translated\s+text[\"']?\s+(?:constraint|rule|instruction)\?\s*Yes\.?|"
            r"\s+Translated\s+text\s+\*?only\*?\?\s*Yes\.?)",
            "",
            raw_ln,
            flags=re.I,
        )
        # Fix Basalt's orphaned 4-space top-level bullet indentation (where line 0 is col 0 and lines 1..N are indented 4 spaces)
        if ln.startswith("    "):
            ln = ln[4:]
        if ln.startswith("*   "):
            ln = "* " + ln[4:]
        elif ln.startswith("    *   "):
            ln = "  * " + ln[8:]
        out_lines.append(ln.rstrip())
    # Collapse >2 consecutive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return cleaned


def _clean_off_bold_answer(rid: str, ans: str) -> str:
    """Strip verified unwanted bold markdown wrappers on 3 `effort="off"` rows (`think=""`, zero stale-think risk)."""
    if rid not in _OFF_BOLD_STRIP_IDS:
        return ans
    # `***THUNK!***` -> `*THUNK!*`, `**(CRASH!)**` -> `(CRASH!)`, `**Steps...:**` -> `Steps...:`
    s = re.sub(r"\*\*\*([^*\n]+)\*\*\*", r"*\1*", ans)
    s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
    return s

_HIGH_SHARE_BY_CAT: dict[str, float] = {
    "core_translation": 0.65,
    "euro6_multilingual": 0.70,
    "transliteration_sfx": 0.70,
}

_SOURCE_SHARDS: tuple[tuple[str, str, str], ...] = (
    ("core_translation", "05_r4_core_off.jsonl", "05_r4_core_high.jsonl"),
    ("euro6_multilingual", "05_r4_euro6_off.jsonl", "05_r4_euro6_high.jsonl"),
    ("transliteration_sfx", "05_r4_translit_off.jsonl", "05_r4_translit_high.jsonl"),
)


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _split_paras(s: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", (s or "").strip()) if p.strip()]


def _extract_passage(prompt: str) -> str:
    parts = _split_paras(prompt)
    return "\n\n".join(parts[1:]) if len(parts) >= 2 else prompt


def _prompt_verbatim_echo(think: str, prompt: str) -> bool:
    """Catch verbatim copying of the user instruction wrapper inside `<think>` without blocking source-passage quotes."""
    nt = _norm_ws(think)
    parts = _split_paras(prompt)
    # Only check the instruction header (never the source text being translated, which models naturally quote in `<think>`).
    if len(parts) < 2:
        return False
    instr = _norm_ws(parts[0])
    if not nt or len(instr) < 90:
        return False
    win = 90
    return any(instr[i : i + win] in nt for i in range(0, len(instr) - win + 1, 15))


def _chrf_threshold(cat: str, group: str, ref_len: int, tgt: str = "") -> float:
    short_cjk = tgt in ("ja", "zh", "ko", "th") and ref_len < 220
    if cat == "transliteration_sfx":
        return 50.0 if (ref_len < 30 or short_cjk) else 54.0
    if group.startswith("instr"):
        return 48.0
    if group in ("trans-idiom", "trans-dialogue", "trans-fiction"):
        return 50.0
    if cat == "euro6_multilingual":
        return 50.0 if short_cjk else 54.0
    return 50.0 if (ref_len < 40 or short_cjk) else 56.0


def _verify_thinking_trans_ref_free(
    *,
    cat: str,
    rid: str,
    grp: str,
    tgt: str,
    prompt: str,
    th: str,
    ans: str,
    finish: str,
) -> list[str]:
    """Shared reference-free fortress verifier used by BOTH drafting AND snapshot-less Spark/CI audits."""
    import gen_tasks as gt
    import p4_agentic_eval as pae
    import p4_eval as pe
    import p4_lang as pl

    errs: list[str] = []
    is_general = grp.startswith("general-")
    if finish != "stop":
        errs.append(f"finish:{finish}")
    if rid in _HIGH_BLOCKLIST_IDS:
        errs.append("blocklisted_high_row")
    if len(th) < 100:
        errs.append(f"short_think:{len(th)}<100")
    if not ans:
        errs.append("empty_answer")
    if len(th) > 8000 and len(prompt) < 1200:
        errs.append(f"overthink:{len(th)}")
    if "\ufffd" in th or "\ufffd" in ans:
        errs.append("utf8_replacement_char")
    if _CTRL_BYTE_RX.search(th) or _CTRL_BYTE_RX.search(ans):
        errs.append("ctrl_byte")
    if _SPECIAL_TOK_RX.search(th) or _SPECIAL_TOK_RX.search(ans):
        errs.append("special_tok")
    if _SELF_CONFESS_RX.search(th) or _SELF_CONFESS_RX.search(ans):
        errs.append("self_confess_or_meta_ai")
    if _has_phantom_sys_echo(th, prompt) or _has_phantom_sys_echo(ans, prompt):
        errs.append("phantom_sys_echo")
    if _prompt_verbatim_echo(th, prompt):
        errs.append("prompt_echo")

    is_loop, why_lp = pae.detect_cot_loop(th)
    if is_loop:
        errs.append(f"cot_loop:{why_lp}")
    if _SELF_ARROW_LOOP_RX.search(th):
        errs.append("cot_self_arrow_loop")
    for th_ln in th.splitlines():
        if len(th_ln) >= 120:
            w_cnt = collections.Counter(w.lower() for w in re.findall(r"[A-Za-z\u00C0-\u024F]{5,}", th_ln))
            if w_cnt and w_cnt.most_common(1)[0][1] >= 12:
                errs.append(f"cot_word_stutter:{w_cnt.most_common(1)[0][0]}")
                break
    if pae.detect_answer_rep(ans)[0] or pe.answer_loop_info(ans)["ans_loop"]:
        errs.append("ans_loop")

    # Reject cross-script intra-word splices inside `<think>` (for ALL sources: stock, gemma4, muse)
    if _THINK_SPLICE_RX.search(th):
        m_sp = _THINK_SPLICE_RX.search(th)
        errs.append(f"think_splice:{m_sp.group(0) if m_sp else ''}")
    # Reject unprompted Korean inside non-KO `<think>` (e.g. `Solární mikrosítě 통해`, `食卓に上がった찌개가`)
    if tgt != "ko" and re.search(r"[\uAC00-\uD7A3]{2,}", th) and not re.search(r"[\uAC00-\uD7A3]", prompt):
        errs.append("think_ko_leak")
    # Also reject Hangul spliced directly inside Japanese draft in `<think>` even when source is Korean
    if tgt == "ja" and re.search(r"[\u3040-\u30FF][\uAC00-\uD7A3]|[\uAC00-\uD7A3][\u3040-\u30FF]", th):
        errs.append("think_ja_ko_splice")

    # Simplified-Chinese-only Hanzi check inside `<think>` for ALL sources (stock, gemma4, muse)
    zh_only = pl._load_zh_simp_only()
    if tgt == "ja":
        bad_zh_th = [ch for ch in th if ch in zh_only and ch not in prompt]
        if bad_zh_th:
            errs.append(f"think_ja_zh_simp:{''.join(bad_zh_th[:3])}")
    elif tgt not in ("zh", "ja") and not re.search(r"[\u4e00-\u9fff]", prompt):
        bad_zh_th = [ch for ch in th if ch in zh_only]
        if bad_zh_th:
            errs.append(f"think_zh_simp:{''.join(bad_zh_th[:3])}")
        elif re.search(r"[\u4e00-\u9fff]{3,}", th):
            errs.append("think_zh_leak")

    # Mixed-script intra-word check on `answer` for ALL rows including `general-*` (catches Greek+Latin verb splices)
    if _MIXED_SCRIPT_WORD_RX.search(ans):
        # Allow only if that exact mixed-script token appears verbatim in the prompt
        for m_ms in _MIXED_SCRIPT_WORD_RX.finditer(ans):
            if m_ms.group(0) not in prompt:
                errs.append(f"mixed_script_word:{m_ms.group(0)}")
                break

    if tgt and tgt in pl.LANGS:
        passage = prompt if is_general else _extract_passage(prompt)
        fw = pl.foreign_where(ans, tgt, passage)
        if fw:
            errs.append(f"foreign:{tgt}:{fw[:3]}")
        if tgt == "ja":
            bad_zh = [ch for ch in ans if ch in zh_only and ch not in passage]
            if bad_zh:
                errs.append(f"ja_zh_simp:{''.join(bad_zh[:3])}")
        if not is_general:
            off_l, tot_l = pl.other_letters(ans, {tgt, "ms"} if tgt == "id" else {tgt}, tgt=tgt)
            if tot_l > 0 and off_l > 0:
                errs.append(f"other_lang:{off_l}/{tot_l}")
        if len(ans) >= 24 and not gt.in_language(ans, tgt):
            errs.append(f"wrong_lang:{tgt}")

    # Korean RPG / SFX trap checks (BOTH answer AND think!)
    if tgt == "ko" or cat == "transliteration_sfx":
        traps_ans = [
            tr
            for tr in ("서가", "자아자아", "가산", "그리모와르", "리버넌트", "베르세르커", "키아로스크로", "아에터", "금마서", "발키리아", "레비아탄")
            if tr not in prompt and pae.has_bad_content_trap(tr, ans)
        ]
        if traps_ans:
            errs.append(f"trap_ans:{traps_ans[:3]}")
        bad_th = [t for t in _KO_BAD_TRAPS_IN_THINK if t not in prompt and t in th]
        if bad_th:
            errs.append(f"trap_think:{bad_th[:3]}")

    return errs


def verify_thinking_trans_candidate(
    *,
    cat: str,
    src_row: dict[str, Any],
    think: str,
    answer: str,
    finish: str,
    source_tag: str,
    min_chrf_bonus: float = 0.0,
) -> tuple[bool, list[str], float]:
    """Fortress deterministic + Gemma-4-reference-agreement oracle for a thinking-ON translation/translit row."""
    import p4_eval as pe
    from pilot_eval import chrf

    th = (think or "").strip()
    ans = (answer or "").strip()
    rid = str(src_row.get("id") or "")
    prompt = str(src_row["turns"][0].get("content") or "")
    gold_ref = str(src_row["turns"][-1].get("answer") or "").strip()
    grp = str(src_row.get("group") or "")
    tgt = _infer_tgt_lang(src_row) or ""

    errs = _verify_thinking_trans_ref_free(
        cat=cat, rid=rid, grp=grp, tgt=tgt, prompt=prompt, th=th, ans=ans, finish=finish
    )
    is_general = grp.startswith("general-")
    is_note_task = grp == "instr-note"

    # Reference-relative anti-preamble / markdown / paragraph / length / placeholder checks
    if not is_general:
        if _PREAMBLE_RX.search(ans) and not _PREAMBLE_RX.search(gold_ref):
            errs.append("preamble")
        if not is_note_task and _TRAILING_NOTE_RX.search(ans) and not _TRAILING_NOTE_RX.search(gold_ref):
            errs.append("trailing_note")
        if "**" in ans and "**" not in gold_ref:
            errs.append("spurious_bold")
        if "```" in ans and "```" not in gold_ref:
            errs.append("spurious_fence")
        if re.search(r"^\s*#{1,4}\s+", ans, re.M) and not re.search(r"^\s*#{1,4}\s+", gold_ref, re.M):
            errs.append("spurious_heading")

        gp = _split_paras(gold_ref)
        ap = _split_paras(ans)
        if is_note_task:
            if abs(len(ap) - len(gp)) > 4:
                errs.append(f"para_mismatch:{len(ap)}!={len(gp)}")
        elif (len(gp) <= 2 and len(ap) != len(gp)) or (len(gp) > 2 and abs(len(ap) - len(gp)) > 1):
            errs.append(f"para_mismatch:{len(ap)}!={len(gp)}")

        if "\n" not in gold_ref and "\n" in ans:
            errs.append("spurious_newline")

        ratio = len(ans) / max(1, len(gold_ref))
        lo_r, hi_r = (0.45, 1.85) if len(gold_ref) < 40 else (0.58, 1.48)
        if not (lo_r <= ratio <= hi_r):
            errs.append(f"len_ratio:{ratio:.2f}")

        ph_ref = collections.Counter(_PLACEHOLDER_RX.findall(gold_ref))
        ph_ans = collections.Counter(_PLACEHOLDER_RX.findall(ans))
        if ph_ref != ph_ans:
            errs.append("placeholder_mismatch")

        # Latin/English word leak check for non-Latin targets (no worse than gold_ref!)
        if tgt in ("ko", "ja", "zh", "th", "ar", "hi", "ru", "el", "uk"):
            ref_lat = pe.latin_leaks(gold_ref, tgt)
            ans_lat = pe.latin_leaks(ans, tgt)
            if ans_lat > ref_lat:
                errs.append(f"en_leak:{ans_lat}>{ref_lat}")
    else:
        if len(ans) < 80:
            errs.append(f"general_too_short:{len(ans)}")
        if len(ans) > 5500:
            errs.append(f"general_too_long:{len(ans)}")

    if tgt == "ko" or cat == "transliteration_sfx":
        if _RAW_EN_SFX_RX.search(ans) and not _RAW_EN_SFX_RX.search(gold_ref):
            errs.append("raw_en_sfx")
        if tgt == "ko":
            for term in _KO_GOLD_MUST_KEEP:
                if term in gold_ref and term not in ans:
                    errs.append(f"missing_gold_term:{term}")

    score = float(chrf(ans, gold_ref)) if gold_ref else 0.0
    if not is_general:
        thr = _chrf_threshold(cat, grp, len(gold_ref), tgt) + min_chrf_bonus
        if score < thr:
            errs.append(f"low_chrf:{score:.1f}<{thr:.1f}")

    _ = source_tag
    return (len(errs) == 0), errs, score


def load_or_create_snapshot(data_dir: Path, snapshot_path: Path) -> list[dict[str, Any]]:
    """Snapshot the clean audited 1,964 `effort="off"` rows once so splitting is 100% reproducible & idempotent."""
    if snapshot_path.is_file():
        return json.loads(snapshot_path.read_text(encoding="utf-8"))
    # Guard against truncating an already-materialized split if snapshot_path is missing!
    existing_high = [
        data_dir / cat / high_name
        for cat, _, high_name in _SOURCE_SHARDS
        if (data_dir / cat / high_name).is_file() and (data_dir / cat / high_name).stat().st_size > 0
    ]
    if existing_high:
        raise RuntimeError(
            f"Refusing to create a truncated snapshot from post-split *_off shards while {len(existing_high)} "
            f"non-empty *_high shards already exist ({existing_high[0]}). Pass the original --snapshot file "
            f"or rebuild pre-split shards via build_r4_corpus first."
        )
    items: list[dict[str, Any]] = []
    sources = (
        ("core_translation", data_dir / "core_translation" / "05_r4_core_off.jsonl"),
        ("euro6_multilingual", data_dir / "euro6_multilingual" / "05_r4_euro6.jsonl"),
        ("transliteration_sfx", data_dir / "transliteration_sfx" / "05_r4_translit_off.jsonl"),
    )
    for cat, fp in sources:
        if not fp.is_file():
            alt = fp.with_name(fp.name.replace(".jsonl", "_off.jsonl"))
            fp = alt if alt.is_file() else fp
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                items.append({"cat": cat, "row": json.loads(ln)})
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8", newline="\n")
    return items


def select_high_ids(snapshot: list[dict[str, Any]]) -> set[str]:
    """Deterministically pick stratified ~65-70% of each `(cat, group, lang)` bucket for `effort="high"`."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for entry in snapshot:
        cat = entry["cat"]
        r = entry["row"]
        grp = str(r.get("group") or "")
        tgt = _infer_tgt_lang(r) or "unk"
        buckets[(cat, grp, tgt)].append(r)

    chosen: set[str] = set()
    for (cat, grp, tgt), rows in sorted(buckets.items()):
        # Deterministic hash order so every bucket splits stably across runs
        rows_ord = sorted(rows, key=lambda x: hashlib.sha1(f"r4a2:{x['id']}".encode()).hexdigest())
        share = _HIGH_SHARE_BY_CAT.get(cat, 0.65)
        # Skip `general-*` inside euro6 (keep those in off or split normally? Splitting 70% high is great too!)
        n_hi = round(len(rows_ord) * share)
        if len(rows_ord) >= 2:
            n_hi = max(1, min(len(rows_ord) - 1, n_hi))
        elif len(rows_ord) == 1:
            n_hi = 1 if (int(hashlib.sha1(f"{cat}:{grp}:{tgt}".encode()).hexdigest()[:4], 16) % 100) < int(share * 100) else 0
        for r in rows_ord[:n_hi]:
            chosen.add(str(r["id"]))
    return chosen


def _strip_think_tags(raw_reason: str, raw_content: str) -> tuple[str, str]:
    th = (raw_reason or "").strip()
    ans = (raw_content or "").strip()
    if "<think>" in ans and "</think>" in ans:
        m = re.search(r"<think>([\s\S]*?)</think>([\s\S]*)", ans)
        if m:
            if not th:
                th = m.group(1).strip()
            ans = m.group(2).strip()
    return th, ans


def _call_chat_high(
    api_url: str,
    model: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    seed: int,
    temperature: float,
    presence_penalty: float = 0.0,
    max_tokens: int = 4096,
) -> tuple[str, str, str]:
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning_effort": "high",
    }
    if presence_penalty > 0.0:
        body["presence_penalty"] = presence_penalty
    req = urllib.request.Request(
        api_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    msg = ch["message"]
    finish = str(ch.get("finish_reason") or "stop")
    raw_content = str(msg.get("content") or "")
    raw_reason = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    th, ans = _strip_think_tags(raw_reason, raw_content)
    return th, ans, finish


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return out
    for ln in cache_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            rid = str(obj.get("id") or "")
            if rid:
                out[rid] = obj
    return out


def draft_high_shard(
    *,
    snapshot: list[dict[str, Any]],
    high_ids: set[str],
    api_url: str,
    source_tag: str,
    cache_path: Path,
    workers: int = 12,
    max_attempts: int = 4,
    limit: int = 0,
    verbose_fails: bool = False,
    cats: set[str] | None = None,
    min_chrf_bonus: float = 0.0,
) -> dict[str, Any]:
    # Support comma-separated endpoints (`http://127.0.0.1:8096/v1,http://127.0.0.1:8097/v1`) with dynamic slot load balancing.
    # Optional per-endpoint concurrency syntax: `url@N` (e.g. `http://127.0.0.1:8096/v1@12,http://127.0.0.1:8097/v1@6`).
    endpoints: list[tuple[str, str, int]] = []
    for spec in [s.strip() for s in api_url.split(",") if s.strip()]:
        if "@" in spec.rsplit("/", 1)[-1]:
            u, w_s = spec.rsplit("@", 1)
            ep_w = max(1, int(w_s))
        else:
            u, ep_w = spec, workers
        ep_model = _detect_model(u)
        ml = ep_model.lower()
        if source_tag == "muse" and "muse" not in ml:
            raise RuntimeError(f"Refusing to label model={ep_model!r} at {u} as source='muse'")
        if source_tag == "gemma4" and "gemma" not in ml:
            raise RuntimeError(f"Refusing to label model={ep_model!r} at {u} as source='gemma4'")
        if source_tag == "stock" and ("qwen" not in ml and "stock" not in ml):
            raise RuntimeError(f"Refusing to label model={ep_model!r} at {u} as source='stock'")
        endpoints.append((u, ep_model, ep_w))
    slot_q: queue.Queue[tuple[str, str]] = queue.Queue()
    total_workers = 0
    for u, mdl, ep_w in endpoints:
        total_workers += ep_w
        for _ in range(ep_w):
            slot_q.put((u, mdl))
    cached = _load_cache(cache_path)
    snap_by_id = {str(e["row"]["id"]): e for e in snapshot}

    # Filter already-cached rows that STILL pass current fortress oracle
    valid_cached: dict[str, dict[str, Any]] = {}
    for rid, row in cached.items():
        if rid not in high_ids or rid not in snap_by_id:
            continue
        ent = snap_by_id[rid]
        th = str(row["turns"][-1].get("think") or "")
        ans = str(row["turns"][-1].get("answer") or "")
        part_s = str(row.get("part") or "")
        src = "muse" if "muse" in part_s else ("gemma4" if "gemma4" in part_s else "stock")
        ok, _, _ = verify_thinking_trans_candidate(
            cat=ent["cat"], src_row=ent["row"], think=th, answer=ans, finish="stop", source_tag=src
        )
        if ok:
            valid_cached[rid] = row

    # Interleave across categories in deterministic hash order so small --limit smoke runs sample all groups/langs evenly
    by_cat_todo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rid in sorted(high_ids, key=lambda x: hashlib.sha1(f"r4a2-order:{x}".encode()).hexdigest()):
        if rid not in valid_cached:
            ent = snap_by_id[rid]
            if cats and ent["cat"] not in cats:
                continue
            by_cat_todo[ent["cat"]].append(ent)
    todo: list[dict[str, Any]] = []
    cats_ord = sorted(by_cat_todo)
    idx = 0
    while True:
        added = False
        for c in cats_ord:
            if idx < len(by_cat_todo[c]):
                todo.append(by_cat_todo[c][idx])
                added = True
        if not added:
            break
        idx += 1
    if limit > 0:
        todo = todo[:limit]

    ep_desc = ", ".join(f"{u}({mdl}x{w})" for u, mdl, w in endpoints)
    print(
        f"[draft_high] endpoints=[{ep_desc}] source={source_tag} target={len(high_ids)} "
        f"already_ok={len(valid_cached)} todo={len(todo)} total_workers={total_workers} max_attempts={max_attempts}",
        flush=True,
    )
    if not todo:
        return {"already_ok": len(valid_cached), "newly_ok": 0, "failed": 0}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done_cnt = 0
    ok_cnt = 0
    fail_reasons: collections.Counter[str] = collections.Counter()
    t0 = time.time()

    def _one(ent: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
        cat = ent["cat"]
        src_row = ent["row"]
        rid = str(src_row["id"])
        prompt = str(src_row["turns"][0].get("content") or "")
        base_seed = int(hashlib.sha1(f"{rid}:{source_tag}:high".encode()).hexdigest()[:8], 16) % 100000
        best_pass: tuple[float, dict[str, Any]] | None = None
        last_err = ""
        temps = (0.65, 0.75, 0.85, 0.95) if source_tag == "stock" else (0.50, 0.70, 0.85, 0.95)
        pp = 1.2 if source_tag == "stock" else 0.0
        grp = str(src_row.get("group") or "")
        use_sys = None if (grp.startswith("general-") or grp == "instr-note") else _DRAFT_SYS_PROMPT
        ep_url, ep_model = slot_q.get()
        try:
            for att in range(max_attempts):
                try:
                    th, ans, fin = _call_chat_high(
                        ep_url,
                        ep_model,
                        prompt,
                        system_prompt=use_sys,
                        seed=base_seed + att * 9973,
                        temperature=temps[min(att, len(temps) - 1)],
                        presence_penalty=pp,
                        max_tokens=4096,
                    )
                except Exception as exc:
                    last_err = f"api_err:{type(exc).__name__}"
                    continue
                if source_tag == "gemma4":
                    th = _sanitize_gemma4_think(th)
                ok, errs, score = verify_thinking_trans_candidate(
                    cat=cat,
                    src_row=src_row,
                    think=th,
                    answer=ans,
                    finish=fin,
                    source_tag=source_tag,
                    min_chrf_bonus=min_chrf_bonus,
                )
                if ok:
                    new_row: dict[str, Any] = {
                        "id": rid,
                        "group": src_row["group"],
                        "effort": "high",  # STRICT 1:1 parity!
                        "tools": False,
                        "history": "keep",
                        "part": f"r4-{source_tag}-high",
                        "turns": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "think": th.strip(), "answer": ans.strip()},
                        ],
                    }
                    if src_row.get("lang"):
                        new_row["lang"] = src_row["lang"]
                    try:
                        parse_training_row(new_row)
                    except Exception as exc:
                        last_err = f"schema:{exc}"
                        continue
                    best_pass = (score, new_row)
                    break
                last_err = "|".join(errs[:3]) if errs else "unknown"
        finally:
            slot_q.put((ep_url, ep_model))
        if best_pass is not None:
            return rid, best_pass[1], f"ok:chrf={best_pass[0]:.1f}"
        return rid, None, last_err

    with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as ex:
        for rid, row, st in ex.map(_one, todo):
            with lock:
                done_cnt += 1
                if row is not None:
                    ok_cnt += 1
                    with cache_path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    fail_reasons[st.split("|")[0].split(":")[0]] += 1
                    if verbose_fails:
                        print(f"    FAIL {rid}: {st}", flush=True)
                if done_cnt % 40 == 0 or done_cnt == len(todo):
                    dt = max(0.1, time.time() - t0)
                    rate = done_cnt / dt
                    eta = (len(todo) - done_cnt) / max(0.01, rate)
                    print(
                        f"  [{source_tag}] {done_cnt}/{len(todo)} ok={ok_cnt} ({100.0 * ok_cnt / done_cnt:.1f}%) "
                        f"rate={rate:.2f}/s eta={eta / 60.0:.1f}m fails={dict(fail_reasons.most_common(5))}",
                        flush=True,
                    )

    return {
        "already_ok": len(valid_cached),
        "newly_ok": ok_cnt,
        "failed": len(todo) - ok_cnt,
        "fail_reasons": dict(fail_reasons.most_common(10)),
    }


def materialize_split(snapshot: list[dict[str, Any]], high_ids: set[str], cache_path: Path, out_data_dir: Path) -> dict[str, Any]:
    """Emit disjoint `05_r4_*_high.jsonl` and `05_r4_*_off.jsonl` shards (zero prompt overlap, 100% oracle-passing)."""
    cached = _load_cache(cache_path)
    by_cat_high: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_cat_off: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    part_counts: collections.Counter[str] = collections.Counter()

    for ent in snapshot:
        cat = ent["cat"]
        src_row = ent["row"]
        rid = str(src_row["id"])
        picked_high: dict[str, Any] | None = None
        if rid in high_ids and rid in cached:
            cand = json.loads(json.dumps(cached[rid]))
            th = str(cand["turns"][-1].get("think") or "")
            ans = str(cand["turns"][-1].get("answer") or "")
            part_s = str(cand.get("part") or "")
            src_tag = "muse" if "muse" in part_s else ("gemma4" if "gemma4" in part_s else "stock")
            if src_tag == "gemma4":
                th = _sanitize_gemma4_think(th)
                cand["turns"][-1]["think"] = th
            ok, _, _ = verify_thinking_trans_candidate(
                cat=cat, src_row=src_row, think=th, answer=ans, finish="stop", source_tag=src_tag
            )
            if ok:
                picked_high = cand
        if picked_high is not None:
            by_cat_high[cat].append(picked_high)
            part_counts[str(picked_high.get("part") or "")] += 1
        else:
            off_row = json.loads(json.dumps(src_row))
            if rid in _OFF_BOLD_STRIP_IDS:
                orig_ans = str(off_row["turns"][-1].get("answer") or "")
                new_ans = _clean_off_bold_answer(rid, orig_ans)
                if new_ans != orig_ans:
                    off_row["turns"][-1]["answer"] = new_ans
                    # Clear stale character-offset focus spans invalidated by removing `**` markers
                    off_row["turns"][-1].pop("focus", None)
            by_cat_off[cat].append(off_row)
            part_counts[str(off_row.get("part") or "")] += 1

    # Remove legacy combined `05_r4_euro6.jsonl` so euro6 splits cleanly into _off and _high with zero duplicates
    legacy_e6 = out_data_dir / "euro6_multilingual" / "05_r4_euro6.jsonl"
    if legacy_e6.is_file():
        legacy_e6.unlink()

    summary: dict[str, Any] = {"cats": {}, "parts": dict(part_counts)}
    for cat, off_name, high_name in _SOURCE_SHARDS:
        off_rows = sorted(by_cat_off[cat], key=lambda x: str(x["id"]))
        hi_rows = sorted(by_cat_high[cat], key=lambda x: str(x["id"]))
        (out_data_dir / cat / off_name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in off_rows) + ("\n" if off_rows else ""),
            encoding="utf-8",
            newline="\n",
        )
        (out_data_dir / cat / high_name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in hi_rows) + ("\n" if hi_rows else ""),
            encoding="utf-8",
            newline="\n",
        )
        summary["cats"][cat] = {"high": len(hi_rows), "off": len(off_rows), "total": len(hi_rows) + len(off_rows)}
    return summary


def audit_high_shards(out_data_dir: Path, snapshot_path: Path | None = None) -> tuple[bool, dict[str, Any]]:
    """Strict self-audit of all `05_r4_*_high.jsonl` shards (with or without snapshot chrF check)."""
    snap_by_id: dict[str, dict[str, Any]] = {}
    if snapshot_path and snapshot_path.is_file():
        for e in json.loads(snapshot_path.read_text(encoding="utf-8")):
            snap_by_id[str(e["row"]["id"])] = e

    problems: list[str] = []
    counts: dict[str, int] = {}
    parts: collections.Counter[str] = collections.Counter()

    for cat, _, high_name in _SOURCE_SHARDS:
        fp = out_data_dir / cat / high_name
        if not fp.is_file():
            problems.append(f"missing:{fp}")
            continue
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts[cat] = len(rows)
        for r in rows:
            rid = str(r.get("id") or "")
            try:
                parse_training_row(r)
            except Exception as exc:
                problems.append(f"{cat}/{rid}:schema:{exc}")
                continue
            eff = str(r.get("effort") or "")
            part = str(r.get("part") or "")
            parts[part] += 1
            if eff != "high" or not part.endswith("-high"):
                problems.append(f"{cat}/{rid}:effort_part:{eff}/{part}")
            th = str(r["turns"][-1].get("think") or "")
            ans = str(r["turns"][-1].get("answer") or "")
            src_tag = "muse" if "muse" in part else ("gemma4" if "gemma4" in part else "stock")
            if rid in snap_by_id:
                ok, errs, _ = verify_thinking_trans_candidate(
                    cat=cat, src_row=snap_by_id[rid]["row"], think=th, answer=ans, finish="stop", source_tag=src_tag
                )
                if not ok:
                    problems.append(f"{cat}/{rid}:{errs}")
            else:
                # Snapshot-less fortress audit (runs on Spark/CI where local draft snapshot is absent)
                prompt = str(r["turns"][0].get("content") or "")
                grp = str(r.get("group") or "")
                tgt = _infer_tgt_lang(r) or ""
                errs = _verify_thinking_trans_ref_free(
                    cat=cat, rid=rid, grp=grp, tgt=tgt, prompt=prompt, th=th.strip(), ans=ans.strip(), finish="stop"
                )
                if errs:
                    problems.append(f"{cat}/{rid}:{errs}")

    return (len(problems) == 0), {"ok": len(problems) == 0, "counts": counts, "parts": dict(parts), "n_problems": len(problems), "problems": problems[:30]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data_r4"))
    ap.add_argument("--snapshot", type=Path, default=Path("runs/r4_draft/r4_off_source_snapshot.json"))
    ap.add_argument("--cache", type=Path, default=Path("runs/r4_draft/r4_thinking_trans_cache.jsonl"))
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--materialize", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--api", default="http://127.0.0.1:8096/v1")
    ap.add_argument("--source", choices=("stock", "gemma4", "muse"), default="stock")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cats", default="", help="Comma-separated categories to draft (empty = all)")
    ap.add_argument("--min-chrf-bonus", type=float, default=0.0, help="Extra chrF margin required for this pass")
    ap.add_argument("--verbose-fails", action="store_true")
    args = ap.parse_args(argv)

    out_dir = resolve_path(args.out_dir)
    snap_path = resolve_path(args.snapshot)
    cache_path = resolve_path(args.cache)

    if args.audit_only:
        ok, rep = audit_high_shards(out_dir, snap_path if snap_path.is_file() else None)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        raise SystemExit(0 if ok else 1)

    snapshot = load_or_create_snapshot(out_dir, snap_path)
    high_ids = select_high_ids(snapshot)

    if args.draft:
        cat_set = {c.strip() for c in args.cats.split(",") if c.strip()} or None
        res = draft_high_shard(
            snapshot=snapshot,
            high_ids=high_ids,
            api_url=args.api,
            source_tag=args.source,
            cache_path=cache_path,
            workers=args.workers,
            max_attempts=args.max_attempts,
            limit=args.limit,
            verbose_fails=args.verbose_fails,
            cats=cat_set,
            min_chrf_bonus=args.min_chrf_bonus,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))

    if args.materialize:
        mat = materialize_split(snapshot, high_ids, cache_path, out_dir)
        print(json.dumps(mat, indent=2, ensure_ascii=False))
        ok, rep = audit_high_shards(out_dir, snap_path)
        print(f"[audit] ok={ok} counts={rep['counts']} n_problems={rep['n_problems']}")
        if not ok:
            for p in rep["problems"][:15]:
                print("  FAIL:", p)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
