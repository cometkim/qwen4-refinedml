"""Clean-slate `r4` non-agentic corpus sanitizer & disjoint validation splitter (`data_r4/`).

Implements the locked 2026-12-21 `r4` Clean-Slate Policy after the 6-subagent forensic audit:
  1. Drops 100% of poisoned legacy shards/groups (`loop_exit_antidotes/*`, legacy `tool_calling_batch/*`,
     `core/02_r1_redesign`, `core/ldoc-ldoc`, `euro6/01_p4zh`, `euro6/multi`, `euro6/general-{longform,plan}`,
     `multiturn/02_r1_redesign`, `multiturn/{mf-*,ma-*,ansclean-*}`, `capability_anchors/{own-*,ansclean-*}`,
     all `effort="low"` rows in `core/00_base`, and all `__rep2` duplicate clones).
  2. Purges all 65 conflicting duplicate IDs, all prompt/passage duplicates, and all verified bad/corrupted rows.
  3. Enforces a strict 6-way contamination firewall against ALL 8 held-out `data/eval_suites/*.jsonl`
     (exact prompt, >=40-char body/item substring, and char 8-gram Jaccard >= 0.35 / containment >= 0.50).
  4. Runs deterministic target-side hygiene gates on every kept row:
     - Fixed `p4_lang.foreign_where` (catches `->` lines, 1-char foreign splices, and JA Simplified-only Hanzi)
     - Boundary-safe Korean RPG traps (`has_bad_content_trap`)
     - CJK-aware `detect_answer_rep` & `detect_cot_loop`
     - Placeholder/tag preservation (`%d%%`, `%d`, `%s`, `{player}`, `{n}`, `<color=...>`, `\\C[n]`, `\\V[n]`, `\\N[n]`)
     - Paragraph-count parity on `trans-multi`
     - Python `ast.parse` on fenced ```python code blocks in `capability_anchors`
  5. Eliminates Gemma-condensed `"The user wants..."` `medR` crushing and 14-16% think<->answer contradiction
     poison by converting salvaged `sft-p4z` translation/euro6/translit rows to pure clean `effort="off"` (`think=""`),
     preserving genuine native-CoT `capability_anchors` (`general-*` + clean `anchor-*`) and clean unique `u4-*`
     multi-turn conversations (strictly filtering any row with stale-think contradiction).
  6. Carves strictly disjoint `val-r4-{core,euro6-translit,multiturn}.jsonl` splits BEFORE writing `data_r4/`
     training shards, guaranteeing 0% Train<->Val, 0% Train<->Eval, and 0% Val<->Eval overlap.

Usage:
    uv run python -m refinedml.data.build_r4_corpus --out-dir data_r4
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.models.dataset import parse_training_row

EVAL_SCRIPTS = Path(__file__).resolve().parent.parent / "eval" / "scripts"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))

# Verified defective rows from the 6-subagent forensic audit + Pre-Use Auditor A (explicitly purged)
BLOCKED_IDS: frozenset[str] = frozenset(
    {
        # capability_anchors factual / logic / format / syntax / near-dup defects
        "a4-logic-5",
        "a4-knowledge-13",
        "a4-code-4",
        "a4-format-9",
        "a4-format-5",
        "a4-format-8",
        "off-g4-anc-everyday-pt-4",
        "g4-gen-vi-coding-3",
        "g4-gen-ru-plan-2",
        "g4-gen-id-explain-2",
        "rft-cra-th-dialogue-1",
        # core_translation verified placeholder / wrong-target / formatting / mixed-wrapper defects
        "t4-a-ja2en-ren-ui-46",
        "t4-m3-ja2en-rid-ui-89",
        "t4-m3-ja2en-rpt-dialogue-128",
        "t4-m2-en2zh-rko-multi-1335",
        "t4-m1-fr2ko-ren-idiom-71",
        "i4-a-es2en-ren-news-10-free",
        "i4-a-vi2en-ren-encyclopedia-03-free",
        "i4-a-en2vi-rvi-technical-318-keep-english",
        # euro6_multilingual verified broken / echo / Greek / meta-judge / truncated / Russianism defects
        "e6-tr-train-pl2en-ren-ui-07",
        "e6-tr-train-cs2en-rcs-ui-17",
        "e6-in-train-zh2el-rel-speaker-teen-08",
        "e6-gn-train-el-everyday-06",
        "e6-gn-train-el-longform-05",
        "e6-gn-train-sv-plan-04",
        "e6-gn-train-sv-explain-07",
        "e6-gn-train-pl-explain-01",
        "e6-in-train-zh2uk-ruk-names-original-02",
        "e6-tr-train-el2ja-ren-encyclopedia-10",
        "e6-tr-train-en2pl-rpl-news-01",
        "e6-in-train-zh2uk-ruk-casual-05",
        # transliteration_sfx verified raw-English / Romaji / broken-KO / wrong-lang / broken-contract defects
        "t4-m3-ja2en-res-soundfx-118",
        "t4-m3-ja2en-rde-soundfx-126",
        "t4-m3-ja2en-rtr-soundfx-114",
        "t4-a-en2pt-rpt-soundfx-1024",
        "t4-a-en2pt-rpt-soundfx-1025",
        "i4-a-en2pt-rpt-soundfx-1025-soundfx",
        "t4-a-en2it-rit-soundfx-1087",
        "t4-a-en2it-rit-soundfx-1089",
        "t4-a-en2it-rit-soundfx-1090",
        "t4-a-en2it-rit-soundfx-1092",
        "t4-a-en2fr-rfr-soundfx-889",
        "t4-a-en2fr-rfr-soundfx-891",
        "t4-a-en2fr-rfr-soundfx-892",
        "t4-a-en2fr-rfr-soundfx-894",
        "t4-a-en2id-rid-soundfx-364",
        "t4-a-en2ja-rja-technical-115",
        "tl-sfx-ja2ko-rko-01",
        "tl-sfx-ja2ko-rko-02",
        "tl-sfx-ja2ko-ren-07",
        "tl-tr-en2ko-ren-game-dialogue-011",
        "tl-in-en2th-ren-game-14",
        "i4-a-hi2en-ren-soundfx-36-soundfx",
        "i4-a-en2ja-rja-soundfx-101-soundfx",
        "i4-a-pt2en-ren-soundfx-35-soundfx",
        # multiturn u4 verified stale-think / verbatim-regurgitation / hallucinated-edit / doubled-UI / Romaji defects
        "u4-multi-train-it2en-ren-dialogue-24",
        "u4-multi-train-de2en-ren-fiction-30",
        "u4-multi-train-ar2en-ren-technical-51",
        "u4-multi-train-en2es-res-multi-850",
        "u4-multi-train-ru2en-ren-multi-59",
        "u4-multi-train-en2id-rid-technical-383",
        "u4-multi-train-en2fr-rfr-howto-876",
        "u4-multi-train-en2it-rit-idiom-1093",
        "u4-multi-train-id2en-ren-howto-16",
        "u4-multi-train-en2es-res-technical-845",
        "u4-multi-train-pt2en-ren-dialogue-22",
        "u4-multi-train-en2fr-rfr-technical-909",
        "u4-multi-train-en2ko-rko-mixedsrc-62",
        "u4-multi-train-es2en-ren-ui-43",
        "u4-multi-train-it2en-ren-multi-56",
        "u4-multi-train-ja2en-ren-soundfx-32",
    }
)

_PLACEHOLDER_RX = re.compile(
    r"%(?:\d+\$)?(?:[sdif]|%)|\{[A-Za-z0-9_]+\}|</?color(?:=[^>\s]+)?>|\\[CVNI]\[\d+\]|\\G"
)
_PY_FENCE_RX = re.compile(r"```python\s*\n([\s\S]*?)```", re.I)
_MIXED_SCRIPT_WORD_RX = re.compile(
    r"(?:[A-Za-z]{2,}[\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\u0E00-\u0E7F\uAC00-\uD7A3]{2,}"
    r"|[\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\u0E00-\u0E7F\uAC00-\uD7A3]{2,}[A-Za-z]{2,})"
)
_TGT_FROM_ID_RX = re.compile(r"(?:^|-)([a-z]{2})2([a-z]{2})(?:-|$)")
_GEN_LANG_FROM_ID_RX = re.compile(r"(?:g4-gen|g4-anc-everyday|e6-gn-train|dlg|rft-cra)-([a-z]{2})-")
_META_JUDGE_RX = re.compile(
    r"(?:Användaren frågade om|men modellen svarade om|Här är ett korrekt svar|"
    r"The user asked (?:about|for)[^.\n]{1,60},?\s*but the model (?:answered|responded|replied)|"
    r"Here is a corrected (?:answer|translation|response):)",
    re.I,
)
_ARABIC_ISLAND_RX = re.compile(r"[\u0600-\u06FF]{2,}")
_RAW_EN_SFX_RX = re.compile(
    r"\*(?:Scree+ch|Splat|Swoosh|Vroo+m|K-?Chunk|Bang|Boom|Crash|Whoosh|Thump|Snap|Crack|Sshh+|Vrrr+|Tink)\b[^*\n]{0,16}\*",
    re.I,
)
_CTRL_BYTE_RX = re.compile(r"[\r\x00-\x08\x0b\x0c\x0e-\x1f]")
_NATIVE_DELIB_RX = re.compile(r"\b(?:Let me|Wait[,.!?\s]|Actually[,.!?\s]|Hmm|Hold on|Let's check)\b")
_CONDENSED_COT_RX = re.compile(
    r"^(?:The user (?:wants|asks|is asking)|The request is)[^.\n]{1,260}\.[\s\S]{0,160}\b(?:I (?:will|should|need to|'ll)|My plan is|The answer)",
    re.I,
)
_VALID_LANGS = frozenset(
    {"en", "ko", "ja", "zh", "es", "fr", "de", "pt", "it", "ru", "ar", "hi", "th", "vi", "id", "tr", "ms", "nl", "pl", "cs", "sv", "el", "uk"}
)


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _char_ngrams(s: str, n: int = 8) -> set[str]:
    t = _norm_ws(s)
    if len(t) < n:
        return set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def _extract_bodies(text: str, min_len: int = 40) -> list[str]:
    """Extract content-bearing paragraphs while excluding boilerplate instruction wrappers (`parts[0]`)."""
    parts = [_norm_ws(p) for p in str(text or "").split("\n\n") if _norm_ws(p)]
    if len(parts) >= 2:
        tail = [p for p in parts[1:] if len(p) >= min_len]
        if tail:
            return tail
    whole = _norm_ws(text)
    return [whole] if len(whole) >= min_len else []


def _infer_tgt_lang(row: dict[str, Any]) -> str | None:
    if row.get("lang") in _VALID_LANGS:
        return str(row["lang"])
    rid = str(row.get("id") or "")
    m = _TGT_FROM_ID_RX.search(rid)
    if m and m.group(2) in _VALID_LANGS:
        return m.group(2)
    m2 = _GEN_LANG_FROM_ID_RX.search(rid)
    if m2 and m2.group(1) in _VALID_LANGS:
        return m2.group(1)
    grp = str(row.get("group") or "")
    for code in _VALID_LANGS:
        if grp.endswith(f"-{code}"):
            return code
    return None


def _build_eval_firewall(eval_dir: Path) -> dict[str, Any]:
    """Index ALL 8 held-out eval suites for zero-tolerance contamination screening."""
    exact_prompts: set[str] = set()
    body_set: set[str] = set()
    batch_items: set[str] = set()
    ngram_meta: list[tuple[str, int]] = []
    ngram_inv: dict[str, list[int]] = collections.defaultdict(list)
    seen_ng_bodies: set[str] = set()

    for ef in sorted(eval_dir.glob("*.jsonl")):
        for raw in ef.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            eid = str(obj.get("id") or "")
            texts: list[str] = []
            if obj.get("prompt"):
                texts.append(str(obj["prompt"]))
            for key in ("turns", "messages"):
                for t in obj.get(key) or []:
                    if t.get("role") == "user" and t.get("content"):
                        texts.append(str(t["content"]))
            ref = obj.get("ref") or {}
            if isinstance(ref, dict):
                if ref.get("answer"):
                    texts.append(str(ref["answer"]))
                for sf_txt in (ref.get("seed_files") or {}).values():
                    if isinstance(sf_txt, str) and len(sf_txt) >= 40:
                        texts.append(sf_txt)
                for it in ref.get("items") or []:
                    if isinstance(it, dict):
                        for k in ("src", "dest", "s"):
                            val = _norm_ws(str(it.get(k) or ""))
                            if len(val) >= 25:
                                batch_items.add(val)
            for ent in obj.get("entries") or []:
                if isinstance(ent, dict) and ent.get("s"):
                    val = _norm_ws(str(ent["s"]))
                    if len(val) >= 25:
                        batch_items.add(val)
            for txt in texts:
                nt = _norm_ws(txt)
                if nt:
                    exact_prompts.add(nt)
                for b in _extract_bodies(txt, min_len=40):
                    body_set.add(b)
                    if len(b) >= 60 and b not in seen_ng_bodies:
                        seen_ng_bodies.add(b)
                        ng = _char_ngrams(b, n=8)
                        if len(ng) >= 12:
                            idx = len(ngram_meta)
                            ngram_meta.append((eid, len(ng)))
                            for gram in ng:
                                ngram_inv[gram].append(idx)
    return {
        "exact_prompts": exact_prompts,
        "bodies": body_set,
        "batch_items": [bi for bi in batch_items if len(bi) >= 35],
        "ngram_meta": ngram_meta,
        "ngram_inv": dict(ngram_inv),
    }


def _hits_eval_firewall(row: dict[str, Any], fw: dict[str, Any]) -> str | None:
    user_texts = [str(t.get("content") or "") for t in row.get("turns") or [] if t.get("role") == "user"]
    ans_texts = [str(t.get("answer") or "") for t in row.get("turns") or [] if t.get("role") == "assistant"]
    ngram_meta = fw["ngram_meta"]
    ngram_inv = fw["ngram_inv"]
    for u_idx, u in enumerate(user_texts):
        nu = _norm_ws(u)
        if nu in fw["exact_prompts"]:
            return "exact_prompt"
        for b in _extract_bodies(u, min_len=40):
            if b in fw["bodies"]:
                return "exact_body"
            for bi in fw["batch_items"]:
                if bi in b:
                    return "batch_item_sub"
            # On multi-turn follow-ups (u_idx > 0), only run fuzzy 8-gram on substantive passages (>=150 chars),
            # not short generic follow-up questions ("Summarize in two sentences"). Exact match still applies above!
            min_ng_len = 60 if u_idx == 0 else 150
            if len(b) >= min_ng_len:
                ng = _char_ngrams(b, n=8)
                n_ng = len(ng)
                if n_ng >= 12:
                    hits: collections.Counter[int] = collections.Counter()
                    for gram in ng:
                        postings = ngram_inv.get(gram)
                        if postings:
                            for idx in postings:
                                hits[idx] += 1
                    for idx, inter in hits.items():
                        eid, eng_len = ngram_meta[idx]
                        jacc = inter / (n_ng + eng_len - inter)
                        cont = inter / min(n_ng, eng_len)
                        if jacc >= 0.35 or cont >= 0.50:
                            return f"8gram({eid},j={jacc:.2f},c={cont:.2f})"
    for a in ans_texts:
        for b in _extract_bodies(a, min_len=60):
            if b in fw["bodies"]:
                return "exact_answer_body"
    return None


def _placeholders_preserved(user_txt: str, ans_txt: str) -> bool:
    src_ph = collections.Counter(_PLACEHOLDER_RX.findall(user_txt or ""))
    if not src_ph:
        return True
    ans_ph = collections.Counter(_PLACEHOLDER_RX.findall(ans_txt or ""))
    return all(ans_ph[k] >= v for k, v in src_ph.items())


def _python_fences_valid(ans_txt: str) -> bool:
    import textwrap

    for m in _PY_FENCE_RX.finditer(ans_txt or ""):
        code = textwrap.dedent(m.group(1)).strip()
        if not code:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            return False
    return True


def _has_mixed_script_splice(ans_txt: str, user_txt: str) -> bool:
    clean = re.sub(r"```[\s\S]*?```|`[^`\n]+`|https?://\S+", " ", ans_txt or "")
    for m in _MIXED_SCRIPT_WORD_RX.finditer(clean):
        tok = m.group(0)
        if tok in (user_txt or ""):
            continue
        # Ignore common legitimate units/acronyms attached to Korean/Greek/etc. like "MB의", "UTF8로", "API를", "JS의", "HTTP로"
        if re.fullmatch(r"[A-Z]{2,6}[가-힣]{1,3}", tok) or re.fullmatch(r"[A-Za-z]+(?:s|ed|ing)?", tok):
            continue
        # Specifically catch Greek/Arabic/Thai/Cyrillic glued with Latin lowercase inside one word
        if re.search(r"[a-z]{2,}[\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\u0E00-\u0E7F]|[\u0370-\u03FF\u0400-\u052F\u0600-\u06FF\u0E00-\u0E7F][a-z]{2,}", tok):
            return True
    return False


def _sanitize_focus(ans_txt: str, focus: Any) -> list[Any] | None:
    if not focus or not isinstance(focus, list):
        return None
    stripped = ans_txt.strip()
    ans_len = len(stripped)
    clean: list[Any] = []
    for item in focus:
        if not isinstance(item, list) or len(item) < 2:
            continue
        s, e = int(item[0]), int(item[1])
        if 0 <= s < e <= ans_len:
            span = stripped[s:e]
            # Drop pure punctuation/whitespace formatting-only spans
            if any(ch.isalnum() for ch in span):
                clean.append(item)
    return clean or None


def _has_any_issues(row: dict[str, Any]) -> bool:
    return any(bool(t.get("issues")) for t in (row.get("turns") or []) if t.get("role") == "assistant")


def _is_authentic_native_cot(row: dict[str, Any]) -> bool:
    """Only keep `effort='high'` on genuine zero-issue native Qwen4 CoT (never Gemma-condensed or edited rows)."""
    rid = str(row.get("id") or "")
    if row.get("effort") != "high" or _has_any_issues(row):
        return False
    if rid.startswith(("dlg-", "rft-", "e6-")):
        return False
    for t in row.get("turns") or []:
        if t.get("role") == "assistant":
            th = (t.get("think") or "").strip()
            if len(th) < 60 or _CTRL_BYTE_RX.search(th):
                return False
            # Reject Gemma-condensed retroactive summaries (both single- and multi-paragraph) lacking native deliberation
            if _CONDENSED_COT_RX.search(th) and not _NATIVE_DELIB_RX.search(th):
                return False
    return True


def _passes_target_hygiene(
    row: dict[str, Any],
    *,
    is_anchor: bool = False,
    check_para_parity: bool = False,
    check_think_alignment: bool = False,
) -> tuple[bool, str]:
    import p4_agentic_eval as pae
    import p4_lang

    turns = row.get("turns") or []
    rid = str(row.get("id") or "")
    grp = str(row.get("group") or "")
    user_all = "\n".join(str(t.get("content") or "") for t in turns if t.get("role") == "user")
    tgt = _infer_tgt_lang(row)
    ass_turns = [t for t in turns if t.get("role") == "assistant"]
    if not ass_turns:
        return False, "no_assistant"

    # Source prompt sanity: catch unexpected Arabic splices inside non-Arabic non-mixedsrc prompts
    if (
        "mixedsrc" not in rid
        and "-ar" not in rid
        and "ar2" not in rid
        and "2ar" not in rid
        and tgt != "ar"
        and _ARABIC_ISLAND_RX.search(user_all)
    ):
        return False, "src_arabic_splice"

    # Multi-turn identical-answer regurgitation check + Turn-0 placeholder check
    if len(ass_turns) > 1:
        seen_ans: set[str] = set()
        for t in ass_turns:
            na = _norm_ws(str(t.get("answer") or ""))
            if na in seen_ans:
                return False, "mt_verbatim_regurg"
            seen_ans.add(na)
        u0 = str(turns[0].get("content") or "")
        a0 = str(ass_turns[0].get("answer") or "")
        if not _placeholders_preserved(u0, a0):
            return False, "mt_t0_placeholder_lost"

    for t in ass_turns:
        ans = (t.get("answer") or "").strip()
        think = (t.get("think") or "").strip()
        if not ans:
            return False, "empty_answer"
        if _CTRL_BYTE_RX.search(ans):
            return False, "ctrl_byte_in_ans"
        if check_think_alignment and _CTRL_BYTE_RX.search(think):
            return False, "ctrl_byte_in_think"
        if _META_JUDGE_RX.search(ans):
            return False, "meta_judge_leak"
        if any(tok in ans for tok in ("<think>", "</think>", "<|im_end|>", "<tool_call>")):
            return False, "special_token_leak"
        if any(tok in think for tok in ("<think>", "</think>", "<|im_end|>")):
            return False, "think_special_token_leak"
        if pae.detect_cot_loop(think)[0]:
            return False, "cot_loop"
        if not is_anchor and pae.detect_answer_rep(ans)[0]:
            return False, "ans_rep"
        if _has_mixed_script_splice(ans, user_all):
            return False, "mixed_script_splice"
        if is_anchor and not _python_fences_valid(ans):
            return False, "invalid_python_fence"
        if len(ass_turns) == 1 and tgt:
            if p4_lang.foreign_where(ans, tgt, user_all):
                return False, f"foreign_script:{tgt}"
            if not is_anchor:
                if not _placeholders_preserved(user_all, ans):
                    return False, "placeholder_lost"
                # Catch wrong target language (including Latin->Latin like Turkish answer on ja2en!)
                keep_langs = {tgt, "ms"} if tgt == "id" else {tgt}
                off_l, tot_l = p4_lang.other_letters(ans, keep_langs, tgt)
                if tot_l >= 12 and (off_l / tot_l) >= 0.50:
                    return False, f"wrong_lang:{tgt}"
                if tgt == "ko":
                    for trap in ("서가", "자아자아", "가산", "그리모와르", "리버넌트", "베르세르커", "키아로스크로", "키아로스크로로"):
                        if trap not in user_all and pae.has_bad_content_trap(trap, ans):
                            return False, f"ko_trap:{trap}"
                # Raw copied English *SFX* in non-English soundfx rows
                if ("soundfx" in grp or "soundfx" in rid) and tgt != "en" and _RAW_EN_SFX_RX.search(ans):
                    return False, "raw_en_sfx"
        if check_para_parity and len(ass_turns) == 1:
            u0 = str(turns[0].get("content") or "")
            parts_u = [p.strip() for p in u0.split("\n\n") if p.strip()]
            if len(parts_u) >= 3:
                src_paras = len(parts_u) - 1
                ans_paras = len([p.strip() for p in ans.split("\n\n") if p.strip()])
                if ans_paras != src_paras:
                    return False, f"para_drift:{src_paras}->{ans_paras}"
        if check_think_alignment:
            if row.get("effort") in ("high", "medium", "xhigh") and len(think) < 60:
                return False, f"short_think:{len(think)}"
            for iss in t.get("issues") or []:
                if isinstance(iss, dict):
                    q = str(iss.get("quote") or "").strip()
                    if len(q) >= 2 and q in think and q not in ans:
                        return False, "stale_think_quote"
    return True, "ok"


def _to_clean_off_row(row: dict[str, Any], new_id: str | None = None) -> dict[str, Any]:
    """Convert a verified Gemma-4 translation/euro6/translit row to pure clean `effort='off'` (zero stale CoT!)."""
    out_turns: list[dict[str, Any]] = []
    for t in row["turns"]:
        if t["role"] == "assistant":
            ans = (t.get("answer") or "").strip()
            nt: dict[str, Any] = {"role": "assistant", "think": "", "answer": ans}
            foc = _sanitize_focus(ans, t.get("focus"))
            if foc:
                nt["focus"] = foc
            out_turns.append(nt)
        else:
            out_turns.append({"role": t["role"], "content": str(t.get("content") or "").strip()})
    res: dict[str, Any] = {
        "id": new_id or str(row["id"]),
        "group": str(row["group"]),
        "effort": "off",
        "tools": False,
        "history": "keep",
        "part": "r4-clean-off",
        "turns": out_turns,
    }
    if row.get("lang"):
        res["lang"] = str(row["lang"])
    parse_training_row(res)
    return res


def _to_clean_thinking_row(row: dict[str, Any], part_tag: str) -> dict[str, Any]:
    """Preserve a verified native-CoT anchor or clean unique multi-turn `u4-*` row."""
    effort = str(row.get("effort") or "high")
    out_turns: list[dict[str, Any]] = []
    for t in row["turns"]:
        if t["role"] == "assistant":
            ans = (t.get("answer") or "").strip()
            think = "" if effort == "off" else (t.get("think") or "").strip()
            nt: dict[str, Any] = {"role": "assistant", "think": think, "answer": ans}
            foc = _sanitize_focus(ans, t.get("focus"))
            if foc:
                nt["focus"] = foc
            out_turns.append(nt)
        else:
            out_turns.append({"role": t["role"], "content": str(t.get("content") or "").strip()})
    res: dict[str, Any] = {
        "id": str(row["id"]),
        "group": str(row["group"]),
        "effort": effort,
        "tools": False,
        "history": str(row.get("history") or "keep"),
        "part": part_tag,
        "turns": out_turns,
    }
    if row.get("lang"):
        res["lang"] = str(row["lang"])
    parse_training_row(res)
    return res


def _dedup_keys(row: dict[str, Any]) -> set[str]:
    u0 = next((str(t.get("content") or "") for t in row.get("turns") or [] if t.get("role") == "user"), "")
    keys: set[str] = set()
    nu = _norm_ws(u0)
    if nu:
        keys.add(nu)
    for b in _extract_bodies(u0, min_len=40):
        keys.add(b)
    return keys


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8", newline="\n")


def _has_major_issues(row: dict[str, Any]) -> bool:
    for t in row.get("turns") or []:
        if t.get("role") == "assistant":
            for iss in t.get("issues") or []:
                if isinstance(iss, dict) and iss.get("severity") == "major":
                    return True
    return False


def _stratified_split_val(
    pool: list[dict[str, Any]],
    n_val: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified round-robin holdout across `group` so every group is represented cleanly in val."""
    if not pool:
        return [], []
    target = min(n_val, max(1, len(pool) // 5))
    by_grp: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(pool):
        by_grp[str(r.get("group") or "")].append(i)
    for idxs in by_grp.values():
        rng.shuffle(idxs)
    grp_keys = sorted(by_grp.keys())
    rng.shuffle(grp_keys)
    v_idx: set[int] = set()
    while len(v_idx) < target:
        progressed = False
        for g in grp_keys:
            if len(v_idx) >= target:
                break
            if by_grp[g]:
                v_idx.add(by_grp[g].pop())
                progressed = True
        if not progressed:
            break
    val_out = [pool[i] for i in range(len(pool)) if i in v_idx]
    tr_out = [pool[i] for i in range(len(pool)) if i not in v_idx]
    return tr_out, val_out


def build_r4_non_agentic(src_data_dir: Path, out_data_dir: Path, *, seed: int = 20261221) -> dict[str, Any]:
    rng = random.Random(seed)
    eval_dir = src_data_dir / "eval_suites"
    fw = _build_eval_firewall(eval_dir)
    stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()

    def _canonical_base_id(rid: str) -> str:
        s = rid
        if s.startswith("off-"):
            s = s[4:]
        if s.endswith("__rep2"):
            s = s[:-6]
        return s

    # 1. Capability Anchors (`anchor-*` native CoT + clean `general-*`; drop `effort="low"`;
    #    convert major-edited `general-*` to clean `effort="off"` so zero stale think<->answer mismatch enters r4!)
    anchor_rows: list[dict[str, Any]] = []
    anc_raw = [
        json.loads(ln)
        for ln in (src_data_dir / "capability_anchors" / "00_base.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Prefer zero-issue authentic native-CoT rows first so clean native rows win deduplication
    anc_raw.sort(key=lambda r: (0 if _is_authentic_native_cot(r) else (1 if r.get("effort") == "off" else 2), str(r.get("id"))))
    for r in anc_raw:
        rid = str(r.get("id") or "")
        grp = str(r.get("group") or "")
        stats["anchors"]["raw"] += 1
        if rid.endswith("__rep2") or rid in BLOCKED_IDS or _canonical_base_id(rid) in BLOCKED_IDS:
            stats["anchors"]["drop_blocked_or_rep"] += 1
            continue
        if not grp.startswith(("general-", "anchor-")) or r.get("effort") == "low":
            stats["anchors"]["drop_group_or_low"] += 1
            continue
        hit = _hits_eval_firewall(r, fw)
        if hit:
            stats["anchors"][f"drop_eval:{hit.split('(')[0]}"] += 1
            continue
        dks = _dedup_keys(r)
        base_id = _canonical_base_id(rid)
        if rid in seen_ids or base_id in seen_ids or (dks & seen_keys):
            stats["anchors"]["drop_dup"] += 1
            continue
        keep_thinking = _is_authentic_native_cot(r)
        ok, why = _passes_target_hygiene(r, is_anchor=True, check_think_alignment=keep_thinking)
        if not ok:
            stats["anchors"][f"drop_hygiene:{why}"] += 1
            continue
        try:
            clean_r = (
                _to_clean_thinking_row(r, "r4-clean-anchor")
                if keep_thinking
                else _to_clean_off_row(r, new_id=f"r4-{base_id}")
            )
        except Exception as exc:
            stats["anchors"][f"drop_schema:{type(exc).__name__}"] += 1
            continue
        seen_ids.add(base_id)
        seen_ids.add(clean_r["id"])
        seen_keys.update(dks)
        anchor_rows.append(clean_r)
        stats["anchors"]["kept_high" if clean_r["effort"] == "high" else "kept_off"] += 1
        stats["anchors"]["kept"] += 1

    # 2. Multi-turn Conversation FIRST (before `core`, so clean unique `u4-*` multi-turn rows keep their Turn-0
    #    passages instead of losing them to single-turn `core`). Salvaged `u4-*` are converted to pure clean
    #    `effort="off"` because 61/63 legacy `u4-*` had major Gemma answer edits contradicting `<think>` plans;
    #    fresh `effort="high"` thinking multi-turn rows are drafted on-policy in `build_r4_agentic.py`.
    mt_pool: list[dict[str, Any]] = []
    for raw in (src_data_dir / "multiturn_conversation" / "00_base.jsonl").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        rid = str(r.get("id") or "")
        stats["multiturn"]["raw"] += 1
        if not rid.startswith("u4-") or rid.endswith("__rep2") or rid in BLOCKED_IDS:
            stats["multiturn"]["drop_non_u4_or_rep"] += 1
            continue
        hit = _hits_eval_firewall(r, fw)
        if hit:
            stats["multiturn"][f"drop_eval:{hit.split('(')[0]}"] += 1
            continue
        dks = _dedup_keys(r)
        if rid in seen_ids or (dks & seen_keys):
            stats["multiturn"]["drop_dup"] += 1
            continue
        ok, why = _passes_target_hygiene(r, is_anchor=False, check_think_alignment=False)
        if not ok:
            stats["multiturn"][f"drop_hygiene:{why}"] += 1
            continue
        try:
            clean_r = _to_clean_off_row(r, new_id=f"r4-{rid}")
        except Exception as exc:
            stats["multiturn"][f"drop_schema:{type(exc).__name__}"] += 1
            continue
        seen_ids.add(rid)
        seen_ids.add(clean_r["id"])
        seen_keys.update(dks)
        mt_pool.append(clean_r)
        stats["multiturn"]["kept"] += 1

    # 3. Core Translation (`trans-*` & `instr-*`, pure `effort="off"`, zero Gemma CoT!)
    core_pool: list[dict[str, Any]] = []
    core_raw = [
        json.loads(ln)
        for ln in (src_data_dir / "core_translation" / "00_base.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Prefer native `off-` rows over `high` rows when collapsing duplicates, drop `low`
    core_raw.sort(key=lambda r: (0 if r.get("effort") == "off" else 1, str(r.get("id"))))
    for r in core_raw:
        rid = str(r.get("id") or "")
        grp = str(r.get("group") or "")
        stats["core"]["raw"] += 1
        if rid.endswith("__rep2") or rid in BLOCKED_IDS or _canonical_base_id(rid) in BLOCKED_IDS:
            stats["core"]["drop_blocked_or_rep"] += 1
            continue
        if grp == "ldoc-ldoc" or r.get("effort") == "low":
            stats["core"]["drop_ldoc_or_low"] += 1
            continue
        hit = _hits_eval_firewall(r, fw)
        if hit:
            stats["core"][f"drop_eval:{hit.split('(')[0]}"] += 1
            continue
        dks = _dedup_keys(r)
        base_id = _canonical_base_id(rid)
        if base_id in seen_ids or (dks & seen_keys):
            stats["core"]["drop_dup"] += 1
            continue
        ok, why = _passes_target_hygiene(r, is_anchor=False, check_para_parity=(grp == "trans-multi"))
        if not ok:
            stats["core"][f"drop_hygiene:{why}"] += 1
            continue
        try:
            clean_r = _to_clean_off_row(r, new_id=f"r4-{base_id}")
        except Exception as exc:
            stats["core"][f"drop_schema:{type(exc).__name__}"] += 1
            continue
        seen_ids.add(base_id)
        seen_ids.add(clean_r["id"])
        seen_keys.update(dks)
        core_pool.append(clean_r)
        stats["core"]["kept"] += 1

    # 3. Euro6 Multilingual (`trans-*`, `instr-*`, `general-{everyday,coding,explain,writing}`; drop `multi`/`longform`/`plan`)
    euro_pool: list[dict[str, Any]] = []
    euro_raw = [
        json.loads(ln)
        for ln in (src_data_dir / "euro6_multilingual" / "00_base.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    euro_raw.sort(key=lambda r: (0 if r.get("effort") == "off" else 1, str(r.get("id"))))
    for r in euro_raw:
        rid = str(r.get("id") or "")
        grp = str(r.get("group") or "")
        stats["euro6"]["raw"] += 1
        if rid.endswith("__rep2") or rid in BLOCKED_IDS or _canonical_base_id(rid) in BLOCKED_IDS:
            stats["euro6"]["drop_blocked_or_rep"] += 1
            continue
        if grp in ("multi", "general-longform", "general-plan"):
            stats["euro6"]["drop_group"] += 1
            continue
        hit = _hits_eval_firewall(r, fw)
        if hit:
            stats["euro6"][f"drop_eval:{hit.split('(')[0]}"] += 1
            continue
        dks = _dedup_keys(r)
        base_id = _canonical_base_id(rid)
        if base_id in seen_ids or (dks & seen_keys):
            stats["euro6"]["drop_dup"] += 1
            continue
        is_gen = grp.startswith("general-")
        # All legacy euro6 rows had Gemma edits/condensed CoT -> pure clean `effort="off"`
        ok, why = _passes_target_hygiene(r, is_anchor=is_gen, check_think_alignment=False)
        if not ok:
            stats["euro6"][f"drop_hygiene:{why}"] += 1
            continue
        try:
            clean_r = _to_clean_off_row(r, new_id=f"r4-{base_id}")
        except Exception as exc:
            stats["euro6"][f"drop_schema:{type(exc).__name__}"] += 1
            continue
        seen_ids.add(base_id)
        seen_ids.add(clean_r["id"])
        seen_keys.update(dks)
        euro_pool.append(clean_r)
        stats["euro6"]["kept"] += 1

    # 4. Transliteration & SFX (`transliteration_sfx/00_base.jsonl` -> pure `effort="off"`, zero stale trap `<think>`!)
    translit_pool: list[dict[str, Any]] = []
    tl_raw = [
        json.loads(ln)
        for ln in (src_data_dir / "transliteration_sfx" / "00_base.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tl_raw.sort(key=lambda r: (0 if r.get("effort") == "off" else 1, str(r.get("id"))))
    for r in tl_raw:
        rid = str(r.get("id") or "")
        stats["translit"]["raw"] += 1
        if rid.endswith("__rep2") or rid in BLOCKED_IDS or _canonical_base_id(rid) in BLOCKED_IDS:
            stats["translit"]["drop_blocked_or_rep"] += 1
            continue
        hit = _hits_eval_firewall(r, fw)
        if hit:
            stats["translit"][f"drop_eval:{hit.split('(')[0]}"] += 1
            continue
        dks = _dedup_keys(r)
        base_id = _canonical_base_id(rid)
        if base_id in seen_ids or (dks & seen_keys):
            stats["translit"]["drop_dup"] += 1
            continue
        ok, why = _passes_target_hygiene(r, is_anchor=False)
        if not ok:
            stats["translit"][f"drop_hygiene:{why}"] += 1
            continue
        try:
            clean_r = _to_clean_off_row(r, new_id=f"r4-{base_id}")
        except Exception as exc:
            stats["translit"][f"drop_schema:{type(exc).__name__}"] += 1
            continue
        seen_ids.add(base_id)
        seen_ids.add(clean_r["id"])
        seen_keys.update(dks)
        translit_pool.append(clean_r)
        stats["translit"]["kept"] += 1

    # 6. Carve strictly disjoint Stratified Validation Splits BEFORE writing train shards!
    tr_core, val_core = _stratified_split_val(core_pool, 40, rng)
    tr_euro, val_euro = _stratified_split_val(euro_pool, 16, rng)
    tr_tl, val_tl = _stratified_split_val(translit_pool, 20, rng)
    tr_mt, val_mt = _stratified_split_val(mt_pool, 10, rng)
    tr_anc_raw, val_anc = _stratified_split_val(anchor_rows, 24, rng)

    # 6b. Rebalance `tr_anc` AFTER carving `val_anc` (keeps `val-r4-core.jsonl` 100% byte-identical!):
    # `r4a0` proved 449 verbose `effort="off"` `general-*` essays absorbed 64.3% of all learned tokens,
    # drowning out translation & causing Sandglass multiline Chinese notes (`0.257`). Keep 100% of
    # `effort="high"` anchors + compact `anchor-*` (`off`), drop massive `general-{longform,plan}` (`off`),
    # and cap `general-{everyday,coding,explain,writing}` (`off`) stratified by language.
    off_gen_caps = {
        "general-everyday": 64,
        "general-coding": 16,
        "general-explain": 16,
        "general-writing": 16,
    }
    tr_anc: list[dict[str, Any]] = []
    off_gen_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in tr_anc_raw:
        grp = str(r.get("group") or "")
        eff = str(r.get("effort") or "")
        if eff == "off" and grp in ("general-longform", "general-plan"):
            stats["anchors"]["rebalance_drop_long_essay"] += 1
            continue
        if eff == "off" and grp in off_gen_caps:
            off_gen_buckets[grp].append(r)
        else:
            tr_anc.append(r)
    for grp, cap in off_gen_caps.items():
        items = off_gen_buckets.get(grp) or []
        by_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            by_lang[_infer_tgt_lang(it) or "unk"].append(it)
        for lg in by_lang:
            # Prefer crisp, non-bloated answers so thinking-OFF stays concise on Sandglass/InstTrans
            by_lang[lg].sort(key=lambda x: (len(x["turns"][-1].get("answer") or ""), str(x.get("id"))))
        picked: list[dict[str, Any]] = []
        langs_ord = sorted(by_lang)
        idx = 0
        while len(picked) < cap:
            progressed = False
            for lg in langs_ord:
                if idx < len(by_lang[lg]) and len(picked) < cap:
                    picked.append(by_lang[lg][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        stats["anchors"][f"rebalance_drop_{grp}"] += max(0, len(items) - len(picked))
        tr_anc.extend(picked)
    tr_anc.sort(key=lambda x: str(x.get("id") or ""))

    # Write clean `data_r4/` directory structure + READMEs (marking `loop_exit_antidotes` intentionally empty)
    for cat in (
        "capability_anchors",
        "core_translation",
        "euro6_multilingual",
        "transliteration_sfx",
        "multiturn_conversation",
        "tool_calling_batch",
        "loop_exit_antidotes",
        "validation",
    ):
        (out_data_dir / cat).mkdir(parents=True, exist_ok=True)
        rm = out_data_dir / cat / "README.md"
        if not rm.exists():
            rm.write_text(f"# Clean-Slate `r4` {cat}\n\nSanitized via `refinedml.data.build_r4_corpus`.\n", encoding="utf-8", newline="\n")
    (out_data_dir / "loop_exit_antidotes" / ".intentionally_empty").write_text(
        "Legacy PrefixExitRow truncation antidotes are permanently retired in r4.\n", encoding="utf-8", newline="\n"
    )

    _write_jsonl(out_data_dir / "capability_anchors" / "05_r4_anchors.jsonl", tr_anc)
    _write_jsonl(out_data_dir / "core_translation" / "05_r4_core_off.jsonl", tr_core)
    _write_jsonl(out_data_dir / "euro6_multilingual" / "05_r4_euro6.jsonl", tr_euro)
    _write_jsonl(out_data_dir / "transliteration_sfx" / "05_r4_translit_off.jsonl", tr_tl)
    _write_jsonl(out_data_dir / "multiturn_conversation" / "05_r4_multiturn_u4.jsonl", tr_mt)

    _write_jsonl(out_data_dir / "validation" / "val-r4-core.jsonl", [*val_core, *val_anc])
    _write_jsonl(out_data_dir / "validation" / "val-r4-euro6-translit.jsonl", [*val_euro, *val_tl])
    _write_jsonl(out_data_dir / "validation" / "val-r4-multiturn.jsonl", val_mt)

    summary = {
        "train": {
            "capability_anchors": len(tr_anc),
            "core_translation": len(tr_core),
            "euro6_multilingual": len(tr_euro),
            "transliteration_sfx": len(tr_tl),
            "multiturn_conversation": len(tr_mt),
            "total": len(tr_anc) + len(tr_core) + len(tr_euro) + len(tr_tl) + len(tr_mt),
        },
        "validation": {
            "val-r4-core": len(val_core) + len(val_anc),
            "val-r4-euro6-translit": len(val_euro) + len(val_tl),
            "val-r4-multiturn": len(val_mt),
            "total": len(val_core) + len(val_anc) + len(val_euro) + len(val_tl) + len(val_mt),
        },
        "stats": {k: dict(v) for k, v in stats.items()},
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("data_r4"))
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args(argv)
    summary = build_r4_non_agentic(resolve_path(args.src_data_dir), resolve_path(args.out_dir), seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
