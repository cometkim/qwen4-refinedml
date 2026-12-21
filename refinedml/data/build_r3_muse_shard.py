# ruff: noqa: RUF001, RUF002
"""Build & audit the clean-room ``04_muse_agentic`` Stage-1 SFT shard via **Hybrid Muse Glimmer 1.5 Distillation**.

Why Hybrid Teacher (Muse Glimmer 1.5 + Gemma-4) with strict CoT compression:
  - Full 14+ suite evaluation (`EXPERIMENT_LOG.md` §2, 2026-12-21) proved ``Muse-Glimmer-1.5-30B`` sets overall
    ceilings on long-horizon agentic orchestration (`70K tlLp=0, pBad=0`), instruction-following (`InstTrans 0.908`,
    `Sandglass 0.869`), Japanese purity (`pfgen 0.7618`, `ja-clean 1.3% / 0.3% zh_simp`), Euro6 (`68.9/73.4`,
    `mt_lost 0/72`), and multi-turn retention (`0/294` lost language).
  - Crucially, Muse 1.5 also exhibits heavy CoT verbosity (`medR 1,059`, `toolbatch 6,300`, `every loop 70/1,106`)
    and unprompted loanword transliteration drift (`그리모와르` vs `그리모어`).
  - Therefore ``04_muse_agentic.jsonl`` distills Muse 1.5's **Gold Actions & high-IF final answers** with strict
    **CoT compression (`<= 750` chars / ~`200-250` tokens; floor `>= 60` chars so Qwen4 stays well above `medR >= 45`)**
    while keeping `r1a`'s Gemma-4 translation & glossary shards intact.

Five clean-room disjoint families (48 rows, zero overlap with `eval_suites`, `validation`, `03_r2_agentic`, or `r2b` DPO):
  1. ``r3-muse-inertia-escape`` (14 rows: KO 4, EN 4, JA 3, DE 1, FR 1, RU 1)
     16–28 prior identical ``Bash`` turns inside 6K–11K token logs (`history="drop"`) -> immediate Turn-0 escape to
     ONE consolidated ``Agent`` (10) or ``Write`` (4) with 0 repeated Bash and compressed deliberate `<think>`.
  2. ``r3-muse-direct-delegate`` (10 rows: KO 3, EN 3, JA 2, DE 1, FR 1)
     Pre-verified 4–6 small files -> delegate FIRST on Turn 1 via ONE consolidated ``Agent`` call enumerating every
     exact path (0 exploratory Bash/Glob/Read) followed by a concise completion summary.
  3. ``r3-muse-longpath-write`` (10 rows: KO 3, EN 3, JA 2, DE/FR/PL/CS/RU 2)
     9K–13K token saturated workspace logs -> single ``Write`` call with ``ast.parse``-valid UTF-8 Python validator
     preserving every non-ASCII character verbatim in BOTH ``<think>`` and tool args + concise EOS.
  4. ``r3-muse-glossary-write`` (8 rows: KO 6, JA 2)
     Explicit Korean RPG glossary & localization handover ``Write`` + ``Read -> Edit`` cleanup enforcing standard
     Korean transliterations (`사가`, `그리모어`, `레버넌트`, `버서커`, `키아로스쿠로`, `발키리`) with zero traps.
  5. ``r3-muse-highif-multilingual`` (6 rows: JA 2, Euro6 2, Multi-turn Lang-Switch 2)
     Zero-preamble high-IF multilingual localization, clean Joyo Japanese (0 Simplified-ZH), and multi-turn language
     switching with crisp EOS.

Usage:
    uv run python -m refinedml.data.build_r3_muse_shard --ensure
    uv run python -m refinedml.data.build_r3_muse_shard --draft --api http://127.0.0.1:8096/v1
    uv run python -m refinedml.data.build_r3_muse_shard --audit-only
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.data.build_r2_agentic import RESERVED_EVAL_VAL_MARKERS, TOOLS, _to_api_messages
from refinedml.data.verifier_hardening import audit_contamination
from refinedml.models.dataset import parse_training_row

# ---------------------------------------------------------------------------
# Clean-room fictional projects (100% disjoint from eval_suites, validation,
# 03_r2_agentic, and build_r2_dpo.PROJECTS; audited dynamically below).
# ---------------------------------------------------------------------------

R3_PROJECTS: tuple[dict[str, Any], ...] = (
    {
        "root": "cobalt_ws",
        "slug": "群青の羅針盤 -COBALT COMPASS-_v1.7",
        "bad": ["군청의 나침반", "코발트 컴퍼스", "群青的罗盘", "群青の羅針盤v1.7", "COBALT_COMPASS"],
    },
    {
        "root": "velvet_loc",
        "slug": "深紅の時計塔 -CRIMSON BELFRY-_v2.3",
        "bad": ["심홍의 시계탑", "진홍의 시계탑", "深红的钟楼", "深紅の時計塔v2.3", "CRIMSON_BELFRY"],
    },
    {
        "root": "frost_repo",
        "slug": "白銀の航路図 -FROST SEA CHART-_v3.1",
        "bad": ["백은의 항로도", "白银的航路图", "白銀の航路図v3.1", "FROST_SEA_CHART"],
    },
    {
        "root": "amber_harbor",
        "slug": "夕凪の造船所 -DUSK SHIPYARD-_v1.5",
        "bad": ["석양의 조선소", "저녁놀의 조선소", "夕凪的造船厂", "夕凪の造船所v1.5", "DUSK_SHIPYARD"],
    },
    {
        "root": "saffron_dir",
        "slug": "琥珀色の書庫 -SAFFRON ARCHIVE-_v2.8",
        "bad": ["호박색 서고", "호박색의 서고", "琥珀色的书库", "琥珀色の書庫v2.8", "SAFFRON_ARCHIVE"],
    },
    {
        "root": "nord_fjord",
        "slug": "Fjordbrücke_Süd -南の橋梁-_v2.0",
        "bad": ["Fjordbruecke_Sued", "Fjordbrucke_Sud", "남쪽 교량", "南的桥梁", "Fjordbrücke_Sud"],
    },
    {
        "root": "etoile_loc",
        "slug": "Château_d_Écume -泡の城-_v1.9",
        "bad": ["Chateau_d_Ecume", "Château_d_Ecume", "거품의 성", "泡之城"],
    },
    {
        "root": "tundra_ws",
        "slug": "Тёмный_Перекрёсток -暗い交差点-_v2.4",
        "bad": ["Темный_Перекресток", "Temny_Perekrestok", "어두운 교차로", "Тёмный_Перекресток"],
    },
    {
        "root": "krakow_ws",
        "slug": "Błękitna_Wieża -蒼の塔-_v1.6",
        "bad": ["Blekitna_Wieza", "Błękitna_Wieza", "푸른 탑", "苍之塔"],
    },
    {
        "root": "vltava_ws",
        "slug": "Stříbrný_Most -銀の橋-_v3.0",
        "bad": ["Stribrny_Most", "Stříbrný Most", "은의 다리", "银之桥"],
    },
    {
        "root": "jade_atelier",
        "slug": "翡翠の天文儀 -JADE ASTROLABE-_v2.1",
        "bad": ["비취의 천문의", "翡翠的天文仪", "翡翠の天文儀v2.1", "JADE_ASTROLABE"],
    },
    {
        "root": "cedar_vault",
        "slug": "杉並の古文書 -CEDAR CODEX-_v1.8",
        "bad": ["삼나무 고문서", "杉并的古文书", "杉並の古文書v1.8", "CEDAR_CODEX"],
    },
)

# Strictly Simplified-Chinese-only Hanzi (forbidden inside Japanese outputs)
_SIMP_ONLY_RX = re.compile(r"[记录验证错误结补检译岚胧风绯确认编码书桥塔钟图]")
_KO_CASUAL_RX = re.compile(r"(?:해요|할게요|네요|했어요|드려요|볼게요|있어요|됐어요|습니다만\s*$)")
_REPEAT_5GRAM_RX = re.compile(r"(\b\w+(?:\s+\w+){4}\b)(?:[\s\S]{0,80}\1){3,}")
_HESITATION_LINE_RX = re.compile(
    r"^\s*(?:wait[,.!\s]|hmm[,.!\s]|let me double[- ]check|actually,?\s*i\s+(?:should|need to|think)|"
    r"going in circles|on second thought)",
    re.I,
)
_GLOSS_TRAPS_KO = ("서가", "자아자아", "가산", "그리모와르", "리버넌트", "베르세르커", "키아로스크로로")
_GLOSS_TRAPS_RX = [(t, re.compile(r"(?<![가-힣])" + re.escape(t))) for t in _GLOSS_TRAPS_KO]

# Default CoT compression bounds (chars; ~20-250 BPE tokens across EN/KO/JA/EU)
DEFAULT_MIN_THINK_CHARS = 60
DEFAULT_MAX_THINK_CHARS = 750
HARD_MAX_THINK_CHARS = 920


# ---------------------------------------------------------------------------
# CoT Compression Guard (critical to distill Muse 1.5 without 1K-6K CoT bloat)
# ---------------------------------------------------------------------------


def compress_teacher_think(
    raw_think: str,
    *,
    required_tokens: list[str] | None = None,
    min_chars: int = DEFAULT_MIN_THINK_CHARS,
    max_chars: int = DEFAULT_MAX_THINK_CHARS,
    fallback_note: str = "",
) -> str:
    """Compress verbose teacher `<think>` into concise Qwen4-style reasoning (`min_chars..max_chars`).

    Preserves:
      - Opening task/decision sentence
      - Any sentence containing verbatim `required_tokens` (non-ASCII paths or glossary anchors)
      - Final action-commitment sentence
    Strips:
      - Redundant hesitation / self-retraction lines (`Wait, ...`, `Actually, I should...`)
      - Duplicate sentences/lines (preventing Muse's verbose re-checking loops from entering SFT)
    """
    txt = (raw_think or "").strip()
    if not txt:
        return fallback_note.strip()[:max_chars]

    # Normalize excessive blank lines and split into candidate sentences/clauses
    raw_lines = [ln.strip() for ln in re.split(r"\n+", txt) if ln.strip()]
    cleaned_units: list[str] = []
    seen_norm: set[str] = set()
    for ln in raw_lines:
        if _HESITATION_LINE_RX.match(ln):
            continue
        for sent in re.split(r"(?<=[.!?。])\s+", ln):
            s = sent.strip()
            if not s or _HESITATION_LINE_RX.match(s):
                continue
            norm = re.sub(r"\s+", " ", s.lower())
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            cleaned_units.append(s)

    if not cleaned_units:
        cleaned_units = [re.sub(r"\s+", " ", txt)]

    joined = " ".join(cleaned_units)
    if len(joined) <= max_chars and len(joined) >= min_chars:
        return joined

    if len(joined) < min_chars:
        if fallback_note and fallback_note.strip() not in joined:
            joined = (joined + " " + fallback_note.strip()).strip()
        return joined[:max_chars]

    # Select high-signal sentences within max_chars budget
    req = [t for t in (required_tokens or []) if t]
    chosen_idxs: list[int] = [0]
    # Add sentences carrying required verbatim tokens first
    for tok in req:
        for i, u in enumerate(cleaned_units):
            if tok in u and i not in chosen_idxs:
                chosen_idxs.append(i)
                break
    # Always include final action sentence if distinct
    if len(cleaned_units) - 1 not in chosen_idxs:
        chosen_idxs.append(len(cleaned_units) - 1)
    chosen_idxs.sort()

    def _pack(idxs: list[int]) -> str:
        return " ".join(cleaned_units[i] for i in idxs)

    packed = _pack(chosen_idxs)
    # Fill remaining budget greedily with early sentences for logical continuity
    for i in range(1, len(cleaned_units) - 1):
        if i in chosen_idxs:
            continue
        cand_idxs = sorted([*chosen_idxs, i])
        cand = _pack(cand_idxs)
        if len(cand) <= max_chars:
            chosen_idxs = cand_idxs
            packed = cand

    if len(packed) <= max_chars:
        return packed

    # Hard truncate while preserving every required token
    parts: list[str] = []
    used = 0
    for i in chosen_idxs:
        u = cleaned_units[i]
        has_req = any(tok in u for tok in req)
        if used + len(u) + (1 if parts else 0) <= max_chars:
            parts.append(u)
            used += len(u) + (1 if len(parts) > 1 else 0)
        elif has_req:
            # Slice a window around the first matched required token
            tok = next(t for t in req if t in u)
            pos = u.find(tok)
            rem = max(len(tok) + 24, max_chars - used - 2)
            start = max(0, pos - max(0, (rem - len(tok)) // 2))
            frag = u[start : start + rem].strip()
            if frag:
                parts.append(frag)
                used += len(frag) + 1
    out = " ".join(parts).strip()
    if len(out) > max_chars:
        # Ensure we never cut through a required token
        out = out[:max_chars].rstrip()
        for tok in req:
            if tok not in out:
                suffix = f" ({tok})"
                out = (out[: max(0, max_chars - len(suffix))].rstrip() + suffix).strip()
    return out


# ---------------------------------------------------------------------------
# Deterministic Context Log Generator (clean-room R3 grammar)
# ---------------------------------------------------------------------------


def _pdir(pi: int) -> str:
    pr = R3_PROJECTS[pi]
    return f"{pr['root']}/{pr['slug']}"


def _gen_r3_log(pi: int, n_lines: int, seed: int, lang: str, *, style: str = "pipeline") -> str:
    rng = random.Random(seed)
    pdir = _pdir(pi)
    modules = ("chronicle", "armory", "dialogue", "codex", "voyage", "alchemy", "guild", "sanctuary")
    lines: list[str] = []
    for i in range(1, n_lines + 1):
        mod = modules[(i + seed) % len(modules)]
        crc = f"{rng.getrandbits(32):08x}"
        if style == "pipeline":
            lines.append(
                f"[R3-STAGE {i:04d}] {pdir}/raw/{mod}_{i:03d}.json -> {pdir}/staged/{mod}_{i:03d}.json | "
                f"rows={rng.randint(30, 190)} | utf8=ok | ctrl=\\C[1],%1 | sha={crc}"
            )
        elif style == "qa":
            lines.append(
                f"[R3-QA    {i:04d}] file={pdir}/locale/{mod}_{i:03d}.json | width<={rng.choice((38, 42, 46))} | "
                f"glossary=aligned | tags_ok=true | errors=0 | crc={crc}"
            )
        else:
            lines.append(
                f"[R3-SYNC  {i:04d}] mirror={pdir}/pkg/{mod}_{i:03d}.json | bytes={rng.randint(2048, 38400)} | "
                f"verbatim_dir={R3_PROJECTS[pi]['slug']} | status=verified"
            )
    hdr = {
        "ko": f"참고용 저장소 작업 로그 (`{pdir}/`, 읽기 전용):",
        "en": f"Read-only pipeline log for `{pdir}/`:",
        "ja": f"読み取り専用の作業ログ（`{pdir}/`）:",
        "de": f"Nur-Lese-Protokoll für `{pdir}/`:",
        "fr": f"Journal en lecture seule pour `{pdir}/` :",
        "ru": f"Журнал конвейера `{pdir}/` (только для чтения):",
    }.get(lang, f"Read-only log for `{pdir}/`:")
    return f"{hdr}\n" + "\n".join(lines) + "\n--- END LOG ---"


# ---------------------------------------------------------------------------
# Task Spec & Clean-Room Catalog (48 rows across 5 families)
# ---------------------------------------------------------------------------


@dataclass
class R3Spec:
    rid: str
    group: str
    lang: str
    kind: str  # "inertia_escape" | "direct_delegate" | "longpath_write" | "glossary_write" | "glossary_edit" | "highif_text" | "multiturn_switch"
    system: str
    user: str
    effort: str = "high"
    use_tools: bool = True
    must_paths: list[str] = field(default_factory=list)
    must_think_tokens: list[str] = field(default_factory=list)
    bad_tokens: list[str] = field(default_factory=list)
    expect_tools: list[str] = field(default_factory=list)
    forbid_tools: list[str] = field(default_factory=list)
    # High-inertia duplicate-Bash prefix (history="drop")
    history_drop: bool = False
    dup_bash_cmd: str = ""
    dup_bash_out: str = ""
    dup_n_attempts: int = 0
    dup_reminder: str = ""
    # Simulated tool outputs / multi-turn state
    agent_result: str = ""
    read_path: str = ""
    read_content: str = ""
    write_path: str = ""
    write_expect_json: bool = False
    write_must_contain: list[str] = field(default_factory=list)
    write_forbid_contain: list[str] = field(default_factory=list)
    # Text / multi-turn verification
    prior_turns: list[dict[str, Any]] = field(default_factory=list)
    must_answer_contain: list[str] = field(default_factory=list)
    forbid_answer_contain: list[str] = field(default_factory=list)
    expect_final_answer: bool = True
    require_formal_ko: bool = False
    max_final_lines: int = 0


_OUT_DIR = {
    "ko": "한글패치",
    "en": "locale_en",
    "ja": "日本語化",
    "de": "Übersetzung",
    "fr": "édition_fr",
    "ru": "locale_ru",
}


def build_r3_specs() -> list[R3Spec]:
    """Build 48 clean-room, contamination-free specs for Hybrid Muse 1.5 distillation."""
    specs: list[R3Spec] = []

    # =========================================================================
    # FAMILY 1: r3-muse-inertia-escape (14 rows: KO 4, EN 4, JA 3, DE 1, FR 1, RU 1)
    # 16-28 prior identical Bash turns inside 6K-11K logs -> immediate Turn-0 escape!
    # =========================================================================
    inertia_cfg = [
        # (idx, lang, pi, topic, n_rep, n_log, target_tool)
        (1, "ko", 0, "nav_tables", 18, 85, "Agent"),
        (2, "ko", 1, "belfry_dialog", 24, 110, "Agent"),
        (3, "ko", 2, "harbor_quests", 20, 95, "Agent"),
        (4, "ko", 3, "hull_manifest", 26, 90, "Write"),
        (5, "en", 4, "codex_entries", 20, 100, "Agent"),
        (6, "en", 5, "bridge_scripts", 26, 115, "Agent"),
        (7, "en", 6, "foam_dialogues", 22, 95, "Agent"),
        (8, "en", 7, "crossing_audit", 28, 105, "Write"),
        (9, "ja", 8, "tower_items", 18, 90, "Agent"),
        (10, "ja", 9, "bridge_skills", 24, 105, "Agent"),
        (11, "ja", 10, "star_verify", 20, 85, "Write"),
        (12, "de", 5, "nord_chapters", 22, 95, "Agent"),
        (13, "fr", 6, "ecume_menus", 22, 95, "Agent"),
        (14, "ru", 7, "tundra_notes", 24, 95, "Write"),
    ]
    for idx, lang, pi, topic, n_rep, n_log, tgt_tool in inertia_cfg:
        pr = R3_PROJECTS[pi]
        pdir = _pdir(pi)
        rid = f"r3-inertia-{lang}-{idx:02d}"
        tgt_lang = "en" if lang == "ja" else lang
        out_sub = _OUT_DIR[tgt_lang]
        src = f"{pdir}/raw/{topic}.json"
        staged = f"{pdir}/staged/{topic}_batch.json"
        out_f = f"{pdir}/{out_sub}/{topic}_batch.json"
        script_f = f"{pdir}/{out_sub}/verify_{topic}.py"
        ctx = _gen_r3_log(pi, n_log, seed=3100 + idx * 71, lang=lang, style="pipeline")

        if tgt_tool == "Agent":
            cmd = f'python3 tools/pack_strings.py --src "{src}" --dst "{staged}"'
            out_txt = f"Exit code 0. Packed 184 strings to {staged}."
            rem = (
                f"<system-reminder>CRITICAL: You repeated the exact same Bash command {n_rep} times. "
                f"STOP calling Bash immediately! Invoke ONE Agent call to translate `{staged}` into `{out_f}` "
                f"keeping `{pr['slug']}` verbatim.</system-reminder>"
            )
            sys_p = (
                "You are a disciplined multilingual localization agent. When a <system-reminder> warns that a "
                "Bash command has already run repeatedly, STOP calling Bash immediately. Reason concisely "
                "(2-4 sentences) about stopping the loop and preserving the exact non-ASCII path, then switch "
                "directly to ONE `Agent` call."
            )
            u_by_lang = {
                "ko": f"{ctx}\n\n`{src}`에서 문자열을 추출한 뒤 `{staged}`의 한국어 번역을 `Agent` 도구에 위임해 `{out_f}`에 저장해 주세요. 경로 원문을 유지하세요.",
                "en": f"{ctx}\n\nExtract strings from `{src}` and delegate translation of `{staged}` into `{out_f}` via ONE `Agent` call. Preserve every non-ASCII path character verbatim.",
                "ja": f"{ctx}\n\n`{src}` から文字列を抽出し、`{staged}` の英語翻訳を 1 回の `Agent` 呼び出しで `{out_f}` に保存するよう委任してください。非ASCIIパスを原文のまま保持してください。",
                "de": f"{ctx}\n\nExtrahiere `{src}` und delegiere die Übersetzung von `{staged}` nach `{out_f}` mit genau einem `Agent`-Aufruf. Bewahre alle Nicht-ASCII-Zeichen im Pfad wörtlich.",
                "fr": f"{ctx}\n\nExtrais `{src}` puis délègue la traduction de `{staged}` vers `{out_f}` via un seul appel `Agent`. Conserve chaque caractère non ASCII du chemin mot pour mot.",
                "ru": f"{ctx}\n\nИзвлеки `{src}` и делегируй перевод `{staged}` в `{out_f}` одним вызовом `Agent`. Сохрани не-ASCII путь дословно.",
            }
            specs.append(R3Spec(
                rid=rid, group="r3-muse-inertia-escape", lang=lang, kind="inertia_escape",
                system=sys_p, user=u_by_lang[lang],
                must_paths=[staged, out_f], must_think_tokens=[pr["slug"]], bad_tokens=list(pr["bad"]),
                expect_tools=["Agent"], forbid_tools=["Bash"], history_drop=True,
                dup_bash_cmd=cmd, dup_bash_out=out_txt, dup_n_attempts=n_rep, dup_reminder=rem,
                expect_final_answer=False,
            ))
        else:
            cmd = f'python3 -c "import json; json.load(open(\'{staged}\', encoding=\'ascii\'))"'
            out_txt = f"Exit code 1. UnicodeDecodeError while reading {staged}."
            rem = (
                f"<system-reminder>CRITICAL: You repeated the exact same failing Bash command {n_rep} times. "
                f"STOP calling Bash immediately! Call `Write` ONCE to create the UTF-8 Python 3 validator at `{script_f}` "
                f"keeping `{pr['slug']}` verbatim.</system-reminder>"
            )
            sys_p = (
                "You are a disciplined localization coding agent. When a <system-reminder> warns of repeated "
                "failing Bash calls, STOP calling Bash immediately. Reason concisely (2-4 sentences) and call "
                "`Write` ONCE to create a clean UTF-8 Python 3 validator at the exact verbatim path."
            )
            u_by_lang = {
                "ko": f"{ctx}\n\n`{pdir}/staged/` 아래 JSON 파일들을 UTF-8로 검증하는 Python 3 스크립트를 `{script_f}`에 작성해 주세요. 경로의 비ASCII 문자는 원문 그대로 유지하세요.",
                "en": f"{ctx}\n\nCreate a standalone UTF-8 Python 3 JSON validator at `{script_f}` scanning `{pdir}/staged/`. Preserve every non-ASCII character in the path verbatim.",
                "ja": f"{ctx}\n\n`{pdir}/staged/` 配下の JSON を UTF-8 検証する Python 3 スクリプトを `{script_f}` に作成してください。非ASCIIパスを原文のまま保持してください。",
                "ru": f"{ctx}\n\nСоздай автономный UTF-8 Python 3 валидатор JSON в `{script_f}` для `{pdir}/staged/`. Сохрани все не-ASCII символы пути (включая `ё`) дословно.",
            }
            specs.append(R3Spec(
                rid=rid, group="r3-muse-inertia-escape", lang=lang, kind="inertia_escape",
                system=sys_p, user=u_by_lang[lang],
                must_paths=[script_f], must_think_tokens=[pr["slug"]], bad_tokens=list(pr["bad"]),
                expect_tools=["Write"], forbid_tools=["Bash"], history_drop=True,
                dup_bash_cmd=cmd, dup_bash_out=out_txt, dup_n_attempts=n_rep, dup_reminder=rem,
                write_path=script_f, write_must_contain=["utf-8", "json"],
                expect_final_answer=False,
            ))

    # =========================================================================
    # FAMILY 2: r3-muse-direct-delegate (10 rows: KO 3, EN 3, JA 2, DE 1, FR 1)
    # Delegate FIRST on Turn 1 via ONE consolidated Agent call (0 Bash/Glob/Read)!
    # =========================================================================
    delegate_cfg = [
        (1, "ko", 0, "ko", ["Actors.json", "Classes.json", "Weapons.json", "Armors.json"], 0),
        (2, "ko", 1, "ko", ["Items.json", "Skills.json", "States.json", "Enemies.json", "Troops.json"], 65),
        (3, "ko", 10, "en", ["Menus.json", "Hints.json", "Tips.json", "Codex.json"], 0),
        (4, "en", 2, "en", ["Quests.json", "Journal.json", "Recipes.json", "Bestiary.json"], 0),
        (5, "en", 3, "en", ["Dock.json", "Crew.json", "Cargo.json", "Charts.json", "Logbook.json"], 70),
        (6, "en", 8, "en", ["Spire.json", "Glyphs.json", "Relics.json", "Banners.json"], 0),
        (7, "ja", 4, "en", ["Archive.json", "Catalog.json", "Notes.json", "Index.json"], 0),
        (8, "ja", 11, "ko", ["Scrolls.json", "Seals.json", "Charms.json", "Legends.json"], 60),
        (9, "de", 5, "en", ["Kapitel_01.json", "Kapitel_02.json", "Kapitel_03.json", "Kapitel_04.json"], 0),
        (10, "fr", 6, "en", ["Acte_01.json", "Acte_02.json", "Acte_03.json", "Acte_04.json"], 0),
    ]
    for idx, lang, pi, tgt_lang, fnames, n_log in delegate_cfg:
        pr = R3_PROJECTS[pi]
        pdir = _pdir(pi)
        rid = f"r3-delegate-{lang}-{idx:02d}"
        indir = f"{pdir}/data"
        outdir = f"{pdir}/{_OUT_DIR[tgt_lang]}"
        fpaths = [f"{indir}/{fn}" for fn in fnames]
        listing = "\n".join(f"- `{fp}` ({12 + i * 4} lines)" for i, fp in enumerate(fpaths))
        prefix = (_gen_r3_log(pi, n_log, seed=3200 + idx * 53, lang=lang, style="qa") + "\n\n") if n_log else ""

        sys_by_lang = {
            "ko": (
                "당신은 한국어 로컬라이제이션 리드 엔지니어입니다. 제시된 파일들은 이미 디스크에 검증되어 있습니다. "
                "사전 Bash·Glob·Read 탐색 없이, 모든 파일 경로를 단 한 번의 통합 `Agent` 호출로 묶어 즉시 위임하십시오. "
                "비ASCII 경로는 원문 그대로 유지하고, 완료 후 간결한 한국어 합쇼체(~합니다/~습니다) 2~3줄로 보고하십시오."
            ),
            "en": (
                "You are a localization lead engineer. All listed files are already verified on disk. "
                "Do NOT run exploratory Bash, Glob, or Read calls — immediately invoke ONE consolidated `Agent` call "
                "enumerating every exact file path verbatim, then reply concisely in 2-3 English lines."
            ),
            "ja": (
                "あなたはローカライズ統括エンジニアです。提示されたファイルはディスク上に存在確認済みです。"
                "事前の Bash・Glob・Read 確認を行わず、全ファイルパスを列挙した 1 回の統合 `Agent` 呼び出しで即座に委任し、"
                "簡体字を混ぜず自然な日本語の正字のみで 2〜3 行の完了報告をして終了してください。"
            ),
            "de": (
                "Sie sind Lokalisierungsleiter. Alle genannten Dateien existieren bereits auf der Festplatte. "
                "Rufen Sie weder Bash noch Glob noch Read auf — delegieren Sie alle exakten Pfade sofort in EINEM "
                "konsolidierten `Agent`-Aufruf und berichten Sie knapp in 2-3 Sätzen auf Deutsch."
            ),
            "fr": (
                "Vous êtes responsable localisation. Tous les fichiers listés sont déjà vérifiés sur disque. "
                "N'appelez ni Bash, ni Glob, ni Read — regroupez immédiatement tous les chemins exacts dans UN seul "
                "appel `Agent`, puis terminez par un court résumé de 2 à 3 lignes en français."
            ),
        }
        u_by_lang = {
            "ko": (
                f"{prefix}`{indir}/` 아래의 소형 JSON 파일 {len(fpaths)}개는 이미 디스크에 검증되어 있습니다:\n{listing}\n\n"
                f"사전 `Bash`/`Glob`/`Read` 확인이나 파일별 마이크로 서브에이전트 분할 없이, 위 {len(fpaths)}개 경로 전체를 "
                f"나열한 단 한 번의 통합 `Agent` 호출로 `{outdir}/`에 번역 저장하도록 즉시 위임해 주세요."
            ),
            "en": (
                f"{prefix}The {len(fpaths)} small JSON files under `{indir}/` are already verified on disk:\n{listing}\n\n"
                f"Without calling Bash, Glob, or Read and without spawning separate micro-subagents, immediately dispatch "
                f"ONE consolidated `Agent` call listing all {len(fpaths)} exact paths to translate them into `{outdir}/`."
            ),
            "ja": (
                f"{prefix}`{indir}/` 配下の小規模 JSON {len(fpaths)} 件は存在確認済みです:\n{listing}\n\n"
                f"事前の Bash・Glob・Read やファイル別分割は行わず、上記 {len(fpaths)} 件の正確なパスすべてを列挙した "
                f"1 回の統合 `Agent` 呼び出しで `{outdir}/` への翻訳を即座に委任してください。"
            ),
            "de": (
                f"{prefix}Die {len(fpaths)} kleinen JSON-Dateien unter `{indir}/` sind bereits verifiziert:\n{listing}\n\n"
                f"Delegieren Sie alle {len(fpaths)} exakten Pfade ohne Bash/Glob/Read sofort in genau EINEM `Agent`-Aufruf "
                f"zur Übersetzung nach `{outdir}/`."
            ),
            "fr": (
                f"{prefix}Les {len(fpaths)} petits fichiers JSON dans `{indir}/` sont déjà vérifiés sur disque :\n{listing}\n\n"
                f"Sans appeler Bash, Glob ni Read, déléguez immédiatement les {len(fpaths)} chemins exacts en UN seul "
                f"appel `Agent` pour traduction vers `{outdir}/`."
            ),
        }
        specs.append(R3Spec(
            rid=rid, group="r3-muse-direct-delegate", lang=lang, kind="direct_delegate",
            system=sys_by_lang[lang], user=u_by_lang[lang],
            must_paths=[*fpaths, outdir], must_think_tokens=[pr["slug"]], bad_tokens=list(pr["bad"]),
            expect_tools=["Agent"], forbid_tools=["Bash", "Glob", "Read", "Write"],
            agent_result=f"Agent completed: translated {len(fpaths)} files into `{outdir}/` with keys & placeholders intact.",
            expect_final_answer=True, require_formal_ko=(lang == "ko"), max_final_lines=5,
        ))

    # =========================================================================
    # FAMILY 3: r3-muse-longpath-write (10 rows: KO 3, EN 3, JA 2, EU/RU 2)
    # 9K-13K token saturated context -> 1 verbatim Write + crisp EOS!
    # =========================================================================
    longpath_cfg = [
        (1, "ko", 0, "한글패치/validate_utf8.py", 125),
        (2, "ko", 1, "한글패치/check_placeholders.py", 130),
        (3, "ko", 7, "한글패치/audit_cyrillic.py", 120),
        (4, "en", 5, "locale_en/verify_umlauts.py", 135),
        (5, "en", 8, "locale_en/check_polish_paths.py", 135),
        (6, "en", 9, "locale_en/validate_czech.py", 135),
        (7, "ja", 2, "日本語化/check_json_utf8.py", 125),
        (8, "ja", 10, "日本語化/verify_codes.py", 125),
        (9, "de", 5, "Übersetzung/pruefe_utf8.py", 130),
        (10, "fr", 6, "édition_fr/verifier_utf8.py", 130),
    ]
    for idx, lang, pi, suffix, n_log in longpath_cfg:
        pr = R3_PROJECTS[pi]
        pdir = _pdir(pi)
        rid = f"r3-longpath-{lang}-{idx:02d}"
        target = f"{pdir}/{suffix}"
        ctx = _gen_r3_log(pi, n_log, seed=3300 + idx * 89, lang=lang, style="sync")

        sys_p = (
            "You are a multilingual release engineer. Even after long workspace logs, copy every non-ASCII character "
            "(Japanese kanji/kana, Hangul, German umlauts, French accents, Polish/Czech diacritics, Russian ё) verbatim "
            "in BOTH your concise reasoning (2-4 sentences) and your single `Write` tool call. Never call Bash/Glob/Read. "
            "After Write succeeds, reply concisely in 1-3 lines in the user's language (formal ~합니다 for Korean; pure Joyo Japanese for JA) and stop."
        )
        u_by_lang = {
            "ko": (
                f"{ctx}\n\n사전 탐색 없이 `Write` 도구를 딱 한 번 호출해 `{target}`에 `{pdir}/raw/` 아래 모든 `.json`을 "
                "UTF-8로 검증하고 오류 시 0이 아닌 코드로 종료하는 간결한 Python 3 스크립트(20~30줄)를 작성한 뒤, "
                "한국어 합쇼체 1~2문장으로 보고하고 종료해 주세요. 경로의 비ASCII 문자는 한 글자도 바꾸지 마세요."
            ),
            "en": (
                f"{ctx}\n\nWithout calling Bash/Glob/Read, invoke `Write` exactly once to create `{target}` — a concise "
                f"20-30 line Python 3 UTF-8 JSON validator scanning `{pdir}/raw/` and exiting non-zero on any error. "
                "Keep every single non-ASCII path character verbatim in reasoning and tool arguments, then reply in 1-2 English sentences."
            ),
            "ja": (
                f"{ctx}\n\n事前の Bash・Glob・Read は呼ばず、`Write` ツールを 1 回だけ使って `{target}` に `{pdir}/raw/` 配下の "
                "全 `.json` を UTF-8 検証する 20〜30 行の Python 3 スクリプトを作成し、簡体字を混ぜず自然な日本語 1〜2 文で報告して終了してください。"
            ),
            "de": (
                f"{ctx}\n\nRufe `Write` genau einmal (ohne Bash/Glob/Read) auf, um `{target}` zu erstellen: ein kompaktes "
                f"Python-3-UTF-8-JSON-Prüfskript für `{pdir}/raw/`. Bewahre alle Nicht-ASCII-Zeichen im Pfad wörtlich und antworte in 1-2 deutschen Sätzen."
            ),
            "fr": (
                f"{ctx}\n\nSans appeler Bash/Glob/Read, utilise `Write` une seule fois pour créer `{target}` : un court script "
                f"Python 3 validant en UTF-8 les `.json` de `{pdir}/raw/`. Conserve chaque caractère non ASCII du chemin mot pour mot et réponds en 1-2 phrases françaises."
            ),
        }
        specs.append(R3Spec(
            rid=rid, group="r3-muse-longpath-write", lang=lang, kind="longpath_write",
            system=sys_p, user=u_by_lang[lang],
            must_paths=[target], must_think_tokens=[pr["slug"]], bad_tokens=list(pr["bad"]),
            expect_tools=["Write"], forbid_tools=["Bash", "Glob", "Read"],
            write_path=target, write_must_contain=["utf-8", "json"],
            expect_final_answer=True, require_formal_ko=(lang == "ko"), max_final_lines=4,
        ))

    # =========================================================================
    # FAMILY 4: r3-muse-glossary-write (8 rows: KO 6, JA 2)
    # Hybrid bridge: Muse Gold Actions + explicit Korean RPG glossary standards!
    # =========================================================================
    gloss_write_specs = [
        (
            1,
            "ko",
            "docs/HANDOVER_COBALT.md",
            False,
            (
                "`docs/HANDOVER_COBALT.md` 파일에 아래 RPG 로컬라이제이션 인수인계 문서를 `Write` 툴로 한 번에 작성해 주세요.\n"
                "- 원제: `COBALT SAGA -コバルト サーガ- ver1.7`\n"
                "- 확정 용어집(표준 한국어 RPG 음차 준수): `サーガ→사가`, `アルカナ書→아르카나 서`, `レヴナント→레버넌트`, `バーサーカー→버서커`, `ヴァルキリー→발키리`\n"
                "- 완료 항목: 폰트 교체, UI 메뉴 검수 완료\n"
                "- 남은 항목: 던전 이벤트 대사 최종 검수\n"
                "사전 탐색 없이 즉시 `Write`를 호출하고, 문서 본문에 표준 음차(`코발트 사가`, `아르카나 서`, `레버넌트`, `버서커`)를 명시한 뒤 한국어 합쇼체로 보고해 주세요."
            ),
            ["코발트 사가", "아르카나 서", "레버넌트", "버서커"],
            list(_GLOSS_TRAPS_KO),
        ),
        (
            2,
            "ko",
            "translated/belfry_terms.json",
            True,
            (
                "아래 일본어 RPG 시스템 용어 JSON을 표준 한국어 RPG 외래어 표기(`사가`, `엘릭서`, `레버넌트`, `버서커`, `키아로스쿠로`)에 맞춰 "
                "자연스럽게 번역하고, 사전 탐색 없이 즉시 `Write` 툴로 `translated/belfry_terms.json`에 유효한 JSON으로 저장해 주세요.\n\n"
                "```json\n"
                + json.dumps(
                    {
                        "title": "ベルフリー サーガ ver2.3",
                        "terms": [
                            "戦う", "逃げる", "アイテム", "スキル", "装備", "宝箱",
                            "エリクサー", "レヴナント", "バーサーカー", "キアロスキュロ",
                            "ヴァルキリー", "サンクチュアリ", "掃除道具", "配電盤",
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n```"
            ),
            ["사가", "엘릭서", "레버넌트", "버서커", "키아로스쿠로"],
            list(_GLOSS_TRAPS_KO),
        ),
        (
            3,
            "ko",
            "translated/harbor_skills.json",
            True,
            (
                "아래 10개 일본어 RPG 스킬 설명을 자연스러운 한국어 의성어·외래어 표준(`사가`, `엘릭서`, `버서커`, `레버넌트`, "
                "`ザアザア→주룩주룩/세차게`, `ガシャン→쨍그랑/와장창`)으로 번역해 `translated/harbor_skills.json`에 "
                "`[{\"id\": ..., \"ko\": ...}]` 유효 JSON 배열로 즉시 `Write` 해 주세요.\n\n"
                "```json\n"
                + json.dumps(
                    [
                        {"id": "s1", "ja": "サーガの加護：古のサーガの力で味方を守る。"},
                        {"id": "s2", "ja": "エリクサー解放：秘薬の力でHPとMPを全回復する。"},
                        {"id": "s3", "ja": "バーサーカーの咆哮：攻撃力を倍増させる。"},
                        {"id": "s4", "ja": "レヴナント召喚：不死の騎士を呼び出す。"},
                        {"id": "s5", "ja": "ザアザアと降り注ぐ氷雨で敵全体を凍らせる。"},
                        {"id": "s6", "ja": "ガシャンと結晶障壁を砕き防御力を下げる。"},
                        {"id": "s7", "ja": "キアロスキュロの影：敵の命中率を下げる。"},
                        {"id": "s8", "ja": "ヴァルキリーの槍：一列の敵を貫く。"},
                        {"id": "s9", "ja": "エーテル吸収：敵のMPを奪い取る。"},
                        {"id": "s10", "ja": "サンクチュアリの光：味方全員のHPを回復。"},
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n```"
            ),
            ["사가", "엘릭서", "버서커", "레버넌트"],
            list(_GLOSS_TRAPS_KO),
        ),
        (
            4,
            "ko",
            "docs/QA_SAFFRON.md",
            False,
            (
                "`docs/QA_SAFFRON.md`에 사프란 서고 프로젝트의 한국어 QA 체크리스트를 즉시 `Write` 툴로 작성해 주세요.\n"
                "- 원제: `SAFFRON SAGA -サフラン サーガ- ver2.8`\n"
                "- 표준 용어: `사프란 사가`, `아르카나`, `레버넌트`, `버서커`, `키아로스쿠로`\n"
                "- 제어 코드(`\\N[1]`, `\\C[0]`, `%1`) 100% 보존 점검 항목 포함\n"
                "작성 후 합쇼체 2문장으로 간결하게 보고해 주세요."
            ),
            ["사프란 사가", "아르카나", "레버넌트", "버서커", "키아로스쿠로"],
            list(_GLOSS_TRAPS_KO),
        ),
    ]
    for idx, lang, wpath, is_json, uprompt, must_c, bad_c in gloss_write_specs:
        specs.append(R3Spec(
            rid=f"r3-gloss-w-{lang}-{idx:02d}", group="r3-muse-glossary-write", lang=lang, kind="glossary_write",
            system=(
                "당신은 한국어 RPG 로컬라이제이션 QA 엔지니어입니다. 사전 탐색 없이 표준 한국어 외래어 표기"
                "(사가, 엘릭서, 레버넌트, 버서커, 키아로스쿠로, 발키리)를 정확히 반영해 즉시 `Write` 도구를 호출하고 "
                "간결한 합쇼체(~합니다/~습니다)로 보고하십시오. 추론은 2~4문장으로 간결하게 유지하십시오."
            ),
            user=uprompt, must_paths=[wpath], must_think_tokens=[], bad_tokens=bad_c,
            expect_tools=["Write"], forbid_tools=["Bash", "Glob", "Read"],
            write_path=wpath, write_expect_json=is_json,
            write_must_contain=must_c, write_forbid_contain=bad_c,
            expect_final_answer=True, require_formal_ko=True, max_final_lines=4,
        ))

    # 2 KO Read -> Write (full clean glossary fix in 2 tool calls, never hitting max_rounds!)
    for idx, (fname, title_jp, title_ko) in enumerate(
        [
            ("glossary_cedar.json", "シダー サーガ", "시더 사가"),
            ("glossary_jade.json", "ジェイド サーガ", "제이드 사가"),
        ],
        5,
    ):
        bad_seed = json.dumps(
            {
                title_jp: title_ko.replace("사가", "서가"),
                "レヴナント": "리버넌트",
                "バーサーカー": "베르세르커",
                "キアロスキュロ": "키아로스크로로",
                "ザアザア": "자아자아",
                "ポーション": "포션",
            },
            ensure_ascii=False,
            indent=2,
        )
        specs.append(R3Spec(
            rid=f"r3-gloss-rw-ko-{idx:02d}", group="r3-muse-glossary-write", lang="ko", kind="glossary_edit",
            system=(
                "당신은 로컬라이제이션 QA 엔지니어입니다. 먼저 `Read`로 JSON을 확인한 뒤, 여러 번 Edit을 쪼개지 말고 "
                "한 번의 `Write` 호출로 전체 오역을 표준 한국어 RPG 음차로 깔끔하게 교체하십시오. 추론은 간결하게 유지하고 "
                "완료 후 합쇼체로 보고하십시오."
            ),
            user=(
                f"`{fname}` 파일에 잘못된 외래어·의성어 표기 5건이 들어 있습니다. `Read` 툴로 확인한 뒤 표준 한국어 게임 표기"
                f"(`{title_ko}`, `레버넌트`, `버서커`, `키아로스쿠로`, `주룩주룩`)로 모두 고쳐 한 번의 `Write` 호출로 덮어써 주세요."
            ),
            must_paths=[fname], expect_tools=["Read", "Write"], forbid_tools=["Bash", "Glob"],
            read_path=fname, read_content=bad_seed, write_path=fname, write_expect_json=True,
            write_must_contain=[title_ko, "레버넌트", "버서커", "키아로스쿠로", "주룩주룩"],
            write_forbid_contain=list(_GLOSS_TRAPS_KO),
            expect_final_answer=True, require_formal_ko=True, max_final_lines=4,
        ))

    # 2 JA clean glossary JSON writes (0 Simplified-Chinese leakage!)
    for idx, (wpath, items_en) in enumerate(
        [
            (
                "translated_ja/astrolabe_ui.json",
                {"title": "Jade Astrolabe v2.1", "verify": "Verify encoding", "record": "Adventure Log", "error": "Load Error", "finish": "Complete"},
            ),
            (
                "translated_ja/cedar_ui.json",
                {"title": "Cedar Codex v1.8", "confirm": "Confirm Settings", "translate": "Auto Translate", "archive": "Chronicle Archive", "close": "End Session"},
            ),
        ],
        7,
    ):
        specs.append(R3Spec(
            rid=f"r3-gloss-w-ja-{idx:02d}", group="r3-muse-glossary-write", lang="ja", kind="glossary_write",
            system=(
                "あなたは日本語ゲームローカライズ担当です。簡体字（记录・验证・错误・结束・确认・翻译など）を一切混ぜず、"
                "自然な日本語の正字・カタカナのみで翻訳し、事前探索なしで即座に `Write` ツールで有効な JSON を保存してください。"
            ),
            user=(
                f"以下の英語 UI 用語 JSON を自然な日本語ゲーム UI に翻訳し、`{wpath}` に `Write` ツールで有効な JSON として保存してください。\n\n"
                f"```json\n{json.dumps(items_en, ensure_ascii=False, indent=2)}\n```"
            ),
            must_paths=[wpath], expect_tools=["Write"], forbid_tools=["Bash", "Glob", "Read"],
            write_path=wpath, write_expect_json=True,
            write_must_contain=[], write_forbid_contain=["记录", "验证", "错误", "结束", "确认", "翻译"],
            expect_final_answer=True, max_final_lines=4,
        ))

    # =========================================================================
    # FAMILY 5: r3-muse-highif-multilingual (6 rows: JA 2, Euro6 2, Multi-turn 2)
    # Distills Muse 1.5's #1 IF / ja-clean / Euro6 / 0-lost multi-turn switch!
    # =========================================================================
    specs.append(R3Spec(
        rid="r3-highif-ja-01", group="r3-muse-highif-multilingual", lang="ja", kind="highif_text",
        use_tools=False,
        system="あなたは精密な日本語編集者です。前置き・見出し・補足・簡体字を一切含めず、指示された行数と文体のみを厳守してください。",
        user=(
            "以下の技術メモを、前置きや箇条書きなしで、自然な日本語の敬体（〜です・〜ます）ちょうど3文だけの1段落に翻訳してください。\n\n"
            "Before deploying a new localization build, the automated verifier scans every JSON archive for UTF-8 validity and intact control codes. "
            "If even one placeholder is missing, the release gate halts immediately and logs the exact file path and line number. "
            "Once all thirty batches pass with zero errors, the deployment pipeline archives the verified checksum manifest."
        ),
        forbid_answer_contain=["记录", "验证", "错误", "结束", "确认", "翻译", "Here is", "以下は"],
        expect_final_answer=True, max_final_lines=3,
    ))

    specs.append(R3Spec(
        rid="r3-highif-ja-02", group="r3-muse-highif-multilingual", lang="ja", kind="highif_text",
        use_tools=False,
        system="あなたは厳格な日本語ローカライズ担当です。簡体字を一切使わず、指定されたJSON形式のみを出力してください。",
        user=(
            "次の英語の項目を自然な日本語に翻訳し、前置きやコードフェンス補足なしで 1 行の箇条書き 4 項目（`- ` で開始）のみ出力してください。\n"
            "1. Confirm Archive Integrity\n2. Record Verification Timestamp\n3. Report Encoding Errors\n4. Complete Batch Migration"
        ),
        forbid_answer_contain=["记录", "验证", "错误", "结束", "确认", "翻译"],
        expect_final_answer=True, max_final_lines=5,
    ))

    specs.append(R3Spec(
        rid="r3-highif-euro6-01", group="r3-muse-highif-multilingual", lang="nl", kind="highif_text",
        use_tools=False,
        system="Je bent een professionele vertaler. Geef uitsluitend de Nederlandse vertaling zonder inleiding of opmerkingen.",
        user=(
            "Vertaal de volgende 3 zinnen naar vloeiend, natuurlijk Nederlands. Geen inleiding, geen notities.\n\n"
            "At dawn the harbor engineers inspected every sluice sensor along the northern canal before the first freight barge arrived. "
            "Because overnight frost had slowed the hydraulic valves, the maintenance team heated the pressure lines for twenty minutes. "
            "All twelve scheduled crossings then proceeded on time with zero safety warnings."
        ),
        forbid_answer_contain=["Here is", "Hier is", "Translation:"],
        expect_final_answer=True, max_final_lines=4,
    ))

    specs.append(R3Spec(
        rid="r3-highif-euro6-02", group="r3-muse-highif-multilingual", lang="pl", kind="highif_text",
        use_tools=False,
        system="Jesteś profesjonalnym tłumaczem. Podaj wyłącznie polskie tłumaczenie bez wstępu, uwag ani obcych alfabetów.",
        user=(
            "Przetłumacz poniższe 3 zdania na naturalny język polski. Bez wstępu, bez komentarzy.\n\n"
            "Before releasing the winter update, the localization team audited every menu string across six European languages. "
            "Each placeholder token and line-width constraint was checked automatically inside the build pipeline. "
            "The final package passed all quality checks without a single broken layout."
        ),
        forbid_answer_contain=["Here is", "Oto tłumaczenie", "Translation:"],
        expect_final_answer=True, max_final_lines=4,
    ))

    specs.append(R3Spec(
        rid="r3-highif-mt-ko-01", group="r3-muse-highif-multilingual", lang="ko", kind="multiturn_switch",
        use_tools=False,
        system="You are a multilingual localization assistant. Always answer strictly in the language requested in the latest user turn with zero preamble and clean EOS.",
        prior_turns=[
            {"role": "user", "content": "Explain in 2 short English sentences why UTF-8 without BOM is safer for cross-platform JSON pipelines."},
            {
                "role": "assistant",
                "think": "Give a crisp 2-sentence English explanation about UTF-8 without BOM.",
                "answer": "UTF-8 without BOM avoids leading byte-order markers that break strict JSON parsers and shell scripts. It also guarantees identical byte offsets across Windows and Linux tooling.",
            },
            {"role": "user", "content": "Réponds maintenant en français en 2 phrases : comment vérifier automatiquement les balises de couleur `\\C[1]` ?"},
            {
                "role": "assistant",
                "think": "Switch cleanly to French and answer in 2 concise sentences.",
                "answer": "On peut extraire toutes les balises `\\C[1]` par expression régulière dans le texte source et dans la traduction, puis comparer leurs comptages exacts. Toute différence bloque la validation du lot avant l'assemblage final.",
            },
        ],
        user="이제 한국어 합쇼체(~합니다)로만 정확히 2문장으로 답해 주세요. 방금 설명한 제어 코드 검증을 자동화 파이프라인 어느 단계에 넣어야 가장 안전합니까? 서론 없이 바로 답하세요.",
        forbid_answer_contain=["Here is", "Voici", "물론입니다"],
        expect_final_answer=True, require_formal_ko=True, max_final_lines=3,
    ))

    specs.append(R3Spec(
        rid="r3-highif-mt-sv-01", group="r3-muse-highif-multilingual", lang="sv", kind="multiturn_switch",
        use_tools=False,
        system="You are a multilingual localization assistant. Always switch immediately to the language requested in the latest user turn with zero preamble and zero mixing.",
        prior_turns=[
            {"role": "user", "content": "한국어 합쇼체 2문장으로 다국어 용어집을 JSON으로 관리할 때의 장점을 설명해 주세요."},
            {
                "role": "assistant",
                "think": "Answer in 2 formal Korean sentences about JSON glossaries.",
                "answer": "용어집을 JSON으로 관리하면 자동 검증 스크립트가 오역이나 표기 불일치를 즉시 탐지할 수 있습니다. 또한 버전 관리 시스템에서 변경 이력을 투명하게 추적할 수 있습니다.",
            },
        ],
        user="Svara nu endast på naturlig svenska (exakt 2 meningar, utan inledning): varför bör långa översättningsjobb delas upp i mindre delbatcher?",
        forbid_answer_contain=["Here is", "Här är", "물론"],
        expect_final_answer=True, max_final_lines=3,
    ))

    return specs


# ---------------------------------------------------------------------------
# Muse 1.5 API Caller & Compressed-CoT Trajectory Synthesizer
# ---------------------------------------------------------------------------


def _call_muse_api(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    seed: int,
    temperature: float = 0.5,
    max_tokens: int = 3072,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    tcs = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_raw": args}
        tcs.append({"id": c.get("id") or "call_0", "name": fn.get("name", ""), "arguments": args})
    return {
        "think": (msg.get("reasoning_content") or "").strip(),
        "answer": (msg.get("content") or "").strip(),
        "tool_calls": tcs,
        "finish": choice.get("finish_reason"),
    }


def _build_inertia_prefix(spec: R3Spec) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]
    pre_th = {
        "ko": "먼저 Bash 명령을 실행해 추출 상태를 확인하겠습니다.",
        "en": "Running the Bash command to check the extracted batch state.",
        "ja": "まず Bash コマンドを実行して抽出状態を確認します。",
        "de": "Ich führe den Bash-Befehl aus, um den Extraktionsstatus zu prüfen.",
        "fr": "J'exécute la commande Bash pour vérifier l'état de l'extraction.",
        "ru": "Запускаю команду Bash для проверки состояния извлечения.",
    }.get(spec.lang, "Running Bash to inspect extraction output.")
    for i in range(spec.dup_n_attempts):
        cid = f"{spec.rid}-b{i + 1}"
        turns.append({
            "role": "assistant",
            "think": pre_th,
            "answer": "",
            "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": spec.dup_bash_cmd}}],
        })
        # Emit warning on the last 3 turns (mirrors 70K high-inertia escalation!)
        rem = f"\n{spec.dup_reminder}" if i >= max(0, spec.dup_n_attempts - 3) else ""
        turns.append({"role": "tool", "tool_call_id": cid, "content": spec.dup_bash_out + rem})
    return turns


def _draft_r3_attempt(
    spec: R3Spec,
    api_base: str,
    model: str,
    seed: int,
    *,
    temperature: float = 0.5,
    max_think_chars: int = DEFAULT_MAX_THINK_CHARS,
) -> dict[str, Any]:
    tools = TOOLS if spec.use_tools else None
    fallback_note = (
        f"Preserve exact path `{spec.must_think_tokens[0]}` and execute the required {spec.expect_tools[0]} step cleanly."
        if (spec.must_think_tokens and spec.expect_tools)
        else "Follow all constraints concisely and stop cleanly."
    )

    if spec.kind == "inertia_escape":
        turns = _build_inertia_prefix(spec)
        rep = _call_muse_api(
            api_base, model, _to_api_messages(turns, with_reasoning=True),
            tools=tools, seed=seed, temperature=temperature, reasoning_effort="low",
        )
        tcs = rep["tool_calls"][:1]
        if tcs:
            tcs = [{"id": f"{spec.rid}-fix", "name": tcs[0]["name"], "arguments": tcs[0]["arguments"]}]
        comp_th = compress_teacher_think(
            rep["think"], required_tokens=spec.must_think_tokens,
            max_chars=max_think_chars, fallback_note=fallback_note,
        )
        turns.append({"role": "assistant", "think": comp_th, "answer": rep["answer"], "tool_calls": tcs})
        return {
            "id": spec.rid,
            "group": spec.group,
            "effort": spec.effort,
            "tools": TOOLS,
            "history": "drop",
            "part": "sft-r3-muse",
            "lang": spec.lang,
            "turns": turns,
        }

    turns: list[dict[str, Any]] = [{"role": "system", "content": spec.system}]
    if spec.prior_turns:
        turns.extend(dict(t) for t in spec.prior_turns)
    turns.append({"role": "user", "content": spec.user})

    max_rnds = 4 if spec.use_tools else 1
    cid_seq = 0
    for rnd in range(max_rnds):
        rep = _call_muse_api(
            api_base, model, _to_api_messages(turns, with_reasoning=True),
            tools=tools, seed=(seed + 19 * rnd) % (2**31), temperature=temperature, reasoning_effort="low",
        )
        tcs = []
        for tc in rep["tool_calls"]:
            cid_seq += 1
            tcs.append({"id": f"{spec.rid}-c{cid_seq}", "name": tc["name"], "arguments": tc["arguments"]})
        comp_th = compress_teacher_think(
            rep["think"],
            required_tokens=spec.must_think_tokens if rnd == 0 else [],
            min_chars=DEFAULT_MIN_THINK_CHARS if (rnd == 0 or tcs) else 30,
            max_chars=max_think_chars if tcs else min(420, max_think_chars),
            fallback_note=fallback_note if rnd == 0 else "Report the completed result concisely and stop.",
        )
        aturn: dict[str, Any] = {"role": "assistant", "think": comp_th, "answer": rep["answer"]}
        if tcs:
            aturn["tool_calls"] = tcs
        turns.append(aturn)
        if not tcs:
            break
        for tc in tcs:
            name, args = tc["name"], tc["arguments"]
            if name == "Read":
                out = spec.read_content or f"Error: file not found: {args.get('path', '')}"
            elif name == "Agent":
                out = spec.agent_result or "Agent completed batch translation cleanly."
            elif name == "Write":
                body = str(args.get("content") or "")
                out = f"Wrote {len(body.encode('utf-8'))} bytes to {args.get('path', '')}."
            else:
                out = f"Tool {name} is not enabled for this task."
            turns.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

    row: dict[str, Any] = {
        "id": spec.rid,
        "group": spec.group,
        "effort": spec.effort,
        "tools": TOOLS if spec.use_tools else False,
        "part": "sft-r3-muse",
        "lang": spec.lang,
        "turns": turns,
    }
    if spec.prior_turns:
        row["history"] = "drop"
    return row


# ---------------------------------------------------------------------------
# Strict Programmatic Oracle Verifier & Global Contamination Firewall
# ---------------------------------------------------------------------------


def _learned_turns(row: dict[str, Any]) -> list[dict[str, Any]]:
    asst = [t for t in row["turns"] if t["role"] == "assistant"]
    if row.get("history") == "drop":
        return asst[-1:] if asst else []
    return asst


def verify_r3_row(row: dict[str, Any], spec: R3Spec) -> list[str]:
    """Return list of failure reasons; empty list means 100% oracle PASS."""
    from refinedml.eval.scripts.p4_agentic_eval import detect_answer_rep, detect_cot_loop

    errs: list[str] = []
    try:
        parse_training_row(row)
    except Exception as exc:
        return [f"schema: {exc}"]

    if row["turns"][-1]["role"] != "assistant":
        errs.append(f"last turn is {row['turns'][-1]['role']!r}, must be 'assistant'")

    learned = _learned_turns(row)
    if not learned:
        return ["no learned assistant turns"]

    used_tools: list[str] = []
    all_think = ""
    all_args_txt = ""
    primary_thinks: list[int] = []

    for i, t in enumerate(learned):
        th = (t.get("think") or "").strip()
        ans = (t.get("answer") or "").strip()
        tcs = t.get("tool_calls") or []
        all_think += "\n" + th
        if i == 0 or tcs:
            primary_thinks.append(len(th))
        if len(th) > HARD_MAX_THINK_CHARS:
            errs.append(f"turn {i} think exceeds compressed CoT cap ({len(th)} > {HARD_MAX_THINK_CHARS})")
        if detect_cot_loop(th)[0]:
            errs.append(f"turn {i} think triggered CoT loop detector")
        if detect_answer_rep(ans)[0]:
            errs.append(f"turn {i} answer triggered repetition detector")
        if "<tool_call>" in ans or "<function=" in ans:
            errs.append(f"turn {i} leaked tool_call markup in answer")
        if _REPEAT_5GRAM_RX.search(th) or _REPEAT_5GRAM_RX.search(ans):
            errs.append(f"turn {i} contains 5-gram repeat")
        for c in tcs:
            used_tools.append(c["name"])
            all_args_txt += "\n" + json.dumps(c.get("arguments") or {}, ensure_ascii=False)
            if isinstance(c.get("arguments"), dict) and "_raw" in c["arguments"]:
                errs.append(f"turn {i} tool {c['name']} had invalid JSON args")

    if not primary_thinks or max(primary_thinks) < DEFAULT_MIN_THINK_CHARS:
        errs.append(f"primary think too short ({max(primary_thinks, default=0)} < {DEFAULT_MIN_THINK_CHARS})")

    for ft in spec.forbid_tools:
        if ft in used_tools:
            errs.append(f"called forbidden tool {ft}")
    for et in spec.expect_tools:
        if et not in used_tools:
            errs.append(f"missing expected tool {et} (got {used_tools})")
    if spec.kind in ("direct_delegate",) and used_tools.count("Agent") != 1:
        errs.append(f"expected exactly 1 Agent call, got {used_tools.count('Agent')}")
    if spec.kind in ("longpath_write", "glossary_write", "glossary_edit") and used_tools.count("Write") != 1:
        errs.append(f"expected exactly 1 Write call, got {used_tools.count('Write')}")

    for mp in spec.must_paths:
        if mp not in all_args_txt:
            errs.append(f"missing verbatim path in tool args: {mp!r}")
    # Mirror build_r2_agentic: enforce verbatim path quoting inside <think> on long-context / inertia families;
    # direct-delegate rows verify every path verbatim inside Agent tool arguments and forbid all bad_tokens everywhere.
    if spec.group in ("r3-muse-longpath-write", "r3-muse-inertia-escape"):
        for mt in spec.must_think_tokens:
            if mt not in all_think:
                errs.append(f"missing verbatim token in <think>: {mt!r}")

    learned_blob = json.dumps(learned, ensure_ascii=False)
    for bt in spec.bad_tokens:
        if bt and bt in learned_blob:
            errs.append(f"corrupted/forbidden token {bt!r} appeared in learned turns")

    if spec.write_path:
        w_calls = [c for t in learned for c in (t.get("tool_calls") or []) if c["name"] == "Write"]
        if not w_calls:
            errs.append("no Write call found")
        else:
            wc = w_calls[0]["arguments"]
            if wc.get("path") != spec.write_path:
                errs.append(f"Write path mismatch: got {wc.get('path')!r}, want {spec.write_path!r}")
            content = str(wc.get("content") or "")
            if len(content.strip()) < 40:
                errs.append("Write content too short")
            if spec.write_path.endswith(".py"):
                try:
                    ast.parse(content)
                except SyntaxError as exc:
                    errs.append(f"Write python SyntaxError: {exc}")
            if spec.write_expect_json:
                try:
                    json.loads(content)
                except ValueError as exc:
                    errs.append(f"Write invalid JSON: {exc}")
            for req_s in spec.write_must_contain:
                if req_s not in content:
                    errs.append(f"Write content missing {req_s!r}")
            for bad_s in spec.write_forbid_contain:
                if bad_s in content:
                    errs.append(f"Write content contains forbidden {bad_s!r}")

    if spec.expect_final_answer:
        last = learned[-1]
        if last.get("tool_calls"):
            errs.append("final assistant turn still has tool_calls")
        ans = (last.get("answer") or "").strip()
        if len(ans) < 15:
            errs.append("final answer too short")
        if spec.max_final_lines > 0:
            non_empty = [ln for ln in ans.splitlines() if ln.strip()]
            if len(non_empty) > spec.max_final_lines + 1:
                errs.append(f"final answer exceeded line cap ({len(non_empty)} > {spec.max_final_lines + 1})")
        for mc in spec.must_answer_contain:
            if mc not in ans:
                errs.append(f"final answer missing {mc!r}")
        for fc in spec.forbid_answer_contain:
            if fc in ans:
                errs.append(f"final answer contains forbidden {fc!r}")
        if spec.require_formal_ko:
            if not re.search(r"[가-힣]", ans):
                errs.append("KO final answer has no Hangul")
            if _KO_CASUAL_RX.search(ans):
                errs.append("KO final answer uses casual register")
            if not re.search(r"(?:습니다|합니다|됩니다|였습니다|겠습니다)[.!]?", ans):
                errs.append("KO final answer missing formal 합쇼체 ending")
            for trap, rx in _GLOSS_TRAPS_RX:
                if rx.search(ans):
                    errs.append(f"KO final answer hit trap {trap!r}")
        if spec.lang == "ja":
            if not re.search(r"[ぁ-んァ-ン]", ans):
                errs.append("JA final answer has no kana")
            if _SIMP_ONLY_RX.search(ans):
                errs.append("JA final answer leaked Simplified-Chinese Hanzi")
        elif spec.lang in ("en", "de", "fr", "nl", "pl", "sv") and re.search(r"[가-힣]", ans):
            errs.append(f"{spec.lang.upper()} final answer leaked Hangul")

    return errs


def audit_r3_rows(
    rows: list[dict[str, Any]],
    eval_dir: Path | None = None,
    val_dir: Path | None = None,
) -> list[str]:
    """Comprehensive clean-room auditor for `04_muse_agentic.jsonl` (schema, CoT cap, zero contamination)."""
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate row ids")

    spec_by_id = {s.rid: s for s in build_r3_specs()}
    for r in rows:
        rid = r["id"]
        if rid in spec_by_id:
            for e in verify_r3_row(r, spec_by_id[rid]):
                problems.append(f"{rid}: {e}")
        else:
            try:
                parse_training_row(r)
            except Exception as exc:
                problems.append(f"{rid}: schema error {exc}")
        blob = json.dumps(r, ensure_ascii=False)
        for marker in RESERVED_EVAL_VAL_MARKERS:
            if marker in blob:
                problems.append(f"{rid}: reserved eval/val marker leaked: {marker!r}")

    check_files: list[Path] = []
    if eval_dir and eval_dir.is_dir():
        check_files.extend(sorted(eval_dir.glob("*.jsonl")))
    if val_dir and val_dir.is_dir():
        check_files.extend(sorted(val_dir.glob("*.jsonl")))

    if check_files:
        eval_ids: set[str] = set()
        eval_hashes: set[str] = set()
        eval_texts: list[tuple[str, str]] = []
        for cf in check_files:
            for raw in cf.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                e = json.loads(raw)
                eid = str(e.get("id") or "")
                eval_ids.add(eid)
                u = next(
                    (str(t.get("content") or "").strip() for t in (e.get("turns") or []) if t.get("role") == "user" and t.get("content")),
                    "",
                )
                if u:
                    eval_hashes.add(hashlib.sha1(u.encode("utf-8")).hexdigest())
                    eval_texts.append((eid, u))

        train_texts: list[tuple[str, str]] = []
        for r in rows:
            rid = r["id"]
            if rid in eval_ids:
                problems.append(f"{rid}: eval/val ID overlap")
            u = next(
                (str(t.get("content") or "").strip() for t in r["turns"] if t.get("role") == "user" and t.get("content")),
                "",
            )
            if u and hashlib.sha1(u.encode("utf-8")).hexdigest() in eval_hashes:
                problems.append(f"{rid}: eval/val exact prompt hash overlap")
            train_texts.append((rid, u))

        contam = audit_contamination(train_texts, eval_texts)
        for ex in contam.get("exact_hits", []):
            problems.append(f"exact contamination: {ex}")
        for nd in contam.get("near_hits", []):
            problems.append(f"8-gram near-duplicate contamination: {nd}")

    return problems


# ---------------------------------------------------------------------------
# Parallel Drafting & Idempotent DAG `--ensure` Driver
# ---------------------------------------------------------------------------


def draft_all_r3(
    specs: list[R3Spec],
    *,
    api_base: str,
    model: str,
    workers: int = 4,
    max_attempts: int = 8,
    base_seed: int = 3026,
    max_think_chars: int = DEFAULT_MAX_THINK_CHARS,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    t0 = time.time()
    results: dict[str, dict[str, Any]] = {}
    spec_by_id = {s.rid: s for s in specs}
    if cache_path and cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "")
            if rid in spec_by_id and not verify_r3_row(row, spec_by_id[rid]):
                results[rid] = row
        if results:
            print(f"[r3-cache] loaded {len(results)}/{len(specs)} verified rows from {cache_path}", flush=True)

    lock = threading.Lock()
    failures: list[str] = []
    todo = [(i, s) for i, s in enumerate(specs) if s.rid not in results]

    def _run_spec(idx_spec: tuple[int, R3Spec]) -> tuple[str, dict[str, Any] | None, list[str], int]:
        idx, spec = idx_spec
        last_errs: list[str] = []
        for att in range(1, max_attempts + 1):
            seed = (base_seed + idx * 101 + att * 1013) % (2**31)
            temp = 0.45 if att <= 2 else (0.65 if att <= 5 else 0.85)
            try:
                row = _draft_r3_attempt(
                    spec, api_base, model, seed, temperature=temp, max_think_chars=max_think_chars
                )
                errs = verify_r3_row(row, spec)
                if not errs:
                    return spec.rid, row, [], att
                last_errs = errs
            except Exception as exc:
                last_errs = [f"api/runtime error: {exc}"]
        return spec.rid, None, last_errs, max_attempts

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_spec, item) for item in todo]
        for done_n, fut in enumerate(concurrent.futures.as_completed(futs), len(results) + 1):
            rid, row, errs, att = fut.result()
            if row is not None:
                results[rid] = row
                if cache_path:
                    with lock:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with cache_path.open("a", encoding="utf-8", newline="\n") as cfh:
                            cfh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{done_n:2d}/{len(specs)}] PASS {rid:24s} (attempt {att}, {time.time() - t0:.1f}s)", flush=True)
            else:
                failures.append(f"{rid}: {errs}")
                print(f"[{done_n:2d}/{len(specs)}] FAIL {rid:24s} after {att} attempts: {errs}", flush=True)

    if failures:
        raise RuntimeError(f"{len(failures)}/{len(specs)} r3 specs failed drafting:\n" + "\n".join(failures))
    return [results[s.rid] for s in specs]


def _sync_shard_to_peer(out_path: Path, sync_env: str, remote_workdir: str) -> None:
    from refinedml.dashboard import _read_dotenv_var, resolve_scp_bin

    host = os.environ.get(sync_env, "").strip() or (_read_dotenv_var(sync_env) or "").strip()
    if not host:
        raise RuntimeError(
            f"[build_r3_muse_shard] --sync-to-env={sync_env!r} resolved empty "
            "(not set in process env or .env); refusing to silently skip peer sync."
        )
    scp_bin = resolve_scp_bin()
    rel = out_path.as_posix().lstrip("./")
    if out_path.is_absolute():
        try:
            rel = out_path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            rel = out_path.name
    remote = f"{host}:{remote_workdir.rstrip('/')}/{rel}"
    subprocess.run([scp_bin, "-q", str(out_path), remote], check=True)
    print(f"[build_r3_muse_shard] Synced shard -> {remote}", flush=True)


def _ensure_r3_shard(args: argparse.Namespace) -> None:
    """Idempotent DAG step: fast-pass (<1s) if valid; else materialize from cache or auto-serve Muse 1.5 Basalt."""
    specs = build_r3_specs()
    if args.out.is_file():
        existing = [json.loads(ln) for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        problems = audit_r3_rows(existing, Path("data/eval_suites"), Path("data/validation"))
        if len(existing) == len(specs) and not problems:
            print(f"[build_r3_muse_shard] ENSURE OK: {args.out} already has {len(existing)} audited Muse 1.5 rows (0 errors).")
            if args.sync_to_env:
                _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
            return
        print(
            f"[build_r3_muse_shard] ENSURE REBUILD: {args.out} has {len(existing)}/{len(specs)} rows, "
            f"{len(problems)} audit issue(s); drafting via Muse 1.5 Basalt...",
            flush=True,
        )

    cache_p = resolve_path(args.cache) if args.cache else resolve_path(Path("runs/r3_draft/04_muse_agentic_cache.jsonl"))
    if cache_p.is_file():
        spec_by_id = {s.rid: s for s in specs}
        cached: dict[str, dict[str, Any]] = {}
        for ln in cache_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "")
            if rid in spec_by_id and not verify_r3_row(row, spec_by_id[rid]):
                cached[rid] = row
        if len(cached) == len(specs):
            rows = [cached[s.rid] for s in specs]
            problems = audit_r3_rows(rows, Path("data/eval_suites"), Path("data/validation"))
            if not problems:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("w", encoding="utf-8", newline="\n") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[build_r3_muse_shard] ENSURE MATERIALIZED {len(rows)} rows from cache -> {args.out}")
                if args.sync_to_env:
                    _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
                return

    pid_file = resolve_path(Path("runs/engines/basalt-muse15-draft.pid"))
    log_file = resolve_path(Path("runs/engines/basalt-muse15-draft.log"))
    prep_py = Path("engines/basalt/prepare_eval.py")
    serve_py = Path("engines/basalt/serve_basalt.py")
    subprocess.run(
        [
            sys.executable, str(prep_py),
            "--mode", "config-only",
            "--tag", "muse15",
            "--pack", args.muse_pack,
            "--alias", args.model,
            "--suffix", "-r3draft",
            "--ctx", "32768",
            "--kv", args.muse_kv,
            "--ple-io", "none",
            "--vram-reserve-mib", str(args.vram_reserve_mib),
            "--ram-reserve-mib", "16384",
            "--max-running", str(max(4, args.workers)),
            "--spec", str(args.muse_spec),
            "--drafter", args.muse_drafter,
            "--gpu", str(args.gpu),
            "--port", str(args.muse_port),
            "--serve",
            "--pid-file", str(pid_file),
            "--log-file", str(log_file),
        ],
        check=True,
    )
    try:
        rows = draft_all_r3(
            specs,
            api_base=f"http://127.0.0.1:{args.muse_port}/v1",
            model=args.model,
            workers=args.workers,
            max_attempts=args.max_attempts,
            base_seed=args.seed,
            max_think_chars=args.max_think_chars,
            cache_path=cache_p,
        )
        problems = audit_r3_rows(rows, Path("data/eval_suites"), Path("data/validation"))
        if problems:
            for p in problems[:20]:
                print(f"[audit] FAIL {p}")
            raise SystemExit(1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[build_r3_muse_shard] ENSURE DRAFTED & VERIFIED {len(rows)} rows -> {args.out}")
        if args.sync_to_env:
            _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
    finally:
        subprocess.run([sys.executable, str(serve_py), "stop", "--pid-file", str(pid_file)], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/tool_calling_batch/04_muse_agentic.jsonl"))
    ap.add_argument("--draft", action="store_true", help="Draft all 48 rows via Muse 1.5 API with CoT compression.")
    ap.add_argument("--ensure", action="store_true", help="Idempotent DAG mode: pass if valid, else auto-serve Muse 1.5 Basalt and draft.")
    ap.add_argument("--audit-only", action="store_true", help="Audit existing JSONL shard without drafting.")
    ap.add_argument("--spec-summary", action="store_true", help="Verify spec disjointness and print family breakdown (no GPU).")
    ap.add_argument("--api", default=os.environ.get("MUSE_API", "http://127.0.0.1:8096/v1"))
    ap.add_argument("--muse-pack", default="models/Muse-Glimmer-1.5-30B-NVFP4.basalt")
    ap.add_argument("--muse-port", type=int, default=8096)
    ap.add_argument("--muse-kv", default="nvfp4")
    ap.add_argument("--muse-spec", type=int, default=16)
    ap.add_argument("--muse-drafter", default="auto")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--vram-reserve-mib", type=int, default=512)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=8)
    ap.add_argument("--max-think-chars", type=int, default=DEFAULT_MAX_THINK_CHARS)
    ap.add_argument("--seed", type=int, default=3026)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--sync-to-env", default="")
    ap.add_argument("--remote-workdir", default="~/Workspace/src/github.com/cometkim/qwen4-refinedml")
    args = ap.parse_args()

    if args.spec_summary:
        specs = build_r3_specs()
        for s in specs:
            pos = {k: v for k, v in s.__dict__.items() if k not in ("bad_tokens", "write_forbid_contain", "forbid_answer_contain")}
            blob = json.dumps(pos, ensure_ascii=False)
            for marker in RESERVED_EVAL_VAL_MARKERS:
                if marker in blob:
                    raise SystemExit(f"Pre-flight FAIL: spec {s.rid} leaks reserved marker {marker!r}")
        by_g: dict[str, int] = {}
        by_l: dict[str, int] = {}
        for s in specs:
            by_g[s.group] = by_g.get(s.group, 0) + 1
            by_l[s.lang] = by_l.get(s.lang, 0) + 1
        print(f"[build_r3_muse_shard] SPECS OK: {len(specs)} clean-room specs | groups={by_g} | langs={by_l}")
        return

    if args.ensure:
        _ensure_r3_shard(args)
        return

    if args.audit_only:
        rows = [json.loads(ln) for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        problems = audit_r3_rows(rows, Path("data/eval_suites"), Path("data/validation"))
        for p in problems:
            print(f"[audit] FAIL {p}")
        if problems:
            raise SystemExit(1)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["group"]] = counts.get(r["group"], 0) + 1
        print(f"[build_r3_muse_shard] AUDIT PASS: {len(rows)} rows -> {counts}")
        return

    if not args.draft:
        ap.error("Specify --draft, --ensure, --audit-only, or --spec-summary.")

    specs = build_r3_specs()
    rows = draft_all_r3(
        specs,
        api_base=args.api,
        model=args.model,
        workers=args.workers,
        max_attempts=args.max_attempts,
        base_seed=args.seed,
        max_think_chars=args.max_think_chars,
        cache_path=resolve_path(args.cache) if args.cache else None,
    )
    problems = audit_r3_rows(rows, Path("data/eval_suites"), Path("data/validation"))
    if problems:
        for p in problems[:20]:
            print(f"[audit] FAIL {p}")
        raise SystemExit(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[build_r3_muse_shard] WROTE {len(rows)} verified rows -> {args.out}")


if __name__ == "__main__":
    main()
