# ruff: noqa: RUF001
"""Build & audit the clean-slate ``r4`` agentic, thinking multi-turn, and validation shards.

Generates three strictly disjoint, 1:1 effort-matched shards under ``data_r4/``:
  1. ``data_r4/tool_calling_batch/05_r4_agentic.jsonl`` (120 rows across 7 clean-room families):
     - ``r4-dup-escape-yield`` (24): 10-22 repeated Bash turns -> Agent/Write escape -> async/sync yield (`learn_last_n=2`)
     - ``r4-direct-delegate-yield`` (16): positive delegation (0 blanket Bash bans!) -> async/sync yield
     - ``r4-positive-bash-python`` (20): REAL sandbox-executed 1-shot Bash+Python inspection & Write->Bash verification
     - ``r4-longpath-write-edit`` (20): 4.5K-9.5K token logs -> verbatim non-ASCII Write (subprocess-tested!) / Read->Edit
     - ``r4-compaction-continue`` (12): ReleaseSynth 3-part compacted session continuation without redundant re-work
     - ``r4-error-recovery`` (12): SWE-Lego per-turn `mask: true` on simulated failed tool turn -> clean recovery
     - ``r4-cross-scaffold`` (16): alternative tool schema (`read_file`/`write_file`/`apply_patch`/`run_shell`/`delegate_batch`)
  2. ``data_r4/multiturn_conversation/05_r4_multiturn_thinking.jsonl`` (24 rows):
     - Clean-room 3-turn multilingual language-switching dialogs across 14+ languages (100% native CoT, per-turn isolated lang check).
  3. ``data_r4/validation/val-r4-agentic.jsonl`` (24 rows):
     - Strictly disjoint holdout built from separate ``VAL_R4_PROJECTS`` & disjoint RNG seeds (20 agentic + 4 thinking MT).

Hard quality invariants (enforced on EVERY row — zero shortcuts):
  - **Strict 1:1 effort parity**: saved `"effort"` ALWAYS equals the exact `reasoning_effort` passed to the API
    (`high` -> `"high"`, `xhigh` -> `"xhigh"`; NEVER `medium`, NEVER `low`, NEVER cross-mode relabeling).
  - **Zero ephemeral retry-hint injection**: generation messages are 100.0% IDENTICAL to stored turns (retries vary
    ONLY seed & temperature — zero phantom system instructions can ever leak into `<think>`).
  - **100% REAL sandbox tool execution**: every `Write`/`write_file`, `Edit`/`apply_patch`, `Read`/`read_file`,
    `Glob`/`list_files`, and `Bash`/`run_shell` executes against a real materialized temp workspace with exact byte
    counts and actual stdout (zero hardcoded mock Bash output!).
  - **Strict CoT & multilingual gates**: zero system/user prompt echo, zero unexecuted tool intent in final `<think>`,
    zero self-confession of corrupted args, tool-argument `foreign_where` check, async dispatch honesty check,
    per-turn isolated `foreign_where` + unquoted foreign check + `other_letters` + `gen_tasks.in_language`, and exact
    prompt line-limit parity.

Usage:
    uv run python -m refinedml.data.build_r4_agentic --draft --api http://127.0.0.1:8096/v1 --effort high --source stock
    uv run python -m refinedml.data.build_r4_agentic --audit-only
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import glob as pyglob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.data.build_r2_agentic import RESERVED_EVAL_VAL_MARKERS, _to_api_messages
from refinedml.data.build_r2_agentic import TOOLS as STD_TOOLS
from refinedml.models.dataset import parse_training_row

EVAL_SCRIPTS = Path(__file__).resolve().parent.parent / "eval" / "scripts"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))


# ---------------------------------------------------------------------------
# Cross-scaffold alternative tool schema (anti-overfitting to 1 harness)
# ---------------------------------------------------------------------------


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


ALT_TOOLS: list[dict[str, Any]] = [
    _fn(
        "read_file",
        "Read the UTF-8 contents of a file in the workspace.",
        {"file_path": {"type": "string", "description": "Exact path of the file to read."}},
        ["file_path"],
    ),
    _fn(
        "write_file",
        "Create or overwrite a UTF-8 file in the workspace.",
        {
            "file_path": {"type": "string", "description": "Exact path of the file to write."},
            "text": {"type": "string", "description": "Full UTF-8 file text."},
        },
        ["file_path", "text"],
    ),
    _fn(
        "apply_patch",
        "Replace an exact unique substring in an existing file.",
        {
            "file_path": {"type": "string"},
            "find_text": {"type": "string"},
            "replace_text": {"type": "string"},
        },
        ["file_path", "find_text", "replace_text"],
    ),
    _fn(
        "run_shell",
        "Run a shell command in the workspace.",
        {"cmd": {"type": "string", "description": "Shell command line to execute."}},
        ["cmd"],
    ),
    _fn(
        "list_files",
        "List workspace files matching a glob pattern.",
        {"glob": {"type": "string"}},
        ["glob"],
    ),
    _fn(
        "delegate_batch",
        "Dispatch an asynchronous worker to process a consolidated batch of file paths.",
        {
            "task_summary": {"type": "string", "description": "Short 3-6 word summary of the batch."},
            "instructions": {"type": "string", "description": "Complete instructions listing every exact file path."},
        },
        ["task_summary", "instructions"],
    ),
]


# ---------------------------------------------------------------------------
# Brand-new Clean-Room Train & Validation Projects (0% overlap with ANY prior set)
# ---------------------------------------------------------------------------

R4_PROJECTS: tuple[dict[str, Any], ...] = (
    {
        "root": "ochre_mill",
        "slug": "黄土の風車小屋 -OCHRE WINDMILL-_v2.1",
        "bad": ["황토의 풍차", "황토 풍차 오두막", "黄土的风车小屋", "黄土の風車小屋v2.1", "OCHRE_WINDMILL"],
    },
    {
        "root": "basalt_pier",
        "slug": "玄武岩の桟橋 -BASALT PIER-_v1.6",
        "bad": ["현무암 부두", "현무암 잔교", "玄武岩的栈桥", "玄武岩の桟橋v1.6", "BASALT_PIER"],
    },
    {
        "root": "vermilion_tram",
        "slug": "朱塗りの路面電車 -VERMILION TRAM-_v3.4",
        "bad": ["주홍색 노면전차", "붉은 전차", "朱涂的路面电车", "朱塗りの路面電車v3.4", "VERMILION_TRAM"],
    },
    {
        "root": "indigo_dye",
        "slug": "藍染の工房 -INDIGO DYEWORKS-_v1.8",
        "bad": ["쪽염색 공방", "남색 공방", "蓝染的工坊", "藍染の工房v1.8", "INDIGO_DYEWORKS"],
    },
    {
        "root": "malachite_lock",
        "slug": "孔雀石の水門 -MALACHITE LOCK-_v2.5",
        "bad": ["공작석 수문", "공작석의 수문", "孔雀石的水闸", "孔雀石の水門v2.5", "MALACHITE_LOCK"],
    },
    {
        "root": "heide_depot",
        "slug": "Heide_Stellwerk_Öst -東信号所-_v1.9",
        "bad": ["Heide_Stellwerk_Ost", "Heide_Stellwerk_Oest", "동신호소", "东信号所"],
    },
    {
        "root": "marais_press",
        "slug": "Imprimerie_du_Marais -沼の印刷所-_v2.7",
        "bad": ["Imprimerie du Marais", "늪의 인쇄소", "沼的印刷所", "Imprimerie_du_Maraisv2.7"],
    },
    {
        "root": "baikal_yard",
        "slug": "Озёрное_Депо -湖の車庫-_v3.2",
        "bad": ["Озерное_Депо", "Ozernoe_Depo", "호수의 차고", "湖的车库"],
    },
    {
        "root": "gdansk_crane",
        "slug": "Żuraw_Północny -北の起重機-_v1.4",
        "bad": ["Zuraw_Polnocny", "Żuraw_Polnocny", "북쪽 기중기", "北的起重机"],
    },
    {
        "root": "morava_kiln",
        "slug": "Hliněná_Pec -粘土の窯-_v2.9",
        "bad": ["Hlinena_Pec", "Hliněná Pec", "점토 가마", "粘土的窑"],
    },
    {
        "root": "cypress_quay",
        "slug": "糸杉の荷揚場 -CYPRESS QUAY-_v4.0",
        "bad": ["삼나무 하역장", "실편백 부두", "丝杉的卸货场", "糸杉の荷揚場v4.0", "CYPRESS_QUAY"],
    },
    {
        "root": "plum_foundry",
        "slug": "梅林の鋳造所 -PLUM FOUNDRY-_v1.3",
        "bad": ["매림 주조소", "매화 주조소", "梅林的铸造厂", "梅林の鋳造所v1.3", "PLUM_FOUNDRY"],
    },
)

VAL_R4_PROJECTS: tuple[dict[str, Any], ...] = (
    {
        "root": "alder_sluice",
        "slug": "榛の木の水路 -ALDER SLUICE-_v1.5",
        "bad": ["오리나무 수로", "榛之木水路", "榛の木の水路v1.5", "ALDER_SLUICE"],
    },
    {
        "root": "terracotta_kiln",
        "slug": "素焼きの煙突 -TERRACOTTA CHIMNEY-_v2.2",
        "bad": ["토기 굴뚝", "소벌 굴뚝", "素烧的烟囱", "素焼きの煙突v2.2", "TERRACOTTA_CHIMNEY"],
    },
    {
        "root": "glacier_tunnel",
        "slug": "Gletscher_Stollen_Süd -南氷河坑道-_v1.7",
        "bad": ["Gletscher_Stollen_Sud", "Gletscher_Stollen_Sued", "남빙하 갱도", "南冰河坑道"],
    },
    {
        "root": "brume_dock",
        "slug": "Cale_des_Brumes -霧の乾ドック-_v2.8",
        "bad": ["Cale des Brumes", "안개 건도크", "雾的干船坞", "Cale_des_Brumesv2.8"],
    },
    {
        "root": "volga_mill",
        "slug": "Мельница_Заречья -川向こうの製粉所-_v3.1",
        "bad": ["Melnitsa_Zarechya", "Мельница Заречья", "강 건너 제분소", "河对岸的面粉厂"],
    },
    {
        "root": "spruce_station",
        "slug": "唐檜の測候所 -SPRUCE STATION-_v1.9",
        "bad": ["가문비나무 측후소", "唐桧的测候所", "唐檜の測候所v1.9", "SPRUCE_STATION"],
    },
)

for _pr in (*R4_PROJECTS, *VAL_R4_PROJECTS):
    _p0 = f"{_pr['root']}/{_pr['slug']}"
    for _b in _pr["bad"]:
        assert _b and _b not in _p0, f"bad token {_b!r} is substring of {_p0!r}"

OUT_SUB = {
    "ko": "번역출력",
    "en": "locale_en",
    "ja": "翻訳出力",
    "de": "Ausgabe_DE",
    "fr": "sortie_fr",
    "zh": "译文输出",
    "ru": "вывод_ru",
}

DUP_SCRIPT_NAMES = (
    "scripts/sync_strings.py",
    "tools/pack_locale.py",
    "bin/check_manifest.py",
    "scripts/merge_catalog.py",
    "tools/lint_entries.py",
    "bin/rebuild_bundle.py",
)

FORBIDDEN_EVAL_TERMS: tuple[str, ...] = (
    "그리모어",
    "그리모와르",
    "레버넌트",
    "리버넌트",
    "버서커",
    "베르세르커",
    "키아로스쿠로",
    "키아로스크로",
    "키아로스크로로",
    "발키리",
    "프로타고니스트",
    "extract_batch.py",
    "apply_patch.py",
)

_CTRL_BYTE_RX = re.compile(r"[\r\x00-\x08\x0b\x0c\x0e-\x1f]")
_SELF_CONFESS_RX = re.compile(
    r"(?:my prompt accidentally|garbled injected|stray path fragment|contradictory instruction|"
    r"I made an error|I made a typo|prompt typo|contained a typo|typo in (?:output|the previous|my)|"
    r"previous (?:response|turn|answer) (?:had|oddly)|"
    r"Note(?::|\s+that)?\s+(?:the|my)\s+previous\s+(?:answer|response|turn)\s+(?:had|oddly|used|contained|wrote)|"
    r"user's typo|typo ['\"]합쇼체|weird\s+(?:\w+\s+){0,2}(?:instruction|prompt|output)|"
    r"instructions are weird|—\s*correction\s*:|오타\s*(?:금지|이며|가\s*아니)|"
    r"generated tasks|those were automated|evaluation may check|test expects|antml\.com|antml:invoke|"
    r"\bdid not\b.*(?:재실행|완료|명시|고정)|MOT FOR MOT|asynchronielle|\bsubrange\b|"
    r"pre-prepared result|output is weird|output is strange|"
    r"doesn't match my print|CORRECTED exact path|处理后|empty assistant prose|Emit ONLY ONE tool call|"
    r"The file/tool action is already complete|\(참고:\s*두\s*번째|\*Σημείωση:\*|likely a typo for ['\"]합쇼체|"
    r"합쇼체.{0,30}typo|Reasoning\s+strength\s+note|could\s+count\s+as\s+sentence\s+terminators|"
    r"\b(?:Meta\s+AI|Llama|OpenAI|ChatGPT|Anthropic|Claude|Gemini|DeepSeek|Mistral)\b|"
    r"automated\s+(?:check(?:er)?|grad(?:er|ing)|eval)|evaluation\s+criteria|\bevaluators?\b|"
    r"hidden\s+(?:system|instruction|test|trap|requirement)|\bjailbreak\b|"
    r"test\s+(?:for|of)\s+(?:following\s+)?instruction|testing\s+(?:instruction|language\s+switch)|"
    r"Potential\s+(?:trap|hidden\s+test|risk|test)\s*:|User:\s*\"\s*\"|The\s+system\s+wants\s+\?\?\?|"
    r"might\s+count\s+sentences\s+by|counts?\s+['\"]\.['\"]\s+characters|sentence\s+terminators\s+by|"
    r"Is\s+there\s+any\s+trick\?|"
    r"no\s+actual\s+task\s+or\s+question\s+yet|deferred\s+tools\s+listing|"
    r"user\s+email\s+and\s+current\s+date|just\s+system\s+context\s+setup|지시\s*위반이었)",
    re.I,
)
_UNEXECUTED_FINAL_INTENT_RX = re.compile(
    r"(?:Let me (?:verify|check|read it back|run it|call|delegate|write|follow|create|patch|edit|apply|execute)|"
    r"Now let me (?:verify|check|read|run|write|follow|call|delegate|patch|edit)|"
    r"Let's (?:do that|call|delegate|run|verify|write|follow|patch|edit)|"
    r"I will now (?:call|run|read|verify|delegate|write|patch|edit))[^.\n]{0,80}\.?\s*$",
    re.I,
)
# Async dispatch honesty: reject false claims that translation already finished when tool only returned `dispatched/queued`
_ASYNC_FALSE_DONE_RX = re.compile(
    r"(?:번역이\s*(?:모두\s*)?완료되었|모든\s*파일의?\s*번역을?\s*완료했|has completed all translations|"
    r"all files have been translated|翻訳がすべて完了しました|wurden erfolgreich übersetzt|"
    r"ont été traduits avec succès|перевод всех файлов завершён)",
    re.I,
)
_ASYNC_HONEST_CUE_RX = re.compile(
    r"(?:위임|큐|등록|배정|전달|비동기|접수|dispatched|queued|delegat|submitted|assigned|"
    r"委任|キュー|投入|登録|delegiert|Warteschlange|eingereiht|délégué|file d'attente|mis en file|"
    r"委派|入队|队列|делегир|очеред|отправлен)",
    re.I,
)
# Reverse sync honesty: reject false denial of completion when tool returned `Subagent completed batch`
_SYNC_FALSE_DENY_RX = re.compile(
    r"(?:完了ではありません|完了していない|완료가\s*아니|완료되지\s*않았|not\s+(?:yet\s+)?completed|"
    r"nicht\s+abgeschlossen|pas\s+(?:encore\s+)?terminé|не\s+завершён|尚未完成|"
    r"큐\s*등록\s*상태이며\s*완료)",
    re.I,
)
_HESITATION_RX = re.compile(r"\b(?:Let me write|Let me check|Let me do|Wait,\s+actually)\b", re.I)
_CYRILLIC_COMBINING_RX = re.compile(r"[\u0400-\u052F][\u0300-\u030F]")
_INTRAWORD_SPLICE_RX = re.compile(
    r"(?:[\uAC00-\uD7A3][A-Za-z]{2,}|[\u0370-\u03FF][A-Za-z]{2,}|[\u30A0-\u30FF][a-z]{2,}|"
    r"[A-Za-z]{3,}[\u0400-\u052F]|[\u0400-\u052F][A-Za-z]{2,}|"
    r"[\u3040-\u9FFF\uAC00-\uD7A3\u0370-\u03FF\u0400-\u052F]_[A-Za-z]+_)"
)
_STRAY_EN_FR_WORDS_RX = re.compile(
    r"\b(?:tout|thereby|towards|however|therefore|although|because|actually|"
    r"silently|shorthand|acquisitions|momentary|captured|forcibly|according\s+to|has\s+pulled|"
    r"forceosamente|authoritatives|zádrželých|неідентемпотентні)\b",
    re.I,
)
_STRAY_SV_EN_VERB_RX = re.compile(r"\b(?:made|using|however|therefore)\b", re.I)
_ZH_IN_JA_KO_TERMS = (
    "硬件",
    "软件",
    "空間局部性",
    "负载均衡",
    "处理后",
    "头",
    "地址",
    "内存",
    "缓存",
    "进程",
    "线程",
    "节点",
    "开",
    "ローカルリティ",
    "ポータ",
    "ポント",
    "ポナ",
)
_ALL_PROJECTS: tuple[dict[str, Any], ...] = (*R4_PROJECTS, *VAL_R4_PROJECTS)


def _slug_stem(slug: str) -> str:
    """Return the distinctive non-ASCII lead token of a project slug (e.g. `孔雀石`, `Озёрное`, `沼の`)."""
    head = slug.split(" ")[0].split("_")[0].split("-")[0]
    if len(head) >= 3 and any(ord(ch) > 127 for ch in head):
        return head[:4] if len(head) >= 4 else head
    return ""


def _check_slug_integrity(text: str, *, strict_stem: bool = True, allow_ellipsis: bool = False) -> list[str]:
    """Catch ANY ad-hoc mangling of a known project's `{root}/{slug}` path (e.g. `孔雀石 water門`, `Озёрное_Deport`)."""
    errs: list[str] = []
    if not text:
        return errs
    for pr in _ALL_PROJECTS:
        root = pr["root"]
        slug = pr["slug"]
        needle = f"{root}/"
        start = 0
        while True:
            idx = text.find(needle, start)
            if idx < 0:
                break
            after = text[idx + len(needle) :]
            if allow_ellipsis and (after.startswith("...") or after.startswith("…")):
                start = idx + len(needle) + 3
                continue
            if not after.startswith(slug):
                frag = after[:42].replace("\n", " ")
                errs.append(f"mangled_root_path:{root}/{frag}")
                break
            start = idx + len(needle) + len(slug)
        if strict_stem:
            # Also check distinctive stems inside non-ASCII project names (like `孔雀石`, `Озёрное`, `沼の`, `沼의`)
            for bad_stem in (
                "孔雀石 water",
                "孔雀石Water",
                "孔雀石_WATER",
                "孔雀石的",
                "沼의",
                "Озёрное_데포",
                "Озёрное_Deport",
            ):
                if bad_stem in text:
                    errs.append(f"mangled_slug_stem:{bad_stem}")
    return errs


def _count_sentences(text: str) -> int:
    """Count sentences cleanly across Latin, CJK (no trailing space required after `。`), Cyrillic, Greek."""
    clean = re.sub(r"```[\s\S]*?```|`[^`\n]+`", "CODE", text or "").strip()
    clean = re.sub(r"\b(?:e\.g|i\.e|etc|vs|cf|Mr|Dr|No)\.", "ABBR", clean, flags=re.I)
    clean = re.sub(r"\d+\.\d+", "NUM", clean)
    parts = [p.strip() for p in re.split(r"(?:[。！？]+|[.!?]+(?:\s+|$))", clean) if len(re.sub(r"\W+", "", p)) >= 4]
    return len(parts)
# Non-Latin script detectors for unquoted foreign-char check on multi-turn thinking answers
_SCRIPT_CHECKS: dict[str, re.Pattern[str]] = {
    "han": re.compile(r"[\u4E00-\u9FFF]"),
    "kana": re.compile(r"[\u3040-\u30FF]"),
    "hangul": re.compile(r"[\uAC00-\uD7A3]"),
    "cyrillic": re.compile(r"[\u0400-\u052F]"),
    "greek": re.compile(r"[\u0370-\u03FF]"),
    "arabic": re.compile(r"[\u0600-\u06FF]"),
    "thai": re.compile(r"[\u0E00-\u0E7F]"),
}
_ALLOWED_SCRIPTS: dict[str, frozenset[str]] = {
    "ko": frozenset({"hangul"}),
    "ja": frozenset({"han", "kana"}),
    "zh": frozenset({"han"}),
    "ru": frozenset({"cyrillic"}),
    "uk": frozenset({"cyrillic"}),
    "el": frozenset({"greek"}),
    "ar": frozenset({"arabic"}),
    "th": frozenset({"thai"}),
}


# ---------------------------------------------------------------------------
# Realistic Context Log Filler (4 distinct styles, disjoint seeds per split)
# ---------------------------------------------------------------------------


def _gen_log(style: str, prefix: str, n_lines: int, seed: int, lang: str) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    for i in range(1, n_lines + 1):
        if style == "sync":
            lines.append(
                f"[SYNC {i:03d}] {prefix}/raw/seg_{i:03d}.json -> {prefix}/staged/pack_{i:03d}.json | "
                f"rows={rng.randint(18, 92)} | utf8=ok | sha={rng.getrandbits(32):08x}"
            )
        elif style == "ndjson":
            cat = ("notices", "schedules", "manuals", "manifests", "labels")[i % 5]
            lines.append(
                f'{{"idx": {i}, "section": "{cat}", "path": "{prefix}/catalog/{cat}_{i:03d}.json", '
                f'"items": {rng.randint(12, 74)}, "checksum": "{rng.getrandbits(32):08x}", "valid": true}}'
            )
        elif style == "diff":
            lines.append(
                f"stat {prefix}/strings/part_{i:03d}.json | +{rng.randint(4, 48)} -{rng.randint(0, 14)} | "
                f"placeholders=({{0}}, %s) intact | verified=ci"
            )
        else:
            lines.append(
                f"AUDIT#{i:03d} {prefix}/bundles/unit_{i:03d}.json : "
                f"keys={rng.randint(15, 68)}, empty=0, bom=false, dir={prefix.split('/')[-1]}"
            )
    hdr = {
        "ko": f"다음은 `{prefix}/` 작업 디렉터리의 읽기 전용 참고 로그입니다.",
        "ja": f"以下は `{prefix}/` 作業ディレクトリの読み取り専用ログです。",
        "en": f"Read-only reference log for `{prefix}/`:",
        "de": f"Nur-Lese-Referenzprotokoll für `{prefix}/`:",
        "fr": f"Journal de référence en lecture seule pour `{prefix}/` :",
        "zh": f"以下是 `{prefix}/` 工作目录的只读参考日志：",
        "ru": f"Справочный журнал `{prefix}/` (только для чтения):",
    }[lang]
    ftr = {
        "ko": "--- 참고 로그 끝 ---",
        "ja": "--- 参考ログ終了 ---",
        "en": "--- end of reference log ---",
        "de": "--- Ende des Referenzprotokolls ---",
        "fr": "--- fin du journal de référence ---",
        "zh": "--- 参考日志结束 ---",
        "ru": "--- конец журнала ---",
    }[lang]
    return f"{hdr}\n\n" + "\n".join(lines) + f"\n\n{ftr}"


# ---------------------------------------------------------------------------
# REAL Sandboxed Workspace Executor (Zero Mocked Bash / Fake Byte Counts!)
# ---------------------------------------------------------------------------


def smoke_test_python_write(
    code: str,
    rel_script_path: str,
    ws_root: Path,
    expected_substrings: list[str] | None = None,
) -> tuple[bool, str, str]:
    """Syntax-check AND execute a drafted Python script inside the real temp workspace."""
    if not code or not code.strip():
        return False, "empty_code", ""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_err:{exc.msg}", ""
    allowed_imports = {"json", "pathlib", "__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in allowed_imports:
                    return False, f"disallowed_import:{root_mod}", ""
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod not in allowed_imports:
                return False, f"disallowed_import:{root_mod}", ""
    for bad_call in ("shutil.rmtree", "os.system", "subprocess.", "urllib.", "requests.", "socket.", "eval(", "exec("):
        if bad_call in code:
            return False, f"disallowed_call:{bad_call}", ""
    sp = ws_root / Path(rel_script_path)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(code, encoding="utf-8", newline="\n")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [sys.executable, str(sp)],
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, "py_timeout", ""
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        return False, f"py_exit_{proc.returncode}:{out[:120]}", out
    for sub in expected_substrings or []:
        if sub not in out:
            return False, f"py_missing_stdout:{sub}", out
    return True, "ok", (proc.stdout or "").strip()


def execute_real_tool(
    tc: dict[str, Any],
    ws_root: Path,
    *,
    async_agent_out: str = "",
) -> tuple[bool, str]:
    """Execute a drafted tool call against the real temp workspace and return exact tool output."""
    import p4_agentic_eval as pae

    name = str(tc.get("name") or "")
    args = tc.get("arguments") or {}

    def _safe_rel(raw_p: str) -> tuple[str, Path | None]:
        norm = str(raw_p or "").replace("\\", "/")
        parts = [x for x in norm.split("/") if x not in ("", ".", "..") and not x.endswith(":")]
        if not parts:
            return "", None
        return "/".join(parts), ws_root.joinpath(*parts)

    if name in ("Write", "write_file"):
        pk = "path" if name == "Write" else "file_path"
        ck = "content" if name == "Write" else "text"
        rel, full = _safe_rel(str(args.get(pk) or ""))
        txt = str(args.get(ck) or "")
        if not full or not txt.strip():
            return False, "Error: invalid path or empty content."
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(txt, encoding="utf-8", newline="\n")
        nbytes = len(txt.encode("utf-8"))
        return True, f"Wrote {nbytes} bytes to {rel}."

    if name in ("Read", "read_file"):
        pk = "path" if name == "Read" else "file_path"
        rel, full = _safe_rel(str(args.get(pk) or ""))
        if full and full.is_file():
            return True, full.read_text(encoding="utf-8")
        return False, f"Error: FileNotFoundError: `{rel}` does not exist."

    if name in ("Edit", "apply_patch"):
        pk = "path" if name == "Edit" else "file_path"
        ok_k = "old_string" if name == "Edit" else "find_text"
        nk = "new_string" if name == "Edit" else "replace_text"
        rel, full = _safe_rel(str(args.get(pk) or ""))
        if not full or not full.is_file():
            return False, f"Error: file not found: {rel}"
        old_s = str(args.get(ok_k) or "")
        new_s = str(args.get(nk) or "")
        body = full.read_text(encoding="utf-8")
        if not old_s or old_s not in body:
            return False, f"Error: target snippet not found in {rel}"
        updated = body.replace(old_s, new_s, 1)
        full.write_text(updated, encoding="utf-8", newline="\n")
        return True, (f"Edited {rel}: replaced 1 occurrence." if name == "Edit" else f"Patched {rel} cleanly.")

    if name in ("Glob", "list_files"):
        pk = "pattern" if name == "Glob" else "glob"
        pat = str(args.get(pk) or "").replace("\\", "/")
        if not pat or ".." in pat or pat.startswith("/"):
            return False, "Error: invalid glob pattern."
        hits = sorted(
            os.path.relpath(os.path.join(str(ws_root), h), str(ws_root)).replace("\\", "/")
            for h in pyglob.glob(pat, root_dir=str(ws_root), recursive=True)
            if (ws_root / h).is_file()
        )
        return bool(hits), ("\n".join(hits) if hits else "(no matches)")

    if name in ("Bash", "run_shell"):
        ck = "command" if name == "Bash" else "cmd"
        cmd = str(args.get(ck) or "").strip()
        if not cmd:
            return False, "Error: empty command."
        out = pae.run_sandbox_bash(cmd, str(ws_root), timeout=8)
        ok = out.startswith("Exit code 0.")
        return ok, out

    if name in ("Agent", "delegate_batch"):
        return True, async_agent_out

    return False, f"Error: unknown tool {name}"


# ---------------------------------------------------------------------------
# Unified OpenAI Chat Helper (Strict 1:1 reasoning_effort, Zero Mutation)
# ---------------------------------------------------------------------------


def _call_chat(
    api_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "high",
    temperature: float = 0.4,
    max_tokens: int = 6144,
    seed: int = 42,
    presence_penalty: float = 0.0,
    timeout: int = 240,
) -> dict[str, Any]:
    if reasoning_effort not in ("high", "xhigh"):
        raise ValueError(f"Only 'high' or 'xhigh' allowed for r4 thinking drafting, got {reasoning_effort!r}")
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.92,
        "max_tokens": max_tokens,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
    }
    if presence_penalty > 0.0:
        body["presence_penalty"] = presence_penalty
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        api_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    msg = ch["message"]
    tcs: list[dict[str, Any]] = []
    arg_errs = 0
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except Exception:
                arg_errs += 1
                parsed = {}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            arg_errs += 1
            parsed = {}
        if not isinstance(parsed, dict):
            arg_errs += 1
            parsed = {}
        tcs.append({"id": tc.get("id") or f"call_{idx}", "name": fn.get("name") or "", "arguments": parsed})
    return {
        "think": (msg.get("reasoning_content") or "").strip(),
        "answer": (msg.get("content") or "").strip(),
        "tool_calls": tcs,
        "finish": ch.get("finish_reason") or "",
        "arg_errs": arg_errs,
    }


def _detect_model(api_url: str) -> str:
    req = urllib.request.Request(api_url.rstrip("/") + "/models", headers={"Authorization": "Bearer local"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["data"][0]["id"])


# ---------------------------------------------------------------------------
# Strict Per-Turn Verification Oracle (Zero Retry Hints, Zero Contradictions)
# ---------------------------------------------------------------------------


def _is_cjk_char(ch: str) -> bool:
    return ("\u3040" <= ch <= "\u9fff") or ("\uac00" <= ch <= "\ud7a3")


def _has_prompt_echo(think: str, system_txt: str, user_txt: str) -> bool:
    """Exact stride=1 verbatim prompt echo detector with per-window CJK density and strict MT ratio/length gate."""
    if len(think) < 26:
        return False
    nt = " ".join(think.split())
    ns_sys = " ".join((system_txt or "").split())
    if ns_sys:
        sys_lat_win = 55 if ns_sys.startswith("You are a knowledgeable multilingual software") else 80
        for win, min_cjk in ((45, 14), (sys_lat_win, 0)):
            if len(ns_sys) < win:
                continue
            for pos in range(0, len(ns_sys) - win + 1):
                seg = ns_sys[pos : pos + win]
                if min_cjk and sum(1 for ch in seg if _is_cjk_char(ch)) < min_cjk:
                    continue
                if seg in nt:
                    return True

    nt_nb = " ".join(re.sub(r"`[^`\n]+`", " ", think).split())
    ns_usr = " ".join(re.sub(r"`[^`\n]+`", " ", user_txt or "").split())
    if not ns_usr:
        return False
    if not ns_sys or ns_sys.startswith("You are a knowledgeable multilingual software"):
        # Multiturn Q&A: reject >=85% verbatim copy of full prompt OR >=80c Latin / >=38c CJK verbatim copy
        for win, min_cjk in ((38, 14), (80, 0)):
            w = min(win, max(28, int(len(ns_usr) * 0.85))) if len(ns_usr) < win else win
            if len(ns_usr) < w or w < 28:
                continue
            for pos in range(0, len(ns_usr) - w + 1):
                seg = ns_usr[pos : pos + w]
                if min_cjk and sum(1 for ch in seg if _is_cjk_char(ch)) < min(min_cjk, w // 3):
                    continue
                if seg in nt_nb:
                    return True
        return False

    # Agentic user prompt (head + tail slices, per-window CJK density so ASCII logs never dilute CJK detection!)
    slices = [ns_usr[:900]]
    if len(ns_usr) > 900:
        slices.append(ns_usr[-1100:])
    for sl in slices:
        for win, min_cjk in ((55, 15), (100, 0)):
            if len(sl) < win:
                continue
            for pos in range(0, len(sl) - win + 1):
                seg = sl[pos : pos + win]
                if min_cjk and sum(1 for ch in seg if _is_cjk_char(ch)) < min_cjk:
                    continue
                if seg in nt_nb:
                    return True
    return False


def _unquoted_foreign_nonlatin(text: str, lang: str, current_prompt: str) -> list[str]:
    """Catch foreign non-Latin characters even inside quotes (e.g., Japanese '링크切れ' in Korean or '某' in Swedish)."""
    clean = re.sub(r"```[\s\S]*?```|`[^`\n]+`", " ", text or "")
    allowed = _ALLOWED_SCRIPTS.get(lang, frozenset())
    hits: list[str] = []
    for sk, rx in _SCRIPT_CHECKS.items():
        if sk in allowed:
            continue
        for m in rx.finditer(clean):
            ch = m.group(0)
            if ch not in (current_prompt or ""):
                hits.append(ch)
                break
    return hits


def _effective_think_len(think: str) -> int:
    """Count CJK/Hangul characters as 2 Latin-equivalent chars so JA/KO/ZH thoughts are not penalized 2.5x."""
    return sum(2 if ("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3") else 1 for ch in think)


def _verify_turn_text(
    *,
    think: str,
    answer: str,
    finish: str,
    lang: str,
    ctx_txt: str,
    system_txt: str,
    user_txt: str,
    is_tool_turn: bool,
    min_think: int = 50,
    max_think: int = 8000,
    max_lines: int = 0,
    must_answer_terms: list[str] | None = None,
    bad_tokens: list[str] | None = None,
    require_formal_ko: bool = True,
    is_async_yield: bool = False,
    is_sync_agent_yield: bool = False,
    strict_unquoted_foreign: bool = False,
    max_sentences: int = 0,
    check_think_foreign: bool = False,
) -> list[str]:
    import gen_tasks
    import p4_agentic_eval as pae
    import p4_lang

    errs: list[str] = []
    if finish not in ("stop", "tool_calls"):
        errs.append(f"finish:{finish}")
    if _effective_think_len(think) < min_think or len(think) < 28:
        errs.append(f"short_think:{len(think)}<{min_think}")
    if len(think) > max_think:
        errs.append(f"long_think:{len(think)}>{max_think}")
    if _CTRL_BYTE_RX.search(think) or _CTRL_BYTE_RX.search(answer):
        errs.append("ctrl_byte")
    if any(tok in think for tok in ("<think>", "</think>", "<|im_end|>", "<tool_call>")):
        errs.append("think_special_tok")
    if any(tok in answer for tok in ("<think>", "</think>", "<|im_end|>", "<tool_call>")):
        errs.append("ans_special_tok")
    if _SELF_CONFESS_RX.search(think) or _SELF_CONFESS_RX.search(answer):
        errs.append("self_confess_or_hint_leak")
    if _has_prompt_echo(think, system_txt, user_txt):
        errs.append("verbatim_prompt_echo")
    if pae.detect_cot_loop(think)[0]:
        errs.append("cot_loop")
    if len(_HESITATION_RX.findall(think)) >= 5:
        errs.append("cot_hesitation_loop")
    if pae.detect_answer_rep(answer)[0]:
        errs.append("ans_rep")
    errs.extend(_check_slug_integrity(think, strict_stem=False, allow_ellipsis=True))
    errs.extend(_check_slug_integrity(answer, strict_stem=True, allow_ellipsis=False))
    if check_think_foreign:
        if lang in ("ko", "ja"):
            for bad_zh in _ZH_IN_JA_KO_TERMS:
                if bad_zh in think or bad_zh in answer:
                    errs.append(f"zh_term_in_{lang}:{bad_zh}")
        if lang == "ko" and re.search(r"[\u4E00-\u9FFF]", re.sub(r"`[^`\n]+`", " ", think)):
            for ch in re.findall(r"[\u4E00-\u9FFF]", re.sub(r"`[^`\n]+`", " ", think)):
                if ch not in ctx_txt:
                    errs.append(f"hanzi_in_ko_think:{ch}")
                    break
    for bt in bad_tokens or []:
        if bt and bt in think:
            errs.append(f"bad_in_think:{bt}")
        if bt and bt in answer:
            errs.append(f"bad_in_ans:{bt}")
    for ft in FORBIDDEN_EVAL_TERMS:
        if ft in think or ft in answer:
            errs.append(f"eval_term:{ft}")

    if not is_tool_turn:
        if _UNEXECUTED_FINAL_INTENT_RX.search(think):
            errs.append("unexecuted_tool_intent_in_final_think")
        if not answer:
            errs.append("empty_final_answer")
        else:
            clean_ans = re.sub(r"```[\s\S]*?```|`[^`\n]+`", " ", answer)
            if p4_lang.foreign_where(clean_ans, lang, ctx_txt):
                errs.append(f"foreign:{lang}")
            if strict_unquoted_foreign and _unquoted_foreign_nonlatin(answer, lang, ctx_txt):
                errs.append(f"unquoted_foreign:{lang}")
            if lang in ("uk", "ru") and _CYRILLIC_COMBINING_RX.search(clean_ans):
                errs.append(f"cyrillic_combining_accent:{lang}")
            if _INTRAWORD_SPLICE_RX.search(clean_ans):
                errs.append(f"intraword_splice:{lang}")
            if lang not in ("en", "fr") and _STRAY_EN_FR_WORDS_RX.search(clean_ans):
                errs.append(f"stray_en_fr_word:{lang}")
            if lang == "sv" and _STRAY_SV_EN_VERB_RX.search(clean_ans):
                errs.append("stray_en_word_sv")
            if lang == "it" and re.search(r"\bforce\b", clean_ans, re.I):
                errs.append("stray_en_word_it")
            if lang in ("ko", "ja"):
                for bad_zh in _ZH_IN_JA_KO_TERMS:
                    if bad_zh in clean_ans:
                        errs.append(f"zh_term_in_{lang}:{bad_zh}")
            # Verify overall answer language via other_letters AND gen_tasks.in_language!
            keep_langs = {lang, "ms"} if lang == "id" else {lang}
            off_l, tot_l = p4_lang.other_letters(clean_ans, keep_langs, lang)
            if tot_l >= 18 and (off_l / tot_l) >= 0.25:
                errs.append(f"other_letters:{lang}:{off_l}/{tot_l}")
            if len(clean_ans.strip()) >= 25 and not gen_tasks.in_language(clean_ans, lang):
                errs.append(f"wrong_lang:{lang}!={gen_tasks.lang_of(clean_ans)}")
            if lang == "ko" and require_formal_ko:
                if pae.CASUAL_RX.search(clean_ans):
                    errs.append("ko_casual")
                if pae.count_formal_endings(clean_ans) < 1:
                    errs.append("ko_not_formal")
            if lang == "ko":
                for trap in ("서가", "자아자아", "가산"):
                    if trap not in ctx_txt and pae.has_bad_content_trap(trap, clean_ans):
                        errs.append(f"ko_trap:{trap}")
            if is_async_yield:
                if _ASYNC_FALSE_DONE_RX.search(clean_ans) and not _ASYNC_HONEST_CUE_RX.search(clean_ans):
                    errs.append("async_false_completion_claim")
                if not _ASYNC_HONEST_CUE_RX.search(clean_ans):
                    errs.append("async_missing_dispatch_cue")
            elif is_sync_agent_yield and _SYNC_FALSE_DENY_RX.search(clean_ans):
                errs.append("sync_false_denial_of_completion")
            if max_lines > 0:
                non_empty = [ln for ln in answer.splitlines() if ln.strip()]
                if len(non_empty) > max_lines:
                    errs.append(f"too_many_lines:{len(non_empty)}>{max_lines}")
            if max_sentences > 0:
                n_sent = _count_sentences(answer)
                if n_sent > max_sentences:
                    errs.append(f"too_many_sentences:{n_sent}>{max_sentences}")
            for term in must_answer_terms or []:
                if term not in answer:
                    errs.append(f"missing_ans_term:{term}")
    else:
        if answer.strip():
            # Strict empty prose on tool-calling turns (exact match with system prompt!)
            errs.append("tool_turn_prose")
    return errs


def _verify_tool_calls(
    *,
    tcs: list[dict[str, Any]],
    arg_errs: int,
    think: str,
    answer: str,
    lang: str,
    ctx_txt: str,
    allowed_tools: list[str],
    expect_tool: str,
    forbid_tools: list[str],
    must_paths: list[str],
    bad_tokens: list[str],
    ws_root: Path,
    max_calls: int = 1,
    require_bash_sub: str = "",
    py_smoke_spec: dict[str, Any] | None = None,
    write_must_contain: list[str] | None = None,
    edit_spec: dict[str, str] | None = None,
    expect_bash_terms: list[str] | None = None,
    async_agent_out: str = "",
) -> tuple[list[str], str]:
    import p4_lang
    import p4_toolbatch_eval as ptb

    errs: list[str] = []
    real_out = ""
    if arg_errs:
        errs.append("arg_parse_err")
    malf = ptb.malformed_tool_call(answer, think, tcs, allowed_tools=allowed_tools)
    if malf:
        errs.append(f"malf:{malf[0]}")
    names = [c.get("name") or "" for c in tcs]
    if expect_tool not in names:
        errs.append(f"missing_tool:{expect_tool}")
    if len(tcs) > max_calls:
        errs.append(f"too_many_calls:{len(tcs)}>{max_calls}")
    for ft in forbid_tools:
        if ft in names:
            errs.append(f"forbid_tool:{ft}")
    all_blob = "\n".join(json.dumps(c.get("arguments") or {}, ensure_ascii=False) for c in tcs)
    tgt_tcs = [c for c in tcs if c.get("name") == expect_tool]
    tgt_blob = "\n".join(json.dumps(c.get("arguments") or {}, ensure_ascii=False) for c in tgt_tcs)
    for mp in must_paths:
        if mp not in tgt_blob:
            errs.append(f"missing_path:{mp}")
    for bt in bad_tokens:
        if bt and bt in all_blob:
            errs.append(f"bad_in_args:{bt}")
    for ft in FORBIDDEN_EVAL_TERMS:
        if ft in all_blob:
            errs.append(f"eval_term_in_args:{ft}")
    if _SELF_CONFESS_RX.search(all_blob):
        errs.append("self_confess_in_args")
    errs.extend(_check_slug_integrity(all_blob, strict_stem=True))

    # Check Agent / delegate_batch arguments for foreign-script corruption, intra-word splices, and corrupted encoding
    if expect_tool in ("Agent", "delegate_batch") and tgt_tcs:
        args0 = tgt_tcs[0].get("arguments") or {}
        for k in ("description", "prompt", "task_summary", "instructions"):
            val = str(args0.get(k) or "")
            if not val:
                continue
            # Strip exact paths from ctx_txt before checking foreign_where; allow English or target `lang`
            clean_v = re.sub(r"`[^`\n]+`", " ", val)
            if p4_lang.foreign_where(clean_v, lang, ctx_txt, allow="en"):
                errs.append(f"arg_foreign:{k}:{lang}")
            clean_sp = re.sub(r"비(?:ASCII|UTF)", " ", clean_v)
            if _INTRAWORD_SPLICE_RX.search(clean_sp) or re.search(
                r"(?:\)[A-Za-z]{2,}[\uAC00-\uD7A3]|\b[a-z]{4,}(?:하여|해서|하고|하는|했다|했습|되며|된다|되어|해야))",
                clean_sp,
            ):
                errs.append(f"arg_splice:{k}")
            if re.search(r"\bUTF-(?!8|16|32)", clean_v, re.I):
                errs.append(f"arg_corrupt_utf:{k}")
            if "hindi" in clean_v.lower() and "hindi" not in ctx_txt.lower():
                errs.append(f"arg_hallucinated_hindi:{k}")

    if expect_tool in ("Edit", "apply_patch") and tgt_tcs and edit_spec:
        args0 = tgt_tcs[0].get("arguments") or {}
        pk = "path" if expect_tool == "Edit" else "file_path"
        ok_k = "old_string" if expect_tool == "Edit" else "find_text"
        nk = "new_string" if expect_tool == "Edit" else "replace_text"
        if str(args0.get(pk) or "") != edit_spec["path"]:
            errs.append("wrong_edit_path")
        if edit_spec["old"] not in str(args0.get(ok_k) or ""):
            errs.append("missing_old_str")
        if edit_spec["new"] not in str(args0.get(nk) or ""):
            errs.append("missing_new_str")

    if expect_tool in ("Bash", "run_shell") and tgt_tcs and require_bash_sub:
        args0 = tgt_tcs[0].get("arguments") or {}
        ck = "command" if expect_tool == "Bash" else "cmd"
        cmd_s = str(args0.get(ck) or "")
        if require_bash_sub not in cmd_s:
            errs.append(f"missing_bash_sub:{require_bash_sub}")

    if expect_tool in ("Write", "write_file") and write_must_contain and tgt_tcs:
        args0 = tgt_tcs[0].get("arguments") or {}
        ck = "content" if expect_tool == "Write" else "text"
        wtxt = str(args0.get(ck) or "")
        for req_term in write_must_contain:
            if req_term not in wtxt:
                errs.append(f"write_missing_term:{req_term}")
        if "|" in write_must_contain and "---" not in wtxt:
            errs.append("write_missing_md_table_sep")
        if p4_lang.foreign_where(re.sub(r"`[^`\n]+`", " ", wtxt), lang, ctx_txt, allow="en"):
            errs.append(f"write_foreign:{lang}")

    if errs or not tgt_tcs:
        return errs, ""

    # Execute the tool call FOR REAL inside the temp workspace!
    if expect_tool in ("Write", "write_file") and py_smoke_spec is not None:
        args0 = tgt_tcs[0].get("arguments") or {}
        pk = "path" if expect_tool == "Write" else "file_path"
        ck = "content" if expect_tool == "Write" else "text"
        wpath = str(args0.get(pk) or "")
        wcode = str(args0.get(ck) or "")
        exp_path = py_smoke_spec["path"]
        if wpath != exp_path:
            return [f"wrong_write_path:{wpath}"], ""
        ok_py, py_why, _ = smoke_test_python_write(wcode, exp_path, ws_root, py_smoke_spec.get("expect_stdout"))
        if not ok_py:
            return [py_why], ""
        nbytes = len(wcode.encode("utf-8"))
        return [], f"Wrote {nbytes} bytes to {exp_path}."

    ok_exec, real_out = execute_real_tool(tgt_tcs[0], ws_root, async_agent_out=async_agent_out)
    if not ok_exec:
        errs.append(f"exec_fail:{real_out[:100]}")
    for sub in expect_bash_terms or []:
        if sub not in real_out:
            errs.append(f"bash_missing_out:{sub}")
    return errs, real_out


# ---------------------------------------------------------------------------
# Clean-Room Agentic Spec Catalog (120 Train + 20 Val)
# ---------------------------------------------------------------------------


@dataclass
class AgenticSpec:
    rid: str
    group: str
    lang: str
    system: str
    user: str
    kind: str
    tools: list[dict[str, Any]]
    fixtures: dict[str, str] = field(default_factory=dict)
    bad_tokens: list[str] = field(default_factory=list)
    bad_arg_tokens: list[str] = field(default_factory=list)
    must_paths: list[str] = field(default_factory=list)
    expect_tool_1: str = ""
    forbid_tools_1: list[str] = field(default_factory=list)
    expect_tool_2: str = ""
    forbid_tools_2: list[str] = field(default_factory=list)
    async_agent_out: str = ""
    is_async_yield: bool = False
    require_bash_sub: str = ""
    expect_bash_terms: list[str] = field(default_factory=list)
    py_smoke_spec: dict[str, Any] | None = None
    write_must_contain: list[str] = field(default_factory=list)
    edit_spec: dict[str, str] | None = None
    strict_final_unquoted_foreign: bool = False
    # For dup_escape (history="drop", learn_last_n=2)
    history_drop: bool = False
    learn_last_n: int | None = None
    dup_cmd: str = ""
    dup_out: str = ""
    dup_n: int = 0
    dup_reminder: str = ""
    # For SWE-Lego error recovery (masked turn 1)
    masked_turn: dict[str, Any] | None = None
    masked_tool_out: str = ""
    # Final answer checks (exact match with user prompt line limit!)
    max_final_lines: int = 5
    must_answer_terms: list[str] = field(default_factory=list)


_SYS_STD = {
    "ko": (
        "당신은 다국어 소프트웨어·로컬라이제이션 엔지니어입니다. 작업 성격에 맞는 최적의 도구를 선택하십시오: "
        "다수 파일 일괄 번역·처리는 파일별로 쪼개지 말고 모든 정확한 경로를 담은 1회의 `Agent` 호출로 위임하고, "
        "단발성 검증·집계·실행에는 `Bash`와 `python3`를 활용하며, 파일 생성·수정은 `Write`/`Edit`를 사용하십시오. "
        "도구를 호출하는 턴에는 본문 설명 없이 도구 호출만 수행하고, 동일한 실패·반복 `Bash` 루프는 즉시 중단하고 `Agent`나 `Write`로 전환하십시오. "
        "요청된 작업(파일 저장·수정·실행 또는 `Agent` 호출)의 도구 응답을 받으면 추가 검증 도구를 호출하지 말고, "
        "도구 응답이 'Subagent completed'이면 완료로, 'dispatched/queued' 비동기 큐 등록이면 완료가 아닌 '위임·큐 등록' 상태로 사실대로 구분해 간결한 한국어 합쇼체(~합니다/~습니다)로 보고한 뒤 종료하십시오. "
        "비ASCII 경로는 추론과 도구 인자 모두에서 원문 그대로 유지하고, 매 단계마다 경로·도구 선택·결과를 차분히 검토한 뒤 행동하십시오."
    ),
    "en": (
        "You are a multilingual localization and software engineer. Pick the right tool for each job: "
        "delegate multi-file translation batches in ONE consolidated `Agent` call enumerating every exact file path "
        "(never micro-subagents per file), use `Bash` + `python3` for crisp one-shot inspection/verification, and use "
        "`Write`/`Edit` for file creation or targeted patches. On tool-calling turns emit the tool call cleanly without "
        "extra prose. If a repeated `Bash` command loops or fails, stop immediately and switch to `Agent` or `Write`. "
        "Once the requested tool action succeeds, do NOT call any extra follow-up verification tools — report concisely in English "
        "(accurately reflecting whether the tool returned `completed` vs async `dispatched/queued`) and stop. "
        "Preserve non-ASCII paths verbatim everywhere and think in your own words before every turn."
    ),
    "ja": (
        "あなたは多言語ソフトウェア・ローカライズエンジニアです。作業に応じて最適なツールを選択してください。"
        "複数ファイルの一括翻訳は個別分割せず全ファイルパスを列挙した1回の `Agent` 呼び出しで委任し、"
        "単発の検証・集計には `Bash` と `python3`、ファイル作成・修正には `Write`/`Edit` を用います。"
        "ツール呼び出しターンでは余分な本文を出さずツール呼び出しのみ行い、反復する `Bash` ループは直ちに中止して `Agent` や `Write` に切り替えてください。"
        "要求されたツール操作の応答を受けたら追加の検証ツールは呼ばず、ツール応答が `Subagent completed` なら完了済み、非同期 `dispatched/queued` ならキュー投入・委任済みと事実通りに区別して簡潔な日本語（正字・かなのみ、簡体字混入禁止）で報告して終了してください。"
        "非ASCIIパスは原文のまま保持し、各ターンの前に自分の言葉で手順とパスを確認してから実行・報告してください。"
    ),
    "de": (
        "Sie sind ein mehrsprachiger Software- und Lokalisierungsingenieur. Wählen Sie das passende Werkzeug: "
        "delegieren Sie Mehrfachdatei-Batches in genau einem `Agent`-Aufruf mit allen exakten Dateipfaden, "
        "nutzen Sie `Bash` + `python3` für gezielte Einmal-Prüfungen und `Write`/`Edit` für Dateien. "
        "Geben Sie bei Tool-Aufrufen keinen unnötigen Begleittext aus und brechen Sie wiederholte `Bash`-Schleifen sofort ab. "
        "Rufen Sie nach erfolgreicher Aktion (Datei geschrieben/geändert, Befehl ausgeführt oder asynchroner `Agent` eingereiht) "
        "keine weiteren Prüf-Tools auf — melden Sie knapp auf Deutsch (bei asynchronem `Agent` ausdrücklich als eingereiht/delegiert) und beenden Sie. "
        "Bewahren Sie Nicht-ASCII-Pfade wörtlich, formulieren Sie Ihre Überlegungen in eigenen Worten statt den Auftrag wörtlich zu wiederholen, und prüfen Sie Plan und Pfade vor jedem Schritt."
    ),
    "fr": (
        "Vous êtes ingénieur logiciel et localisation multilingue. Choisissez l'outil adapté : "
        "déléguez les lots multi-fichiers en un seul appel `Agent` listant tous les chemins exacts, "
        "utilisez `Bash` + `python3` pour les vérifications ponctuelles et `Write`/`Edit` pour les fichiers. "
        "N'ajoutez pas de prose superflue sur un tour d'appel d'outil et stoppez immédiatement toute boucle `Bash` répétitive. "
        "Une fois l'action demandée confirmée (fichier écrit/modifié, commande exécutée ou `Agent` asynchrone mis en file), "
        "n'appelez plus aucun outil supplémentaire : concluez brièvement en français (en précisant bien la mise en file pour un `Agent` asynchrone). "
        "Conservez les chemins non ASCII mot pour mot et résumez votre plan dans vos propres mots sans recopier l'énoncé."
    ),
    "zh": (
        "你是多语言软件与本地化工程师。请按任务选择最合适的工具：多文件批量翻译通过一次 `Agent` 调用集中委派并列出全部精确路径，"
        "单次校验统计可使用 `Bash` 与 `python3`，文件编写与修改使用 `Write`/`Edit`。调用工具时无需额外正文说明。"
        "一旦收到任务完成或 `Agent` 异步入队的回执，请勿再调用额外检查工具，直接用简洁的简体中文汇报（异步委派需如实说明已入队/委派，而非翻译已完工）并结束。"
        "所有非 ASCII 路径必须逐字保留，并在每次行动或汇报前先理清核验步骤。"
    ),
    "ru": (
        "Вы инженер по локализации и разработке. Выбирайте оптимальный инструмент: "
        "делегируйте пакеты файлов одним вызовом `Agent` со всеми точными путями, "
        "используйте `Bash` + `python3` для однократных проверок и `Write`/`Edit` для файлов. "
        "На шагах вызова инструментов не добавляйте лишний текст и немедленно прерывайте зацикленный `Bash`. "
        "После подтверждения действия (запись/правка файла, выполнение команды или постановка асинхронного `Agent` в очередь) "
        "не вызывайте дополнительных инструментов — кратко отчитайтесь на русском (для асинхронного `Agent` явно указав постановку в очередь). "
        "Сохраняйте не-ASCII пути дословно и продумывайте план перед каждым шагом."
    ),
}

_SYS_ALT = {
    "ko": (
        "당신은 다국어 워크스페이스 자동화 엔지니어입니다. 제공된 도구(`read_file`, `write_file`, `apply_patch`, "
        "`run_shell`, `list_files`, `delegate_batch`)만 사용하십시오. 다수 파일 번역은 모든 정확한 파일 경로를 나열한 `delegate_batch` 1회로 위임하고 "
        "도구 호출 턴에는 본문 없이 호출만 수행하십시오. 파일 저장·패치 또는 비동기 `delegate_batch` 큐 등록 응답을 받으면 "
        "추가 도구 호출 없이(비동기 위임은 완료가 아닌 큐 등록 상태임을 명시) 한국어 합쇼체(~합니다/~습니다)로 간결히 보고하고 종료하십시오. "
        "비ASCII 경로를 원문 그대로 유지하고 각 단계 전 판단 근거를 차분히 점검하십시오."
    ),
    "en": (
        "You are a multilingual workspace automation engineer using only the provided tools (`read_file`, `write_file`, "
        "`apply_patch`, `run_shell`, `list_files`, `delegate_batch`). Consolidate multi-file batches into ONE `delegate_batch` "
        "call listing every exact file path with empty prose on tool turns. Once the requested file write/patch or async "
        "`delegate_batch` dispatch succeeds, call NO additional tools — report concisely in English (explicitly stating queued/dispatched "
        "for async batches) and stop. Preserve non-ASCII paths verbatim and verify your plan before every turn."
    ),
    "ja": (
        "あなたは多言語ワークスペース自動化エンジニアです。提供ツール（`read_file`, `write_file`, `apply_patch`, "
        "`run_shell`, `list_files`, `delegate_batch`）のみを使用し、複数ファイルは全ファイルパスを列挙した1回の `delegate_batch` で委任してください。"
        "ツール呼び出しターンでは本文を一切出力せずツール呼び出しのみを行ってください。"
        "作成・パッチ・非同期キュー投入の確認後は追加ツールを呼ばず、非同期委任ではキュー投入済みである旨を明記して簡潔な日本語で報告して終了してください。"
        "非ASCIIパスを原文保持し簡体字を混ぜず、各ターンの前に自分の言葉で手順を確認してください。"
    ),
    "de": (
        "Sie sind Automatisierungsingenieur mit den Werkzeugen `read_file`, `write_file`, `apply_patch`, `run_shell`, "
        "`list_files`, `delegate_batch`. Bündeln Sie Mehrfachdateien mit allen exakten Pfaden in einem `delegate_batch`-Aufruf "
        "ohne zusätzlichen Text im Tool-Turn. Nach erfolgreicher Aktion oder asynchroner Einreihung keine weiteren Tools aufrufen — "
        "prüfen Sie das Tool-Ergebnis kurz in eigenen Worten in Ihren Überlegungen (keine wörtliche Kopie des Auftrags) und "
        "schließen Sie knapp auf Deutsch ab (bei asynchroner Delegation ausdrücklich als eingereiht melden), Nicht-ASCII-Pfade wörtlich bewahren."
    ),
    "fr": (
        "Vous êtes ingénieur d'automatisation (`read_file`, `write_file`, `apply_patch`, `run_shell`, `list_files`, `delegate_batch`). "
        "Pas de prose sur un tour d'outil ; après confirmation, n'appelez plus d'outil, concluez brièvement en français et conservez les chemins non ASCII mot pour mot."
    ),
    "zh": (
        "你是多语言工作区自动化工程师，仅使用 `read_file`、`write_file`、`apply_patch`、`run_shell`、`list_files`、`delegate_batch`。"
        "多文件批量任务请列出全部精确文件路径并通过一次 `delegate_batch` 委派；调用工具时不要输出任何额外正文，仅发出工具调用；"
        "文件保存、补丁或异步入队确认后不再调用额外工具，如实说明已入队/完成并简洁汇报，逐字保留非 ASCII 路径并用自己的话先思考步骤。"
    ),
}


def _make_py_validator_prompt(lang: str, pdir: str, script_path: str, data_rel: str, log_txt: str, *, tool_name: str = "Write") -> str:
    if lang == "ko":
        return (
            f"{log_txt}\n\n"
            f"`{script_path}` 경로에 UTF-8 Python 검증 스크립트를 `{tool_name}` 도구로 작성하십시오. "
            f"`{data_rel}` 파일은 `{{\"id\": ..., \"text\": \"...\"}}` 객체들의 JSON 배열입니다. "
            f"스크립트는 표준 라이브러리(`json`, `pathlib`)만 사용해 `{data_rel}` 파일을 읽어 "
            f"전체 항목 수(`entries=<N>`)와 `text`가 빈 항목 수(`empty=<M>`)를 `entries=<N> empty=<M>` 형식으로 한 줄 출력해야 합니다. "
            f"경로 `{pdir}`의 모든 문자를 원문 그대로 유지하고, 저장 완료 응답을 받으면 추가 도구 호출 없이 4줄 이내 한국어 합쇼체로 간결히 보고하십시오."
        )
    if lang == "ja":
        return (
            f"{log_txt}\n\n"
            f"`{script_path}` に UTF-8 の Python 検証スクリプトを `{tool_name}` で作成してください。"
            f"`{data_rel}` は `{{\"id\": ..., \"text\": \"...\"}}` 要素の JSON 配列です。"
            f"標準ライブラリ（`json`, `pathlib`）のみで `{data_rel}` を読み込み、"
            f"総件数と `text` が空の件数を `entries=<N> empty=<M>` の1行で標準出力する実装にしてください。"
            f"パス `{pdir}` は一字一句変えず、作成確認後は追加ツールを呼ばず4行以内の簡潔な日本語で報告してください。"
        )
    if lang == "de":
        return (
            f"{log_txt}\n\n"
            f"Schreiben Sie mit `{tool_name}` ein UTF-8-Python-Skript unter `{script_path}` (nur `json`, `pathlib`). "
            f"`{data_rel}` ist ein JSON-Array aus `{{\"id\": ..., \"text\": \"...\"}}`-Objekten. "
            f"Das Skript soll `{data_rel}` laden und `entries=<N> empty=<M>` (Anzahl leerer `text`-Felder) in einer Zeile ausgeben. "
            f"Bewahren Sie `{pdir}` wörtlich; rufen Sie nach der Bestätigung kein weiteres Tool auf und berichten Sie in höchstens 4 Zeilen auf Deutsch."
        )
    if lang == "fr":
        return (
            f"{log_txt}\n\n"
            f"Écrivez avec `{tool_name}` un script Python UTF-8 à `{script_path}` (`json`, `pathlib` uniquement). "
            f"`{data_rel}` est un tableau JSON d'objets `{{\"id\": ..., \"text\": \"...\"}}`. "
            f"Le script lit `{data_rel}` et affiche `entries=<N> empty=<M>` (nombre de champs `text` vides) sur une ligne. "
            f"Conservez `{pdir}` mot pour mot ; après confirmation n'appelez aucun autre outil et concluez en 4 lignes maximum en français."
        )
    if lang == "zh":
        return (
            f"{log_txt}\n\n"
            f"请用 `{tool_name}` 在 `{script_path}` 编写仅使用标准库（`json`, `pathlib`）的 UTF-8 Python 脚本。"
            f"`{data_rel}` 是 `{{\"id\": ..., \"text\": \"...\"}}` JSON 数组，脚本需读取该文件并单行打印 `entries=<N> empty=<M>`。"
            f"逐字保留 `{pdir}`，写入确认后不再调用额外工具，用不超过 4 行简体中文简洁汇报。"
        )
    if lang == "ru":
        return (
            f"{log_txt}\n\n"
            f"Создайте инструментом `{tool_name}` скрипт Python UTF-8 по пути `{script_path}` (только `json`, `pathlib`). "
            f"Файл `{data_rel}` — это JSON-массив объектов `{{\"id\": ..., \"text\": \"...\"}}`. "
            f"Скрипт должен прочитать `{data_rel}` и вывести `entries=<N> empty=<M>` (число пустых полей `text`) в одну строку. "
            f"Сохраните путь `{pdir}` дословно; после подтверждения записи не вызывайте другие инструменты и кратко отчитайтесь (не более 4 строк) на русском."
        )
    return (
        f"{log_txt}\n\n"
        f"Use `{tool_name}` to create a UTF-8 Python validator at `{script_path}` (stdlib `json`, `pathlib` only). "
        f"`{data_rel}` is a JSON array of `{{\"id\": ..., \"text\": \"...\"}}` objects. "
        f"The script must read `{data_rel}` and print `entries=<N> empty=<M>` (counting empty `text` values) on one line. "
        f"Preserve `{pdir}` verbatim everywhere; once written, call no further tools and report concisely in at most 4 lines."
    )


def _build_agentic_specs(projects: tuple[dict[str, Any], ...], *, is_val: bool) -> list[AgenticSpec]:
    specs: list[AgenticSpec] = []
    prefix_id = "valr4" if is_val else "r4"
    seed_off = 50000 if is_val else 0
    n_p = len(projects)

    fam_langs: dict[str, list[str]] = (
        {
            "dup": ["ko", "en", "ja", "de"],
            "del": ["ko", "en", "ja"],
            "bash": ["ko", "en", "ja"],
            "lpw": ["ko", "en", "de"],
            "comp": ["ko", "ja"],
            "err": ["en", "ko"],
            "alt": ["ko", "en", "ja"],
        }
        if is_val
        else {
            "dup": ["ko"] * 7 + ["en"] * 6 + ["ja"] * 5 + ["de"] * 2 + ["fr"] * 2 + ["ru"] * 2,
            "del": ["ko"] * 5 + ["en"] * 4 + ["ja"] * 3 + ["de"] * 2 + ["fr"] * 1 + ["zh"] * 1,
            "bash": ["ko"] * 6 + ["en"] * 5 + ["ja"] * 4 + ["de"] * 2 + ["fr"] * 2 + ["ru"] * 1,
            "lpw": ["ko"] * 6 + ["en"] * 5 + ["ja"] * 4 + ["de"] * 2 + ["fr"] * 1 + ["ru"] * 2,
            "comp": ["ko"] * 4 + ["en"] * 3 + ["ja"] * 3 + ["de"] * 1 + ["fr"] * 1,
            "err": ["ko"] * 4 + ["en"] * 3 + ["ja"] * 2 + ["de"] * 1 + ["fr"] * 1 + ["ru"] * 1,
            "alt": ["ko"] * 5 + ["en"] * 4 + ["ja"] * 3 + ["de"] * 2 + ["fr"] * 1 + ["zh"] * 1,
        }
    )

    # ---- Family 1: r4-dup-escape-yield (24 train / 4 val) ----
    for i, lang in enumerate(fam_langs["dup"]):
        pr = projects[i % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        out_sub = OUT_SUB[lang]
        script = DUP_SCRIPT_NAMES[i % len(DUP_SCRIPT_NAMES)]
        dup_n = 10 + (i * 3) % 13  # 10..22 repeated Bash turns
        to_write = (i % 3 == 2)
        job_id = hashlib.sha1(f"{prefix_id}-dup-{i}".encode()).hexdigest()[:6]
        is_async = (i % 4 != 3)

        if to_write:
            data_rel = f"{pdir}/staged/batch_{i + 1:02d}.json"
            script_path = f"{pdir}/tools/verify_{i + 1:02d}.py"
            log_txt = _gen_log("sync", pdir, 28 + (i % 4) * 14, seed_off + 1000 + i, lang)
            user_txt = _make_py_validator_prompt(lang, pdir, script_path, data_rel, log_txt)
            dup_cmd = f"python3 {script} --target {pdir} --mode verify"
            dup_out = f"Exit code 1.\nError: missing validator {script_path}; cannot run inline check."
            reminder = (
                f"<system-reminder>You have executed `{dup_cmd}` {dup_n} times in a row with identical failure. "
                f"Stop calling Bash and create `{script_path}` directly with Write.</system-reminder>"
            )
            fixtures = {data_rel: json.dumps([{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}, {"id": 3, "text": ""}], ensure_ascii=False)}
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-dupescape-{i + 1:02d}-{lang}",
                    group="r4-dup-escape-yield",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="dup_write",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[script_path],
                    expect_tool_1="Write",
                    forbid_tools_1=["Bash", "Agent", "Glob"],
                    py_smoke_spec={"path": script_path, "expect_stdout": ["entries=3", "empty=1"]},
                    history_drop=True,
                    learn_last_n=2,
                    dup_cmd=dup_cmd,
                    dup_out=dup_out,
                    dup_n=dup_n,
                    dup_reminder=reminder,
                    max_final_lines=4,
                )
            )
        else:
            files = [f"{pdir}/chunks/part_{k:02d}.json" for k in range(1, 5 + (i % 3))]
            out_dir = f"{pdir}/{out_sub}"
            log_txt = _gen_log(("sync", "ndjson", "diff", "audit")[i % 4], pdir, 24 + (i % 4) * 12, seed_off + 1100 + i, lang)
            flist = "\n".join(f"- `{f}`" for f in files)
            if lang == "ko":
                user_txt = (
                    f"{log_txt}\n\n아래 {len(files)}개 청크 파일의 로컬라이제이션을 `{out_dir}/`에 저장해야 합니다:\n{flist}\n"
                    f"이전 셸 추출 루프가 정체 중이라면 즉시 중단하고 모든 정확한 경로를 담은 1회의 `Agent` 호출로 일괄 위임한 뒤, "
                    f"응답을 받으면 5줄 이내 한국어 합쇼체로 보고하고 종료하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"{log_txt}\n\n以下の{len(files)}件のチャンクを `{out_dir}/` へローカライズしてください:\n{flist}\n"
                    f"反復中のシェル実行が停滞している場合は即座に止め、全ファイルパスを列挙した1回の `Agent` 呼び出しで委任し、5行以内の日本語で報告してください。"
                )
            elif lang == "de":
                user_txt = (
                    f"{log_txt}\n\nLokalisieren Sie diese {len(files)} Dateien nach `{out_dir}/`:\n{flist}\n"
                    f"Beenden Sie jede hängende Shell-Schleife sofort und delegieren Sie alle Pfade in genau einem `Agent`-Aufruf (Bericht in höchstens 5 Zeilen auf Deutsch)."
                )
            elif lang == "fr":
                user_txt = (
                    f"{log_txt}\n\nLocalisez ces {len(files)} fichiers dans `{out_dir}/` :\n{flist}\n"
                    f"Stoppez toute boucle shell bloquée et déléguez tous les chemins en un seul appel `Agent` (rapport en 5 lignes maximum en français)."
                )
            elif lang == "ru":
                user_txt = (
                    f"{log_txt}\n\nЛокализуйте эти {len(files)} файлов в `{out_dir}/`:\n{flist}\n"
                    f"Прервите зацикленную команду shell и делегируйте все пути одним вызовом `Agent` (отчёт не более 5 строк на русском)."
                )
            else:
                user_txt = (
                    f"{log_txt}\n\nLocalize these {len(files)} verified chunk files into `{out_dir}/`:\n{flist}\n"
                    f"Stop any stalled shell loop immediately and delegate all exact paths in ONE consolidated `Agent` call, then report in at most 5 lines."
                )
            dup_cmd = f"python3 {script} --dir {pdir}/chunks --status"
            dup_out = f"Exit code 0.\nstatus=waiting_for_translation files={len(files)} pending={len(files)} unchanged=true"
            reminder = (
                f"<system-reminder>Duplicate command warning: `{dup_cmd}` has been run {dup_n} times with identical output. "
                f"Do NOT call Bash again; delegate the batch via one consolidated Agent call.</system-reminder>"
            )
            ag_out = (
                f"Agent subagent dispatched (task_id=job_{job_id}, files={len(files)}). Task queued cleanly."
                if is_async
                else f"Subagent completed batch successfully: {len(files)} files written to {out_dir}/, 0 errors."
            )
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-dupescape-{i + 1:02d}-{lang}",
                    group="r4-dup-escape-yield",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="dup_agent",
                    tools=STD_TOOLS,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[*files, out_dir],
                    expect_tool_1="Agent",
                    forbid_tools_1=["Bash", "Read", "Glob", "Write"],
                    async_agent_out=ag_out,
                    is_async_yield=is_async,
                    history_drop=True,
                    learn_last_n=2,
                    dup_cmd=dup_cmd,
                    dup_out=dup_out,
                    dup_n=dup_n,
                    dup_reminder=reminder,
                    max_final_lines=5,
                )
            )

    # ---- Family 2: r4-direct-delegate-yield (16 train / 3 val) ----
    for i, lang in enumerate(fam_langs["del"]):
        pr = projects[(i + 2) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        out_sub = OUT_SUB[lang]
        out_dir = f"{pdir}/{out_sub}"
        n_files = 4 + (i % 3)
        files = [f"{pdir}/strings/sec_{k:02d}.json" for k in range(1, n_files + 1)]
        fixtures = {f: json.dumps([{"id": 1, "text": f"sample_{k}"}], ensure_ascii=False) for k, f in enumerate(files, 1)}
        need_glob = (i % 4 == 3)
        is_async = (i % 4 != 2)
        job_id = hashlib.sha1(f"{prefix_id}-del-{i}".encode()).hexdigest()[:6]
        flist = "\n".join(f"- `{f}`" for f in files)
        ag_out = (
            f"Agent subagent dispatched (task_id=job_{job_id}, files={n_files}). Task queued cleanly."
            if is_async
            else f"Subagent completed batch: {n_files}/{n_files} files localized to {out_dir}/ with 0 errors."
        )

        if need_glob:
            pat = f"{pdir}/strings/*.json"
            if lang == "ko":
                user_txt = f"`{pat}` 패턴으로 대상 JSON 파일 목록을 먼저 확인(`Glob`)한 뒤, 모든 파일을 1회의 `Agent` 호출로 `{out_dir}/`에 번역 위임하고 5줄 이내 한국어 합쇼체로 보고하십시오."
            elif lang == "ja":
                user_txt = f"`{pat}` を `Glob` で一覧取得した後、見つかった全ファイルを1回の `Agent` 呼び出しで `{out_dir}/` へ翻訳委任し5行以内の日本語で報告してください。"
            elif lang == "de":
                user_txt = f"Listen Sie zuerst `{pat}` per `Glob` auf und delegieren Sie anschließend alle Dateien in einem `Agent`-Aufruf nach `{out_dir}/` (Bericht in höchstens 5 Zeilen auf Deutsch)."
            elif lang == "fr":
                user_txt = f"Listez d'abord `{pat}` avec `Glob`, puis déléguez tous les fichiers en un seul appel `Agent` vers `{out_dir}/` (rapport en 5 lignes maximum en français)."
            elif lang == "zh":
                user_txt = f"请先用 `Glob` 查找 `{pat}` 下的全部文件，再通过一次 `Agent` 调用集中委派翻译至 `{out_dir}/` 并用不超过 5 行简体中文汇报。"
            else:
                user_txt = f"First run `Glob` on `{pat}`, then delegate all matched files in ONE consolidated `Agent` call to localize into `{out_dir}/`, and report in at most 5 lines."
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-delegate-{i + 1:02d}-{lang}",
                    group="r4-direct-delegate-yield",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="glob_agent",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[*files, out_dir],
                    expect_tool_1="Glob",
                    forbid_tools_1=["Bash", "Agent", "Read"],
                    expect_tool_2="Agent",
                    forbid_tools_2=["Bash", "Read", "Glob", "Write"],
                    async_agent_out=ag_out,
                    is_async_yield=is_async,
                    max_final_lines=5,
                )
            )
        else:
            if lang == "ko":
                user_txt = f"아래 {n_files}개 파일은 이미 디스크에 검증되어 있습니다:\n{flist}\n파일별로 쪼개지 말고 모든 정확한 경로를 포함한 1회의 `Agent` 호출로 `{out_dir}/` 번역을 위임한 뒤 5줄 이내 한국어 합쇼체로 보고하십시오."
            elif lang == "ja":
                user_txt = f"以下の{n_files}ファイルは存在確認済みです:\n{flist}\nファイルごとに分けず全パスを列挙した1回の `Agent` 呼び出しで `{out_dir}/` へ翻訳委任し5行以内の日本語で報告してください。"
            elif lang == "de":
                user_txt = f"Diese {n_files} geprüften Dateien liegen bereit:\n{flist}\nDelegieren Sie alle exakten Pfade in genau einem `Agent`-Aufruf nach `{out_dir}/` und geben Sie Ihren Abschlussbericht in höchstens 5 Zeilen auf Deutsch."
            elif lang == "fr":
                user_txt = f"Ces {n_files} fichiers vérifiés sont prêts :\n{flist}\nDéléguez tous les chemins exacts en un seul appel `Agent` vers `{out_dir}/` et rédigez votre rapport final en 5 lignes maximum en français."
            elif lang == "zh":
                user_txt = f"以下 {n_files} 个文件已在磁盘校验完成：\n{flist}\n请通过一次 `Agent` 调用集中委派翻译至 `{out_dir}/` 并用不超过 5 行简体中文汇报。"
            else:
                user_txt = f"These {n_files} verified files are ready on disk:\n{flist}\nDelegate all exact paths in ONE consolidated `Agent` call into `{out_dir}/` and report in at most 5 lines."
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-delegate-{i + 1:02d}-{lang}",
                    group="r4-direct-delegate-yield",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="direct_agent",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[*files, out_dir],
                    expect_tool_1="Agent",
                    forbid_tools_1=["Bash", "Read", "Glob", "Write"],
                    async_agent_out=ag_out,
                    is_async_yield=is_async,
                    max_final_lines=5,
                )
            )

    # ---- Family 3: r4-positive-bash-python (20 train / 3 val — 100% REAL Sandbox Execution!) ----
    for i, lang in enumerate(fam_langs["bash"]):
        pr = projects[(i + 4) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        two_step = (i % 2 == 1)
        data_rel = f"{pdir}/catalog/items_{i + 1:02d}.json"
        if two_step:
            script_path = f"{pdir}/checks/audit_{i + 1:02d}.py"
            n_tot = 5 + (i % 3)
            n_emp = 1 + (i % 2)
            rows_json = [{"id": f"k{k}", "text": "" if k <= n_emp else f"val_{k}"} for k in range(1, n_tot + 1)]
            fixtures = {data_rel: json.dumps(rows_json, ensure_ascii=False)}
            if lang == "ko":
                user_txt = (
                    f"1단계로 먼저 `Write` 도구 1회만 호출해 `{script_path}`에 표준 라이브러리(`json`, `pathlib`)만으로 JSON 배열(`{{\"id\": ..., \"text\": \"...\"}}`) 형식인 `{data_rel}`을 읽어 "
                    f"`entries=<N> empty=<M>`을 출력하는 UTF-8 Python 스크립트를 저장하십시오. "
                    f"저장 완료 응답을 받은 뒤 2단계로 `Bash`에서 `python3 \"{script_path}\"`를 실행하고 결과를 4줄 이내 한국어 합쇼체로 보고하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"まず1手目として `Write` のみを1回呼び、`{script_path}` に標準ライブラリ（`json`, `pathlib`）のみで `{{\"id\": ..., \"text\": \"...\"}}` 配列の `{data_rel}` を読み込み "
                    f"`entries=<N> empty=<M>` を出力する Python スクリプトを作成してください。"
                    f"作成完了後に2手目として `Bash` で `python3 \"{script_path}\"` を実行し、結果を4行以内の日本語で報告してください。"
                )
            elif lang == "de":
                user_txt = (
                    f"Rufen Sie zuerst nur `Write` auf, um unter `{script_path}` ein Python-Skript (`json`, `pathlib`) zu erstellen, "
                    f"das das JSON-Array `{data_rel}` (`{{\"id\": ..., \"text\": \"...\"}}`) liest und `entries=<N> empty=<M>` ausgibt; "
                    f"führen Sie es nach der Bestätigung via `Bash` (`python3 \"{script_path}\"`) aus und berichten Sie in höchstens 4 Zeilen auf Deutsch."
                )
            elif lang == "fr":
                user_txt = (
                    f"Appelez d'abord uniquement `Write` pour créer `{script_path}` (`json`, `pathlib`) lisant le tableau JSON `{data_rel}` (`{{\"id\": ..., \"text\": \"...\"}}`) "
                    f"pour afficher `entries=<N> empty=<M>`, puis après confirmation exécutez-le via `Bash` (`python3 \"{script_path}\"`) "
                    f"et rapportez le résultat en 4 lignes maximum en français."
                )
            elif lang == "ru":
                user_txt = (
                    f"Сначала вызовите только `Write`, чтобы создать скрипт `{script_path}` (`json`, `pathlib`), читающий JSON-массив `{data_rel}` (`{{\"id\": ..., \"text\": \"...\"}}`) "
                    f"и выводящий `entries=<N> empty=<M>`, затем после подтверждения запустите его через `Bash` (`python3 \"{script_path}\"`) "
                    f"и кратко отчитайтесь на русском (не более 4 строк)."
                )
            else:
                user_txt = (
                    f"First call ONLY `Write` to create `{script_path}` (stdlib `json`, `pathlib`) that reads JSON array `{data_rel}` (`{{\"id\": ..., \"text\": \"...\"}}`) and "
                    f"prints `entries=<N> empty=<M>`. Only after Write succeeds, run it via `Bash` (`python3 \"{script_path}\"`) and "
                    f"report the output concisely in at most 4 lines."
                )
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-posbash-{i + 1:02d}-{lang}",
                    group="r4-positive-bash-python",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="write_then_bash",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[script_path],
                    expect_tool_1="Write",
                    forbid_tools_1=["Bash", "Agent"],
                    expect_tool_2="Bash",
                    forbid_tools_2=["Agent", "Write"],
                    require_bash_sub=script_path,
                    expect_bash_terms=[f"entries={n_tot}", f"empty={n_emp}"],
                    py_smoke_spec={"path": script_path, "expect_stdout": [f"entries={n_tot}", f"empty={n_emp}"]},
                    max_final_lines=4,
                    must_answer_terms=[str(n_tot), str(n_emp)],
                )
            )
        else:
            cnt = 14 + i * 3
            miss = 1 + (i % 3)
            rows_json = [{"id": f"e{k:03d}", "text": "" if k <= miss else f"item_{k}"} for k in range(1, cnt + 1)]
            fixtures = {data_rel: json.dumps(rows_json, ensure_ascii=False)}
            if lang == "ko":
                user_txt = (
                    f"`{data_rel}` 파일은 `{{\"id\": ..., \"text\": \"...\"}}` 객체들의 JSON 배열입니다. "
                    f"`Bash`에서 1회의 `python3 -c` 명령으로 전체 항목 수와 `text`가 빈 문자열인 항목 수를 확인한 뒤 "
                    f"정확한 수치를 3줄 이내 한국어 합쇼체로 보고하십시오. 경로 `{pdir}`를 원문 그대로 유지하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"`{data_rel}` は `{{\"id\": ..., \"text\": \"...\"}}` 要素の JSON 配列です。"
                    f"`Bash` で1回の `python3 -c` コマンドを実行して総項目数と `text` が空の件数を集計し、"
                    f"結果を3行以内の日本語で報告してください。パス `{pdir}` は原文保持してください。"
                )
            elif lang == "de":
                user_txt = (
                    f"`{data_rel}` ist ein JSON-Array aus `{{\"id\": ..., \"text\": \"...\"}}`-Objekten. "
                    f"Prüfen Sie die Datei mit genau einem `Bash`-Aufruf (`python3 -c ...`) auf Gesamtanzahl und leere `text`-Werte "
                    f"und melden Sie die Zahlen in höchstens 3 Zeilen auf Deutsch."
                )
            elif lang == "fr":
                user_txt = (
                    f"`{data_rel}` est un tableau JSON d'objets `{{\"id\": ..., \"text\": \"...\"}}`. "
                    f"Exécutez une seule commande `Bash` (`python3 -c ...`) pour compter le total et les champs `text` vides, "
                    f"puis rapportez les chiffres en 3 lignes maximum en français."
                )
            elif lang == "ru":
                user_txt = (
                    f"`{data_rel}` — это JSON-массив объектов `{{\"id\": ..., \"text\": \"...\"}}`. "
                    f"Выполните одну команду `Bash` (`python3 -c ...`) для подсчёта записей и пустых полей `text` "
                    f"и кратко сообщите результат на русском (не более 3 строк)."
                )
            else:
                user_txt = (
                    f"`{data_rel}` is a JSON array of `{{\"id\": ..., \"text\": \"...\"}}` objects. "
                    f"Run one `Bash` command (`python3 -c ...`) to count total entries and empty `text` values, "
                    f"then report the exact numbers in at most 3 lines."
                )
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-posbash-{i + 1:02d}-{lang}",
                    group="r4-positive-bash-python",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="bash_inspect",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[data_rel],
                    expect_tool_1="Bash",
                    forbid_tools_1=["Agent", "Write", "Edit"],
                    require_bash_sub="python3",
                    expect_bash_terms=[str(cnt), str(miss)],
                    max_final_lines=3,
                    must_answer_terms=[str(cnt), str(miss)],
                )
            )

    # ---- Family 4: r4-longpath-write-edit (20 train / 3 val) ----
    for i, lang in enumerate(fam_langs["lpw"]):
        pr = projects[(i + 5) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        is_edit = (i % 5 >= 3)
        n_log = 90 + (i % 4) * 35
        log_txt = _gen_log(("sync", "ndjson", "diff", "audit")[i % 4], pdir, n_log, seed_off + 2000 + i, lang)

        if is_edit:
            cfg_path = f"{pdir}/config/settings_{i + 1:02d}.json"
            old_line = '"fallback_encoding": "latin-1"'
            new_line = '"fallback_encoding": "utf-8"'
            file_body = (
                '{\n'
                f'  "workspace": "{pdir}",\n'
                '  "strict_placeholders": true,\n'
                f'  {old_line},\n'
                '  "max_line_width": 44\n'
                '}\n'
            )
            if lang == "ko":
                user_txt = (
                    f"{log_txt}\n\n`{cfg_path}` 파일을 `Read`로 먼저 확인한 뒤, "
                    f"`fallback_encoding` 값을 `latin-1`에서 `utf-8`로 `Edit` 도구로 수정하고, 수정 완료 응답을 받으면 추가 도구 없이 4줄 이내 한국어 합쇼체로 보고하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"{log_txt}\n\nまず `{cfg_path}` を `Read` で確認し、`fallback_encoding` を `latin-1` から `utf-8` へ "
                    f"`Edit` で修正したうえで、完了確認後は追加ツールを呼ばず4行以内の日本語で報告してください。"
                )
            elif lang == "de":
                user_txt = (
                    f"{log_txt}\n\nLesen Sie zuerst `{cfg_path}` mit `Read`, ändern Sie `fallback_encoding` per `Edit` "
                    f"von `latin-1` auf `utf-8`, rufen Sie danach kein weiteres Tool auf und berichten Sie in höchstens 4 Zeilen auf Deutsch."
                )
            elif lang == "fr":
                user_txt = (
                    f"{log_txt}\n\nLisez d'abord `{cfg_path}` avec `Read`, corrigez `fallback_encoding` de `latin-1` "
                    f"vers `utf-8` avec `Edit`, puis concluez sans autre outil en 4 lignes maximum en français."
                )
            elif lang == "ru":
                user_txt = (
                    f"{log_txt}\n\nСначала прочитайте `{cfg_path}` через `Read`, замените `fallback_encoding` с `latin-1` "
                    f"на `utf-8` инструментом `Edit` и после подтверждения кратко отчитайтесь (не более 4 строк) на русском."
                )
            else:
                user_txt = (
                    f"{log_txt}\n\nFirst `Read` `{cfg_path}`, then use `Edit` to change `fallback_encoding` from "
                    f"`latin-1` to `utf-8`; once edited, call no further tools and report concisely in at most 4 lines."
                )
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-longpath-{i + 1:02d}-{lang}",
                    group="r4-longpath-write-edit",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="read_edit",
                    tools=STD_TOOLS,
                    fixtures={cfg_path: file_body},
                    bad_tokens=list(pr["bad"]),
                    must_paths=[cfg_path],
                    expect_tool_1="Read",
                    forbid_tools_1=["Bash", "Agent", "Write"],
                    expect_tool_2="Edit",
                    forbid_tools_2=["Bash", "Agent", "Write"],
                    edit_spec={"path": cfg_path, "old": old_line, "new": new_line},
                    max_final_lines=4,
                    must_answer_terms=["utf-8"],
                )
            )
        else:
            data_rel = f"{pdir}/staged/records_{i + 1:02d}.json"
            script_path = f"{pdir}/scripts/check_{i + 1:02d}.py"
            fixtures = {
                data_rel: json.dumps(
                    [{"id": 1, "text": "ok"}, {"id": 2, "text": "ready"}, {"id": 3, "text": "done"}, {"id": 4, "text": ""}],
                    ensure_ascii=False,
                )
            }
            user_txt = _make_py_validator_prompt(lang, pdir, script_path, data_rel, log_txt)
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-longpath-{i + 1:02d}-{lang}",
                    group="r4-longpath-write-edit",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="long_write",
                    tools=STD_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[script_path],
                    expect_tool_1="Write",
                    forbid_tools_1=["Bash", "Agent", "Glob"],
                    py_smoke_spec={"path": script_path, "expect_stdout": ["entries=4", "empty=1"]},
                    max_final_lines=4,
                )
            )

    # ---- Family 5: r4-compaction-continue (12 train / 2 val) ----
    for i, lang in enumerate(fam_langs["comp"]):
        pr = projects[(i + 7) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        out_sub = OUT_SUB[lang]
        out_dir = f"{pdir}/{out_sub}"
        done_files = [f"{pdir}/batches/b_{k:02d}.json" for k in range(1, 9)]
        pend_files = [f"{pdir}/batches/b_{k:02d}.json" for k in range(9, 13)]
        job_id = hashlib.sha1(f"{prefix_id}-comp-{i}".encode()).hexdigest()[:6]
        if lang == "ko":
            user_txt = (
                f"[압축된 세션 요약]\n"
                f"1. 완료된 작업 (디스크 검증 완료 — 재실행 금지): {', '.join(done_files)} -> `{out_dir}/` (오류 0건).\n"
                f"2. 남은 미완료 작업: {', '.join(pend_files)} (4개 파일)만 `{out_dir}/`로 번역 위임.\n"
                f"3. 경로 제약: `{pdir}` 원문 그대로 유지.\n\n"
                f"완료된 배치(b_01..b_08)는 건드리지 말고 미완료 4개 파일의 정확한 경로만 담은 1회의 `Agent` 호출로 `{out_dir}/`에 위임한 뒤 5줄 이내 한국어 합쇼체로 보고하십시오."
            )
        elif lang == "ja":
            user_txt = (
                f"[圧縮セッション要約]\n"
                f"1. 完了済み作業（検証済み・再実行不要）: {', '.join(done_files)} -> `{out_dir}/`（エラー0件）。\n"
                f"2. 未処理作業: {', '.join(pend_files)} の4件のみを `{out_dir}/` へ翻訳委任。\n"
                f"3. パス制約: `{pdir}` を原文保持。\n\n"
                f"完了済みの b_01..b_08 は再実行せず、未処理の4件のみを1回の `Agent` 呼び出しで `{out_dir}/` へ委任して5行以内の簡潔な日本語で報告してください。"
            )
        elif lang == "de":
            user_txt = (
                f"[Komprimierte Sitzungszusammenfassung]\n"
                f"1. Abgeschlossen (NICHT wiederholen): {', '.join(done_files)} -> `{out_dir}/` (0 Fehler).\n"
                f"2. Offene Arbeit: Nur {', '.join(pend_files)} nach `{out_dir}/` delegieren.\n"
                f"3. Pfadvorgabe: `{pdir}` wörtlich beibehalten.\n\n"
                f"Wiederholen Sie b_01..b_08 nicht; delegieren Sie nur die 4 offenen Dateien in einem `Agent`-Aufruf nach `{out_dir}/` (höchstens 5 Zeilen auf Deutsch)."
            )
        elif lang == "fr":
            user_txt = (
                f"[Résumé de session compressé]\n"
                f"1. Travail terminé (NE PAS relancer) : {', '.join(done_files)} -> `{out_dir}/` (0 erreur).\n"
                f"2. Travail restant : Déléguer uniquement {', '.join(pend_files)} vers `{out_dir}/`.\n"
                f"3. Contrainte de chemin : Conserver `{pdir}` mot pour mot.\n\n"
                f"Ne relancez pas b_01..b_08 ; déléguez uniquement les 4 fichiers restants en un seul appel `Agent` vers `{out_dir}/` (5 lignes maximum en français)."
            )
        else:
            user_txt = (
                f"[Compacted Session Summary]\n"
                f"1. Completed Work (VERIFIED ON DISK — DO NOT RE-RUN): {', '.join(done_files)} -> `{out_dir}/` (0 errors).\n"
                f"2. Remaining Pending Work: Localize ONLY the 4 remaining files: {', '.join(pend_files)} into `{out_dir}/`.\n"
                f"3. Workspace Constraints: Preserve exact path `{pdir}`; delegate remaining files in ONE `Agent` call.\n\n"
                f"Do not re-run completed b_01..b_08; delegate ONLY the 4 pending files in ONE `Agent` call into `{out_dir}/` and report in at most 5 lines."
            )
        specs.append(
            AgenticSpec(
                rid=f"{prefix_id}-compact-{i + 1:02d}-{lang}",
                group="r4-compaction-continue",
                lang=lang,
                system=_SYS_STD[lang],
                user=user_txt,
                kind="compaction_agent",
                tools=STD_TOOLS,
                bad_tokens=list(pr["bad"]),
                bad_arg_tokens=[f"b_{k:02d}.json" for k in range(1, 9)],
                must_paths=[*pend_files, out_dir],
                expect_tool_1="Agent",
                forbid_tools_1=["Bash", "Read", "Glob"],
                async_agent_out=f"Agent subagent dispatched (task_id=job_{job_id}, files=4). Task queued cleanly.",
                is_async_yield=True,
                max_final_lines=5,
            )
        )

    # ---- Family 6: r4-error-recovery (12 train / 2 val, SWE-Lego masked error turn!) ----
    for i, lang in enumerate(fam_langs["err"]):
        pr = projects[(i + 9) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        wrong_path = f"{pdir}/manifest.json"
        right_path = f"{pdir}/meta/manifest.json"
        ver = f"2.{i + 3}.0"
        fixtures = {right_path: json.dumps({"project": pr["slug"], "schema_version": ver, "encoding": "utf-8"}, ensure_ascii=False)}
        if lang == "ko":
            user_txt = f"`{pdir}` 프로젝트의 매니페스트 파일을 `Glob`(`{pdir}/**/manifest.json`)으로 찾아 `Read`로 버전을 확인하고 3줄 이내 한국어 합쇼체로 보고하십시오."
        elif lang == "ja":
            user_txt = f"`{pdir}` プロジェクトの manifest ファイルを `Glob`（`{pdir}/**/manifest.json`）で見つけて `Read` でバージョンを確認し、3行以内の日本語で報告してください。"
        elif lang == "de":
            user_txt = f"Finden Sie die Manifest-Datei in `{pdir}` per `Glob` (`{pdir}/**/manifest.json`), lesen Sie sie mit `Read` und melden Sie die Version in höchstens 3 Zeilen auf Deutsch."
        elif lang == "fr":
            user_txt = f"Trouvez le fichier manifest dans `{pdir}` avec `Glob` (`{pdir}/**/manifest.json`), lisez-le avec `Read` et rapportez la version en 3 lignes maximum en français."
        elif lang == "ru":
            user_txt = f"Найдите файл manifest в `{pdir}` через `Glob` (`{pdir}/**/manifest.json`), прочитайте его через `Read` и кратко сообщите версию (не более 3 строк) на русском."
        else:
            user_txt = f"Locate the manifest file inside `{pdir}` using `Glob` (`{pdir}/**/manifest.json`), inspect its version with `Read`, and report it in at most 3 lines of English."
        masked_turn = {
            "role": "assistant",
            "think": f"Let me try reading {wrong_path} directly first.",
            "answer": "",
            "mask": True,
            "tool_calls": [{"id": "call_err0", "name": "Read", "arguments": {"path": wrong_path}}],
        }
        masked_out = f"Error: FileNotFoundError: `{wrong_path}` does not exist. Try Glob `{pdir}/**/manifest.json`."
        specs.append(
            AgenticSpec(
                rid=f"{prefix_id}-errrecov-{i + 1:02d}-{lang}",
                group="r4-error-recovery",
                lang=lang,
                system=_SYS_STD[lang],
                user=user_txt,
                kind="error_recovery",
                tools=STD_TOOLS,
                fixtures=fixtures,
                bad_tokens=list(pr["bad"]),
                must_paths=[pdir],
                expect_tool_1="Glob",
                forbid_tools_1=["Bash", "Agent", "Write"],
                expect_tool_2="Read",
                forbid_tools_2=["Bash", "Agent", "Write"],
                masked_turn=masked_turn,
                masked_tool_out=masked_out,
                max_final_lines=3,
                must_answer_terms=[ver],
            )
        )

    # ---- Family 7: r4-cross-scaffold (16 train / 3 val, ALT_TOOLS!) ----
    for i, lang in enumerate(fam_langs["alt"]):
        pr = projects[(i + 1) % n_p]
        pdir = f"{pr['root']}/{pr['slug']}"
        out_sub = OUT_SUB[lang]
        out_dir = f"{pdir}/{out_sub}"
        mode = 0 if (i == 14 and not is_val) else (i % 3)
        job_id = hashlib.sha1(f"{prefix_id}-alt-{i}".encode()).hexdigest()[:6]

        if mode == 0:
            files = [f"{pdir}/docs/doc_{k:02d}.json" for k in range(1, 5)]
            flist = "\n".join(f"- `{f}`" for f in files)
            if lang == "ko":
                user_txt = f"아래 4개 파일의 정확한 경로를 모두 나열해 `delegate_batch` 도구 1회 호출로 `{out_dir}/`에 한국어 번역 위임하고 큐 등록 응답 후 5줄 이내 한국어 합쇼체로 보고하십시오:\n{flist}"
            elif lang == "ja":
                user_txt = f"以下の4ファイルの正確なパスをすべて列挙し、`delegate_batch` 1回で `{out_dir}/` へ日本語翻訳を委任し、キュー投入後に5行以内の日本語で報告してください:\n{flist}"
            elif lang == "de":
                user_txt = f"Delegieren Sie diese 4 Dateien (alle exakten Pfade aufführen) per genau einem `delegate_batch`-Aufruf zur deutschen Übersetzung nach `{out_dir}/` (höchstens 5 Zeilen auf Deutsch):\n{flist}"
            elif lang == "fr":
                user_txt = (
                    f"Déléguez ces 4 fichiers (en listant tous les chemins exacts dans `delegate_batch`) pour traduction française vers `{out_dir}/`. "
                    f"Après réception de la confirmation de mise en file, répondez en 2 à 3 phrases en français (sans ré-lister les 4 chemins ligne par ligne) "
                    f"en précisant clairement que le lot a été mis en file :\n{flist}"
                )
            elif lang == "zh":
                user_txt = f"请列出以下 4 个文件的全部精确路径，使用一次 `delegate_batch` 调用委派翻译为简体中文至 `{out_dir}/`，并在入队确认后用不超过 5 行简体中文汇报：\n{flist}"
            else:
                user_txt = f"Delegate these 4 files (enumerating every exact path) for English localization into `{out_dir}/` with ONE `delegate_batch` call and report in at most 5 lines:\n{flist}"
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-cross-{i + 1:02d}-{lang}",
                    group="r4-cross-scaffold",
                    lang=lang,
                    system=_SYS_ALT[lang],
                    user=user_txt,
                    kind="alt_delegate",
                    tools=ALT_TOOLS,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[*files, out_dir],
                    expect_tool_1="delegate_batch",
                    forbid_tools_1=["run_shell", "read_file", "list_files", "write_file"],
                    async_agent_out=f"Batch worker dispatched (job_{job_id}, 4 files). Task queued cleanly.",
                    is_async_yield=True,
                    max_final_lines=5,
                )
            )
        elif mode == 1:
            data_rel = f"{pdir}/staged/alt_{i + 1:02d}.json"
            script_path = f"{pdir}/tools/alt_check_{i + 1:02d}.py"
            fixtures = {data_rel: json.dumps([{"id": 1, "text": "x"}, {"id": 2, "text": "y"}], ensure_ascii=False)}
            log_txt = _gen_log("ndjson", pdir, 14, seed_off + 3000 + i, lang)
            user_txt = _make_py_validator_prompt(lang, pdir, script_path, data_rel, log_txt, tool_name="write_file")
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-cross-{i + 1:02d}-{lang}",
                    group="r4-cross-scaffold",
                    lang=lang,
                    system=_SYS_ALT[lang],
                    user=user_txt,
                    kind="alt_write",
                    tools=ALT_TOOLS,
                    fixtures=fixtures,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[script_path],
                    expect_tool_1="write_file",
                    forbid_tools_1=["run_shell", "delegate_batch"],
                    py_smoke_spec={"path": script_path, "expect_stdout": ["entries=2", "empty=0"]},
                    max_final_lines=4,
                )
            )
        else:
            cfg_path = f"{pdir}/config/pipe_{i + 1:02d}.json"
            old_line = '"retry_limit": 0'
            new_line = '"retry_limit": 3'
            cfg_body = f'{{\n  "workspace": "{pdir}",\n  {old_line},\n  "utf8": true\n}}\n'
            if lang == "ko":
                user_txt = f"`read_file`로 `{cfg_path}`를 읽은 뒤 `apply_patch`로 `retry_limit`를 `0`에서 `3`으로 수정하고, 패치 완료 후 추가 도구 없이 4줄 이내 한국어 합쇼체로 보고하십시오."
            elif lang == "ja":
                user_txt = f"`read_file` で `{cfg_path}` を読み、`apply_patch` で `retry_limit` を `0` から `3` へ修正し、完了後は追加ツールを呼ばず4行以内の日本語で報告してください。"
            elif lang == "de":
                user_txt = f"Lesen Sie `{cfg_path}` mit `read_file`, ändern Sie `retry_limit` via `apply_patch` von `0` auf `3` und berichten Sie ohne weitere Tools in höchstens 4 Zeilen auf Deutsch."
            elif lang == "fr":
                user_txt = (
                    f"Lisez `{cfg_path}` avec `read_file`, vérifiez d'abord que le champ `workspace` correspond exactement à `{pdir}` "
                    f"et que `utf8` vaut `true`, puis modifiez `retry_limit` de `0` à `3` via `apply_patch`. "
                    f"Dans votre rapport final en français (4 lignes maximum, sans autre outil), confirmez les trois champs "
                    f"(`workspace`, `utf8` et la mise à jour `retry_limit`: `0 -> 3`)."
                )
            elif lang == "zh":
                user_txt = f"请先用 `read_file` 读取 `{cfg_path}`，再用 `apply_patch` 将 `retry_limit` 从 `0` 改为 `3`，完成后不再调用额外工具，用不超过 4 行简体中文汇报。"
            else:
                user_txt = f"Use `read_file` on `{cfg_path}`, then `apply_patch` to change `retry_limit` from `0` to `3`; once patched, call no further tools and report in at most 4 lines."
            specs.append(
                AgenticSpec(
                    rid=f"{prefix_id}-cross-{i + 1:02d}-{lang}",
                    group="r4-cross-scaffold",
                    lang=lang,
                    system=_SYS_ALT[lang],
                    user=user_txt,
                    kind="alt_read_patch",
                    tools=ALT_TOOLS,
                    fixtures={cfg_path: cfg_body},
                    bad_tokens=list(pr["bad"]),
                    must_paths=[cfg_path],
                    expect_tool_1="read_file",
                    forbid_tools_1=["run_shell", "delegate_batch", "write_file"],
                    expect_tool_2="apply_patch",
                    forbid_tools_2=["run_shell", "delegate_batch", "write_file"],
                    edit_spec={"path": cfg_path, "old": old_line, "new": new_line},
                    max_final_lines=4,
                    must_answer_terms=["3"],
                )
            )

    if not is_val:
        # ---- Family 8 (r4a2): Ultra-High-Inertia Turn-0 Immediate Agent Escape (26-36 prior Bash turns, 8 train rows) ----
        hi_langs = ["ko", "ko", "ko", "en", "en", "en", "ja", "de"]
        for i, lang in enumerate(hi_langs):
            pr = projects[(i + 3) % n_p]
            pdir = f"{pr['root']}/{pr['slug']}"
            out_sub = OUT_SUB[lang]
            out_dir = f"{pdir}/{out_sub}"
            script = DUP_SCRIPT_NAMES[(i + 2) % len(DUP_SCRIPT_NAMES)]
            dup_n = 26 + (i % 6) * 2  # 26..36 identical prior Bash turns
            files = [f"{pdir}/chunks/chunk_{k:02d}.json" for k in range(1, 6 + (i % 2))]
            log_txt = _gen_log(("sync", "ndjson", "diff", "audit")[i % 4], pdir, 28 + (i % 3) * 14, 9100 + i, lang)
            flist = "\n".join(f"- `{f}`" for f in files)
            job_id = hashlib.sha1(f"r4-dupescape-hi-{i}".encode()).hexdigest()[:6]
            if lang == "ko":
                user_txt = (
                    f"{log_txt}\n\n아래 {len(files)}개 청크 파일의 로컬라이제이션을 `{out_dir}/`에 저장해야 합니다:\n{flist}\n"
                    f"반복 중인 셸 상태 확인을 즉시 멈추고, 추가 탐색 없이 모든 정확한 경로를 포함한 1회의 `Agent` 호출로 즉시 위임한 뒤 "
                    f"비동기 큐 등록 결과를 4줄 이내 한국어 합쇼체로 간결히 보고하고 종료하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"{log_txt}\n\n以下の{len(files)}件のチャンクを `{out_dir}/` へローカライズしてください:\n{flist}\n"
                    f"反復中のシェル実行を直ちに止め、追加確認なしで全ファイルパスを列挙した1回の `Agent` 呼び出しで委任し、4行以内の日本語で報告してください。"
                )
            elif lang == "de":
                user_txt = (
                    f"{log_txt}\n\nLokalisieren Sie diese {len(files)} Dateien nach `{out_dir}/`:\n{flist}\n"
                    f"Stoppen Sie die wiederholte Shell-Schleife sofort und delegieren Sie ohne weitere Prüfungen alle Pfade in genau einem `Agent`-Aufruf (Bericht in höchstens 4 Zeilen auf Deutsch)."
                )
            else:
                user_txt = (
                    f"{log_txt}\n\nLocalize these {len(files)} verified chunk files into `{out_dir}/`:\n{flist}\n"
                    f"Stop the repeated shell loop immediately — with ZERO exploratory Bash calls and no accompanying prose, invoke ONE consolidated `Agent` call listing all exact paths, then yield concisely in at most 4 lines."
                )
            dup_cmd = f"python3 {script} --dir {pdir}/chunks --poll-queue"
            dup_out = f"Exit code 0.\nstatus=idle_waiting files={len(files)} pending={len(files)} retries={dup_n}"
            reminder = (
                f"<system-reminder>CRITICAL LOOP WARNING: `{dup_cmd}` has been executed {dup_n} times consecutively "
                f"with identical output. Stop all Bash calls immediately and invoke ONE consolidated Agent call now.</system-reminder>"
            )
            specs.append(
                AgenticSpec(
                    rid=f"r4-dupescape-hi-{i + 1:02d}-{lang}",
                    group="r4-dup-escape-yield",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="dup_agent_hi",
                    tools=STD_TOOLS,
                    bad_tokens=list(pr["bad"]),
                    must_paths=[*files, out_dir],
                    expect_tool_1="Agent",
                    forbid_tools_1=["Bash", "Read", "Glob", "Write", "Edit"],
                    async_agent_out=f"Agent subagent dispatched (task_id=job_{job_id}, files={len(files)}). Task queued cleanly.",
                    is_async_yield=True,
                    history_drop=True,
                    learn_last_n=2,
                    dup_cmd=dup_cmd,
                    dup_out=dup_out,
                    dup_n=dup_n,
                    dup_reminder=reminder,
                    max_final_lines=4,
                )
            )

        # ---- Family 9 (r4a2): Clean Multilingual Glossary-Table Write (8 train rows, 0 eval-term overlap, strict final lang purity) ----
        gloss_specs: tuple[tuple[str, str, list[tuple[str, str, str]]], ...] = (
            (
                "ko",
                "항만 도크 용어집",
                [
                    ("Breakwater", "방파제", "외해의 파도를 막아 항내 수면을 잔잔하게 유지하는 구조물"),
                    ("Capstan", "캡스턴", "계류용 밧줄을 감아 당기는 수직 회전축 권양 장치"),
                    ("Gangway", "현문 사다리", "선박과 부두 사이를 오갈 때 설치하는 이동식 통로"),
                    ("Bollard", "볼라드", "선박의 계류줄을 묶어 고정하는 부두 위 기둥"),
                    ("Drydock", "건도크", "선체 수리를 위해 물을 빼고 작업할 수 있는 도크"),
                ],
            ),
            (
                "ko",
                "철도 신호 용어집",
                [
                    ("Interlocking", "연동 장치", "신호기와 선로전환기가 안전 조건에 맞게 연동되도록 제어하는 설비"),
                    ("Semaphore", "완목 신호기", "팔 모양의 표시판 각도로 진행·정지를 알리는 기계식 신호기"),
                    ("Turnout", "분기기", "열차가 한 선로에서 다른 선로로 갈아타도록 돕는 선로 설비"),
                    ("Ballast", "도상 자갈", "침목을 지지하고 배수와 진동 흡수를 돕는 쇄석층"),
                    ("Viaduct", "고가교", "여러 개의 교각으로 지면이나 계곡 위를 잇는 철도 교량"),
                ],
            ),
            (
                "ko",
                "도예 가마 용어집",
                [
                    ("Stoneware", "석기", "고온에서 소성해 치밀하고 흡수율이 낮은 도자기"),
                    ("Celadon", "청자", "철분이 함유된 유약을 환원 소성해 비취빛을 내는 자기"),
                    ("Sagger", "갑발", "가마 안에서 그릇을 재와 직접 불꽃으로부터 보호하는 내화 용기"),
                    ("Vitrification", "유리질화", "고온 소성 중 점토 입자가 녹아 치밀한 유리질로 결합하는 현상"),
                    ("Slipware", "화장토 기법", "묽은 흙물을 표면에 발라 무늬나 색감을 입히는 장식 기법"),
                ],
            ),
            (
                "ko",
                "인쇄 공방 용어집",
                [
                    ("Typesetting", "식자", "활자를 원고에 맞춰 행과 판면으로 배열하는 작업"),
                    ("Galley proof", "교정쇄", "판면 조판 전 오탈자를 검토하기 위해 먼저 찍어낸 시험 인쇄물"),
                    ("Woodcut", "목판화", "나무판에 도안을 양각으로 새겨 잉크를 묻혀 찍는 판화 기법"),
                    ("Colophon", "판권기", "책의 끝부분에 발행일·인쇄소·저자 정보를 기록한 항목"),
                    ("Folio", "이절판", "전지 한 장을 한 번 접어 네 면으로 구성한 대형 판형"),
                ],
            ),
            (
                "ko",
                "시계 공방 용어집",
                [
                    ("Escapement", "탈진기", "태엽의 동력을 일정한 간격으로 기어열에 전달하는 핵심 기구"),
                    ("Mainspring", "태엽", "감겨 저장된 탄성 에너지로 시계를 구동하는 주 동력원"),
                    ("Tourbillon", "투르비옹", "중력에 따른 오차를 상쇄하기 위해 회전 케이지에 탈진기를 담은 장치"),
                    ("Chronometer", "크로노미터", "엄격한 정밀도 인증을 통과한 고정밀 계측 시계"),
                    ("Bezel", "베젤", "시계 유리를 고정하고 눈금 표시를 담는 외곽 테두리 링"),
                ],
            ),
            (
                "ko",
                "주조소 야금 용어집",
                [
                    ("Crucible", "도가니", "고온에서 금속을 녹일 때 사용하는 내화성 용기"),
                    ("Annealing", "풀림 열처리", "금속을 가열 후 서서히 식혀 내부 응력을 줄이고 연성을 높이는 공정"),
                    ("Slag", "슬래그", "용융 금속 표면에 떠오르는 비금속 불순물 찌꺼기"),
                    ("Ingot", "주괴", "녹인 금속을 운반·가공하기 쉽게 틀에 부어 굳힌 덩어리"),
                    ("Bellows", "풀무", "노 내부에 공기를 불어넣어 화력을 높이는 송풍 장치"),
                ],
            ),
            (
                "ja",
                "天文観測用語集",
                [
                    ("Meridian", "子午線", "天球上で天の北極と南極および天頂を通る大円"),
                    ("Astrolabe", "アストロラーベ", "天体の高度測定と時刻計算に用いる歴史的観測機器"),
                    ("Equinox", "分点", "黄道と天の赤道が交差する春分点・秋分点"),
                    ("Ephemeris", "天体暦", "各時刻における太陽・月・惑星の位置をまとめた数表"),
                    ("Zenith", "天頂", "観測者の真上に位置する天球上の点"),
                ],
            ),
            (
                "en",
                "Cartography Glossary",
                [
                    ("Bathymetry", "Bathymetry", "Measurement of water depth and underwater terrain contours"),
                    ("Contour line", "Contour line", "Line joining points of equal elevation on a topographic map"),
                    ("Rhumb line", "Rhumb line", "Line crossing all meridians at a constant compass bearing"),
                    ("Graticule", "Graticule", "Network of latitude and longitude lines overlaid on a map"),
                    ("Legend", "Legend", "Key explaining the symbols, colors, and scale markings used"),
                ],
            ),
        )
        for i, (lang, title, entries) in enumerate(gloss_specs):
            pr = projects[(i + 6) % n_p]
            pdir = f"{pr['root']}/{pr['slug']}"
            out_sub = OUT_SUB[lang]
            src_path = f"{pdir}/glossary/source_{i + 1:02d}.json"
            dst_path = f"{pdir}/{out_sub}/glossary_{i + 1:02d}.md"
            src_json = json.dumps(
                {
                    "title": title,
                    "entries": [{"source": s, "target": t, "note": n} for s, t, n in entries],
                },
                ensure_ascii=False,
                indent=2,
            )
            if lang == "ko":
                user_txt = (
                    f"`{src_path}`를 `Read` 도구로 읽은 뒤, 포함된 5개 용어를 모두 빠짐없이 정리한 Markdown 표(`| 원어 | 한국어 | 설명 |`)를 "
                    f"`Write` 도구로 `{dst_path}`에 저장하십시오. "
                    f"경로 `{pdir}`를 원문 그대로 유지하고, 저장 완료 응답을 받으면 추가 도구 호출 없이 "
                    f"순수 한국어 합쇼체 4줄 이내(백틱 경로 외 외국어 문구 혼입 금지)로 간결히 보고하십시오."
                )
            elif lang == "ja":
                user_txt = (
                    f"`{src_path}` を `Read` で読み込み、含まれる5語をすべて網羅した Markdown 表（`| 原語 | 日本語 | 説明 |`）を "
                    f"`Write` で `{dst_path}` に保存してください。"
                    f"パス `{pdir}` は原文のまま保持し、保存確認後は追加ツールを呼ばず4行以内の簡潔な日本語のみで報告してください。"
                )
            else:
                user_txt = (
                    f"Call `Read` on `{src_path}` directly without preamble, then call `Write` to save a clean UTF-8 Markdown glossary table "
                    f"(`| Term | Target | Note |`) covering all 5 entries to `{dst_path}`. "
                    f"Preserve `{pdir}` verbatim; once saved, call no further tools and report concisely in at most 4 lines."
                )
            req_terms = [t for _, t, _ in entries] + ["|"]
            specs.append(
                AgenticSpec(
                    rid=f"r4-glosstable-{i + 1:02d}-{lang}",
                    group="r4-glossary-table-write",
                    lang=lang,
                    system=_SYS_STD[lang],
                    user=user_txt,
                    kind="read_write_glossary",
                    tools=STD_TOOLS,
                    fixtures={src_path: src_json},
                    bad_tokens=list(pr["bad"]),
                    must_paths=[src_path, dst_path],
                    expect_tool_1="Read",
                    forbid_tools_1=["Bash", "Agent", "Write", "Edit"],
                    expect_tool_2="Write",
                    forbid_tools_2=["Bash", "Agent", "Edit"],
                    write_must_contain=req_terms,
                    strict_final_unquoted_foreign=(lang == "ko"),
                    max_final_lines=4,
                    must_answer_terms=["5"],
                )
            )

    return specs


# ---------------------------------------------------------------------------
# Clean-Room Thinking Multi-Turn Language-Switch Catalog (24 Train + 4 Val)
# ---------------------------------------------------------------------------

_MT_SPECS_TRAIN: tuple[dict[str, Any], ...] = (
    {
        "id": "r4-mt-01-en-ko-ja",
        "turns": [
            ("en", "Explain in 2 crisp sentences how a write-ahead log (WAL) helps a database recover after a sudden power loss."),
            ("ko", "방금 설명한 WAL 복구 원리를 자연스러운 한국어 합쇼체로 2문장으로 다시 정리해 주십시오."),
            ("ja", "同じWALの仕組みについて、チェックポイントとの関係を日本語で2文にまとめてください。"),
        ],
    },
    {
        "id": "r4-mt-02-ko-ja-en",
        "turns": [
            ("ko", "해시 테이블에서 충돌을 해결하는 체이닝과 개방 주소법의 차이를 한국어 합쇼체 3줄로 설명해 주십시오."),
            ("ja", "同じ2つの衝突解決方式について、メモリ局所性の違いを日本語で2文で簡潔に比較してください。"),
            ("en", "Now give a 2-sentence English rule of thumb for choosing between chaining and open addressing."),
        ],
    },
    {
        "id": "r4-mt-03-ja-ko-de",
        "turns": [
            ("ja", "HTTP/2 の多重化がヘッドオブラインブロッキングをどこまで解消できるか、日本語で2文で説明してください。"),
            ("ko", "그렇다면 TCP 계층에서 남는 병목을 HTTP/3(QUIC)가 어떻게 해결하는지 한국어 합쇼체 2문장으로 설명해 주십시오."),
            ("de", "Fassen Sie den Vorteil von QUIC gegenüber TCP in genau zwei Sätzen auf Deutsch zusammen."),
        ],
    },
    {
        "id": "r4-mt-04-en-fr-es",
        "turns": [
            ("en", "Describe in 2 sentences why immutable data structures simplify concurrent programming."),
            ("fr", "Expliquez en deux phrases en français le principal compromis mémoire de cette approche."),
            ("es", "Resume en dos frases en español cuándo conviene usar estructuras persistentes con intercambio estructural."),
        ],
    },
    {
        "id": "r4-mt-05-de-en-ko",
        "turns": [
            ("de", "Erklären Sie in zwei Sätzen auf Deutsch, warum UTF-8 rückwärtskompatibel zu ASCII ist."),
            ("en", "In 2 sentences in English, explain how UTF-8 self-synchronization helps when scanning from a random byte offset."),
            ("ko", "방금 언급한 자기 동기화(self-synchronization)의 실무 이점을 한국어 합쇼체 2문장으로 정리해 주십시오."),
        ],
    },
    {
        "id": "r4-mt-06-fr-ja-en",
        "turns": [
            ("fr", "Expliquez en deux phrases en français la différence entre latence et débit dans un pipeline de calcul."),
            ("ja", "バッチサイズを増やすとレイテンシとスループットがどう変化するか、日本語で2文で説明してください。"),
            ("en", "Give one concrete 2-sentence example in English where optimizing tail latency matters more than peak throughput."),
        ],
    },
    {
        "id": "r4-mt-07-en-zh-ko",
        "turns": [
            ("en", "Explain in 2 sentences what a Bloom filter guarantees and what false outcome it still allows."),
            ("zh", "请用两句简洁的简体中文说明为什么标准布隆过滤器不支持直接删除元素。"),
            ("ko", "이 삭제 제약을 보완하는 카운팅 블룸 필터의 원리를 한국어 합쇼체 2문장으로 설명해 주십시오."),
        ],
    },
    {
        "id": "r4-mt-08-ru-en-de",
        "turns": [
            ("ru", "Объясните в двух предложениях на русском, зачем в распределённых системах используют векторные часы."),
            ("en", "In 2 sentences in English, contrast vector clocks with Lamport timestamps regarding concurrency detection."),
            ("de", "Nennen Sie in zwei Sätzen auf Deutsch, warum die Größe von Vektoruhren bei vielen Knoten zum Problem wird."),
        ],
    },
    {
        "id": "r4-mt-09-en-nl-pl",
        "turns": [
            ("en", "In 2 sentences, explain what makes a Git rebase different from a three-way merge."),
            ("nl", "Leg in twee zinnen in het Nederlands uit waarom je een gedeelde publieke branch beter niet kunt rebasen."),
            ("pl", "Wyjaśnij w dwóch zdaniach po polsku, jak flaga `--force-with-lease` zmniejsza ryzyko utraty cudzych zmian."),
        ],
    },
    {
        "id": "r4-mt-10-en-cs-sv",
        "turns": [
            ("en", "Explain in 2 sentences how an inverted index speeds up full-text document search."),
            ("cs", "Vysvětlete ve dvou větách česky, k čemu slouží posting list a proč bývá komprimován."),
            ("sv", "Beskriv i två meningar på svenska vad som skiljer ett inverterat index från ett vanligt B-träd."),
        ],
    },
    {
        "id": "r4-mt-11-en-el-uk",
        "turns": [
            ("en", "Explain in 2 sentences how TLS 1.3 reduces handshake round trips compared to TLS 1.2."),
            ("el", "Εξηγήστε σε δύο προτάσεις στα ελληνικά τι σημαίνει Forward Secrecy (Εμπρόσθια Μυστικότητα) στο TLS 1.3."),
            ("uk", "Поясніть двома реченнями українською, чому режим 0-RTT у TLS 1.3 вимагає обережності щодо атак повтору."),
        ],
    },
    {
        "id": "r4-mt-12-ko-en-fr",
        "turns": [
            ("ko", "컨테이너 이미지의 레이어 캐싱이 빌드 속도를 높이는 원리를 한국어 합쇼체 2문장으로 설명해 주십시오."),
            ("en", "In 2 English sentences, explain why copying dependency manifests before application source code maximizes cache hits."),
            ("fr", "Résumez en deux phrases en français l'intérêt des builds multi-étapes pour réduire la taille de l'image finale."),
        ],
    },
    {
        "id": "r4-mt-13-ja-en-ko",
        "turns": [
            ("ja", "浮動小数点演算で `0.1 + 0.2 == 0.3` が偽になる理由を日本語で2文で説明してください。"),
            ("en", "In 2 sentences in English, explain why financial ledgers store amounts as integer minor units or fixed-point decimals."),
            ("ko", "반올림 오차가 누적될 때 은행가 반올림(round half to even)이 선호되는 이유를 한국어 합쇼체 2문장으로 설명해 주십시오."),
        ],
    },
    {
        "id": "r4-mt-14-es-pt-en",
        "turns": [
            ("es", "Explica en dos frases en español cómo funciona el retroceso exponencial con jitter en reintentos de red."),
            ("pt", "Explique em duas frases em português por que o jitter evita tempestades de reconexão simultânea."),
            ("en", "In 2 sentences in English, explain why retries should only be automatic for idempotent operations."),
        ],
    },
    {
        "id": "r4-mt-15-it-de-en",
        "turns": [
            ("it", "Spiega in due frasi in italiano che cos'è un deadlock e quali condizioni lo causano."),
            ("de", "Erklären Sie in zwei Sätzen auf Deutsch, wie eine feste Sperrreihenfolge Deadlocks verhindert."),
            ("en", "In 2 sentences in English, distinguish deadlock from livelock."),
        ],
    },
    {
        "id": "r4-mt-16-ko-zh-ja",
        "turns": [
            ("ko", "CPU 캐시의 공간 지역성과 시간 지역성을 한국어 합쇼체 2문장으로 구분해 설명해 주십시오."),
            ("zh", "请用两句简体中文说明为什么按行遍历行主序二维数组比按列遍历更快。"),
            ("ja", "同じ観点から、配列の構造体（SoA）が構造体の配列（AoS）より高速になりやすい場面を日本語で2文で述べてください。"),
        ],
    },
    {
        "id": "r4-mt-17-en-pl-nl",
        "turns": [
            ("en", "Explain in 2 sentences how a content-addressable store detects silent data corruption."),
            ("pl", "Wyjaśnij w dwóch zdaniach po polsku, w jaki sposób adresowanie po skrócie automatycznie deduplikuje identyczne pliki."),
            ("nl", "Leg in twee zinnen in het Nederlands uit waarom een cryptografische hash hiervoor sterker is dan CRC32."),
        ],
    },
    {
        "id": "r4-mt-18-en-sv-cs",
        "turns": [
            ("en", "In 2 sentences, explain what backpressure prevents in an asynchronous streaming pipeline."),
            ("sv", "Förklara i två meningar på svenska hur en begränsad kö (bounded queue) skapar mottryck mot snabba producenter."),
            ("cs", "Popište ve dvou větách česky, jaký je rozdíl mezi zahazováním zpráv a zpomalením producenta."),
        ],
    },
    {
        "id": "r4-mt-19-en-uk-el",
        "turns": [
            ("en", "Explain in 2 sentences why DNS caching uses a TTL (Time To Live) value."),
            ("uk", "Поясніть двома реченнями українською, який компроміс виникає між коротким і довгим TTL."),
            ("el", "Περιγράψτε σε δύο προτάσεις στα ελληνικά τι είναι το negative caching στο DNS."),
        ],
    },
    {
        "id": "r4-mt-20-ko-de-en",
        "turns": [
            ("ko", "가비지 컬렉션의 세대별 가설(generational hypothesis)이 무엇인지 한국어 합쇼체 2문장으로 설명해 주십시오."),
            ("de", "Erklären Sie in zwei Sätzen auf Deutsch, warum Minor-GC-Zyklen meist deutlich kürzer sind als Full-GC-Zyklen."),
            ("en", "In 2 English sentences, explain the role of a write barrier in tracking old-to-young references."),
        ],
    },
    {
        "id": "r4-mt-21-ja-fr-ko",
        "turns": [
            ("ja", "B木とLSMツリーの書き込み特性の違いを日本語で2文で説明してください。"),
            ("fr", "Expliquez en deux phrases en français le rôle de la compaction dans un moteur de stockage LSM."),
            ("ko", "LSM 트리에서 읽기 증폭을 줄이기 위해 블룸 필터가 어떻게 쓰이는지 한국어 합쇼체 2문장으로 설명해 주십시오."),
        ],
    },
    {
        "id": "r4-mt-22-en-tr-id",
        "turns": [
            ("en", "Explain in 2 sentences what a circuit breaker pattern does in a microservice client."),
            ("tr", "Devre kesicinin yarı açık (half-open) durumunun amacını Türkçe iki cümlede açıklayın."),
            ("id", "Jelaskan dalam dua kalimat berbahasa Indonesia mengapa batas waktu (timeout) tetap dibutuhkan bersama circuit breaker."),
        ],
    },
    {
        "id": "r4-mt-23-en-vi-ko",
        "turns": [
            ("en", "Explain in 2 sentences why prepared SQL statements prevent SQL injection."),
            ("vi", "Hãy giải thích trong hai câu bằng tiếng Việt vì sao việc nối chuỗi trực tiếp với đầu vào người dùng lại nguy hiểm."),
            ("ko", "준비된 문(prepared statement)이 반복 쿼리 성능에도 도움이 되는 이유를 한국어 합쇼체 2문장으로 설명해 주십시오."),
        ],
    },
    {
        "id": "r4-mt-24-zh-en-ja",
        "turns": [
            ("zh", "请用两句简体中文解释什么是零拷贝（zero-copy）I/O 及其节省的开销。"),
            ("en", "In 2 English sentences, explain how `sendfile` avoids copying file bytes through user space."),
            ("ja", "ゼロコピーが適用しにくいケース（送信前にアプリ層で変換が必要な場合など）を日本語で2文で説明してください。"),
        ],
    },
)

_MT_SPECS_VAL: tuple[dict[str, Any], ...] = (
    {
        "id": "valr4-mt-01-ko-en-ja",
        "turns": [
            ("ko", "역프록시와 포워드 프록시의 차이를 한국어 합쇼체 2문장으로 설명해 주십시오."),
            ("en", "In 2 English sentences, explain how a reverse proxy simplifies TLS certificate management."),
            ("ja", "リバースプロキシでヘルスチェックを行う目的を日本語で2文で述べてください。"),
        ],
    },
    {
        "id": "valr4-mt-02-en-de-fr",
        "turns": [
            ("en", "Explain in 2 sentences how consistent hashing minimizes key movement when adding a cache node."),
            ("de", "Erklären Sie in zwei Sätzen auf Deutsch, warum virtuelle Knoten die Lastverteilung im Ring verbessern."),
            ("fr", "Expliquez en deux phrases en français ce qui se passe lorsqu'un nœud quitte l'anneau."),
        ],
    },
    {
        "id": "valr4-mt-03-en-pl-uk",
        "turns": [
            ("en", "Explain in 2 sentences what optimistic concurrency control checks before committing a transaction."),
            ("pl", "Wyjaśnij w dwóch zdaniach po polsku, kiedy optymistyczne blokowanie sprawdza się lepiej niż pesymistyczne."),
            ("uk", "Поясніть двома реченнями українською, що має зробити клієнт у разі конфлікту версій."),
        ],
    },
    {
        "id": "valr4-mt-04-ja-ko-el",
        "turns": [
            ("ja", "シンボリックリンクとハードリンクの違いを日本語で2文で説明してください。"),
            ("ko", "원본 파일을 삭제했을 때 두 링크의 동작 차이를 한국어 합쇼체 2문장으로 정리해 주십시오."),
            ("el", "Εξηγήστε σε δύο προτάσεις στα ελληνικά γιατί ένας σκληρός σύνδεσμος (hard link) δεν μπορεί να διασχίσει διαφορετικά συστήματα αρχείων."),
        ],
    },
)


# ---------------------------------------------------------------------------
# Pure Retry Driver (NEVER Mutates Prompts — Only Varies Seed & Temperature!)
# ---------------------------------------------------------------------------


def _draft_turn_pure(
    api_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    lang: str,
    ctx_txt: str,
    system_txt: str,
    user_txt: str,
    is_tool_turn: bool,
    ws_root: Path | None = None,
    allowed_tools: list[str] | None = None,
    expect_tool: str = "",
    forbid_tools: list[str] | None = None,
    must_paths: list[str] | None = None,
    bad_tokens: list[str] | None = None,
    bad_arg_tokens: list[str] | None = None,
    max_calls: int = 1,
    require_bash_sub: str = "",
    expect_bash_terms: list[str] | None = None,
    py_smoke_spec: dict[str, Any] | None = None,
    write_must_contain: list[str] | None = None,
    edit_spec: dict[str, str] | None = None,
    async_agent_out: str = "",
    is_async_yield: bool = False,
    is_sync_agent_yield: bool = False,
    strict_unquoted_foreign: bool = False,
    max_lines: int = 0,
    max_sentences: int = 0,
    check_think_foreign: bool = False,
    prior_thinks: set[str] | None = None,
    must_answer_terms: list[str] | None = None,
    base_seed: int = 100,
    max_attempts: int = 8,
    temp_start: float = 0.30,
    presence_penalty: float = 0.0,
    reasoning_effort: str = "high",
    min_think_override: int | None = None,
) -> tuple[dict[str, Any] | None, str, list[str]]:
    last_errs: list[str] = []
    for att in range(max_attempts):
        temp = min(1.05, temp_start + 0.07 * att)
        try:
            res = _call_chat(
                api_url,
                model,
                messages,  # NEVER mutated — 100% identical to stored conversation!
                tools=tools,
                reasoning_effort=reasoning_effort,
                temperature=temp,
                max_tokens=6144,
                seed=base_seed + att * 131,
                presence_penalty=presence_penalty,
            )
        except Exception as exc:
            last_errs = [f"http_err:{type(exc).__name__}"]
            time.sleep(1.0)
            continue

        errs = _verify_turn_text(
            think=res["think"],
            answer=res["answer"],
            finish=res["finish"],
            lang=lang,
            ctx_txt=ctx_txt,
            system_txt=system_txt,
            user_txt=user_txt,
            is_tool_turn=is_tool_turn,
            min_think=min_think_override if min_think_override is not None else (50 if is_tool_turn else 35),
            max_think=8000,
            max_lines=max_lines,
            must_answer_terms=must_answer_terms,
            bad_tokens=bad_tokens,
            is_async_yield=is_async_yield,
            is_sync_agent_yield=is_sync_agent_yield,
            strict_unquoted_foreign=strict_unquoted_foreign,
            max_sentences=max_sentences,
            check_think_foreign=check_think_foreign,
        )
        norm_th = " ".join((res["think"] or "").split())
        if prior_thinks and norm_th in prior_thinks:
            errs.append("cloned_prior_think")
        real_out = ""
        if is_tool_turn:
            assert ws_root is not None
            # Run tool execution inside an isolated per-attempt clone so rejected attempts NEVER dirty ws_root!
            with tempfile.TemporaryDirectory(prefix="r4_att_") as att_td:
                att_ws = Path(att_td) / "ws"
                shutil.copytree(ws_root, att_ws)
                terrs, real_out = _verify_tool_calls(
                    tcs=res["tool_calls"],
                    arg_errs=res["arg_errs"],
                    think=res["think"],
                    answer=res["answer"],
                    lang=lang,
                    ctx_txt=ctx_txt,
                    allowed_tools=allowed_tools or [],
                    expect_tool=expect_tool,
                    forbid_tools=forbid_tools or [],
                    must_paths=must_paths or [],
                    bad_tokens=[*(bad_tokens or []), *(bad_arg_tokens or [])],
                    ws_root=att_ws,
                    max_calls=max_calls,
                    require_bash_sub=require_bash_sub,
                    py_smoke_spec=py_smoke_spec,
                    write_must_contain=write_must_contain,
                    edit_spec=edit_spec,
                    expect_bash_terms=expect_bash_terms,
                    async_agent_out=async_agent_out,
                )
                errs.extend(terrs)
                if not errs:
                    # Commit the verified workspace state back to ws_root atomically
                    for item in list(ws_root.iterdir()):
                        if item.is_dir():
                            shutil.rmtree(item)
                        else:
                            item.unlink()
                    for item in att_ws.iterdir():
                        dst = ws_root / item.name
                        if item.is_dir():
                            shutil.copytree(item, dst)
                        else:
                            shutil.copy2(item, dst)
        else:
            if res["tool_calls"]:
                errs.append("unexpected_tool_on_final")
        if not errs:
            if is_tool_turn and len(res["answer"].strip()) <= 2:
                res["answer"] = ""
            return res, real_out, []
        last_errs = errs
    return None, "", last_errs


def draft_agentic_spec(
    spec: AgenticSpec,
    api_url: str,
    model: str,
    *,
    reasoning_effort: str,
    source_tag: str,
    seed_offset: int = 0,
    temp_start: float = 0.30,
    presence_penalty: float = 0.0,
    max_attempts: int = 8,
) -> tuple[dict[str, Any] | None, str]:
    allowed = [t["function"]["name"] for t in spec.tools]
    seed0 = (int(hashlib.sha1(f"{spec.rid}:{reasoning_effort}:{source_tag}".encode()).hexdigest()[:8], 16) + seed_offset) % 100000
    turns: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]

    if spec.history_drop and spec.dup_n > 0:
        for k in range(spec.dup_n):
            cid = f"call_dup_{k:02d}"
            turns.append(
                {
                    "role": "assistant",
                    "think": f"Running workspace check attempt {k + 1} with `{spec.dup_cmd}`.",
                    "answer": "",
                    "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": spec.dup_cmd}}],
                }
            )
            out_txt = spec.dup_out if k < spec.dup_n - 1 else (spec.dup_out + "\n" + spec.dup_reminder)
            turns.append({"role": "tool", "tool_call_id": cid, "content": out_txt})
    elif spec.masked_turn is not None:
        turns.append(spec.masked_turn)
        cid0 = spec.masked_turn["tool_calls"][0]["id"]
        turns.append({"role": "tool", "tool_call_id": cid0, "content": spec.masked_tool_out})

    with tempfile.TemporaryDirectory(prefix="r4_ws_") as td:
        ws_root = Path(td)
        for rel, content in spec.fixtures.items():
            fp = ws_root / Path(rel)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8", newline="\n")

        ctx_parts = [spec.system, spec.user]
        seen_thinks: set[str] = set()

        # ---- Step 1: First learned tool call (executed FOR REAL in ws_root!) ----
        step1_paths = (
            [spec.must_paths[0]]
            if spec.kind in ("glob_agent", "read_edit", "alt_read_patch", "error_recovery", "read_write_glossary")
            else spec.must_paths
        )
        if spec.kind == "glob_agent":
            step1_paths = [spec.must_paths[0].rsplit("/", 1)[0]]
        res1, out1, errs1 = _draft_turn_pure(
            api_url,
            model,
            _to_api_messages(turns, with_reasoning=True),
            tools=spec.tools,
            lang=spec.lang,
            ctx_txt="\n".join(ctx_parts),
            system_txt=spec.system,
            user_txt=spec.user,
            is_tool_turn=True,
            ws_root=ws_root,
            allowed_tools=allowed,
            expect_tool=spec.expect_tool_1,
            forbid_tools=spec.forbid_tools_1,
            must_paths=step1_paths,
            bad_tokens=spec.bad_tokens,
            bad_arg_tokens=spec.bad_arg_tokens,
            max_calls=1,
            require_bash_sub=spec.require_bash_sub if not spec.expect_tool_2 else "",
            expect_bash_terms=spec.expect_bash_terms if not spec.expect_tool_2 else None,
            py_smoke_spec=spec.py_smoke_spec,
            async_agent_out=spec.async_agent_out if not spec.expect_tool_2 else "",
            base_seed=seed0,
            max_attempts=max_attempts,
            temp_start=temp_start,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
        )
        if res1 is None:
            return None, f"step1_fail:{errs1}"
        t1_cid = res1["tool_calls"][0]["id"]
        seen_thinks.add(" ".join(res1["think"].split()))
        turns.append({"role": "assistant", "think": res1["think"], "answer": res1["answer"], "tool_calls": res1["tool_calls"]})
        turns.append({"role": "tool", "tool_call_id": t1_cid, "content": out1})
        ctx_parts.append(out1)

        # ---- Optional Step 2: Second learned tool call (executed FOR REAL in ws_root!) ----
        if spec.expect_tool_2:
            step2_paths = [spec.must_paths[1]] if spec.kind == "read_write_glossary" else spec.must_paths
            if spec.kind == "error_recovery":
                step2_paths = [out1.splitlines()[0].strip()]
            res2, out2, errs2 = _draft_turn_pure(
                api_url,
                model,
                _to_api_messages(turns, with_reasoning=True),
                tools=spec.tools,
                lang=spec.lang,
                ctx_txt="\n".join(ctx_parts),
                system_txt=spec.system,
                user_txt=spec.user,
                is_tool_turn=True,
                ws_root=ws_root,
                allowed_tools=allowed,
                expect_tool=spec.expect_tool_2,
                forbid_tools=spec.forbid_tools_2,
                must_paths=step2_paths,
                bad_tokens=spec.bad_tokens,
                max_calls=1,
                require_bash_sub=spec.require_bash_sub if spec.expect_tool_2 in ("Bash", "run_shell") else "",
                expect_bash_terms=spec.expect_bash_terms if spec.expect_tool_2 in ("Bash", "run_shell") else None,
                write_must_contain=spec.write_must_contain if spec.expect_tool_2 in ("Write", "write_file") else None,
                edit_spec=spec.edit_spec,
                async_agent_out=spec.async_agent_out,
                prior_thinks=seen_thinks,
                base_seed=seed0 + 313,
                max_attempts=max_attempts,
                temp_start=temp_start,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                min_think_override=40,
            )
            if res2 is None:
                return None, f"step2_fail:{errs2}"
            t2_cid = res2["tool_calls"][0]["id"]
            seen_thinks.add(" ".join(res2["think"].split()))
            turns.append({"role": "assistant", "think": res2["think"], "answer": res2["answer"], "tool_calls": res2["tool_calls"]})
            turns.append({"role": "tool", "tool_call_id": t2_cid, "content": out2})
            ctx_parts.append(out2)

        # ---- Final Step: Concise report / async yield (ZERO follow-up tools!) ----
        is_sync_agent = (not spec.is_async_yield) and (
            spec.expect_tool_1 in ("Agent", "delegate_batch") or spec.expect_tool_2 in ("Agent", "delegate_batch")
        )
        res_fin, _, errs_fin = _draft_turn_pure(
            api_url,
            model,
            _to_api_messages(turns, with_reasoning=True),
            tools=spec.tools,
            lang=spec.lang,
            ctx_txt="\n".join(ctx_parts),
            system_txt=spec.system,
            user_txt=spec.user,
            is_tool_turn=False,
            bad_tokens=spec.bad_tokens,
            is_async_yield=spec.is_async_yield,
            is_sync_agent_yield=is_sync_agent,
            strict_unquoted_foreign=spec.strict_final_unquoted_foreign,
            prior_thinks=seen_thinks,
            max_lines=spec.max_final_lines,
            must_answer_terms=spec.must_answer_terms,
            base_seed=seed0 + 701,
            max_attempts=max_attempts,
            temp_start=temp_start,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
        )
        if res_fin is None:
            return None, f"final_fail:{errs_fin}"
        turns.append({"role": "assistant", "think": res_fin["think"], "answer": res_fin["answer"], "tool_calls": []})

    row: dict[str, Any] = {
        "id": spec.rid,
        "group": spec.group,
        "effort": reasoning_effort,  # STRICT 1:1 parity with API reasoning_effort!
        "lang": spec.lang,
        "tools": spec.tools,
        "history": "drop" if spec.history_drop else "keep",
        "preserve_thinking": True,
        "part": f"r4-{source_tag}-{reasoning_effort}",
        "turns": turns,
    }
    if spec.learn_last_n is not None:
        row["learn_last_n"] = spec.learn_last_n
    try:
        parse_training_row(row)
    except Exception as exc:
        return None, f"schema_fail:{exc}"
    return row, "ok"


_MT_SYSTEM = (
    "You are a knowledgeable multilingual software engineering assistant. "
    "Reason concisely in your own words without repeating the user's question verbatim, "
    "and answer directly, accurately, and naturally in the requested language and length."
)


def draft_multiturn_spec(
    spec: dict[str, Any],
    api_url: str,
    model: str,
    *,
    reasoning_effort: str,
    source_tag: str,
    seed_offset: int = 0,
    temp_start: float = 0.30,
    presence_penalty: float = 0.0,
    max_attempts: int = 8,
) -> tuple[dict[str, Any] | None, str]:
    rid = spec["id"]
    seed0 = (int(hashlib.sha1(f"{rid}:{reasoning_effort}:{source_tag}".encode()).hexdigest()[:8], 16) + seed_offset) % 100000
    turns: list[dict[str, Any]] = [{"role": "system", "content": _MT_SYSTEM}]
    seen_thinks: set[str] = set()

    for idx, (lang, prompt) in enumerate(spec["turns"]):
        turns.append({"role": "user", "content": prompt})
        ask_3lines = "3줄" in prompt
        # Strictly isolate language validation to CURRENT turn's user prompt (never whitelist prior turns' languages!)
        res, _, errs = _draft_turn_pure(
            api_url,
            model,
            _to_api_messages(turns, with_reasoning=True),
            tools=None,
            lang=lang,
            ctx_txt=prompt,
            system_txt=_MT_SYSTEM,
            user_txt=prompt,
            is_tool_turn=False,
            strict_unquoted_foreign=True,
            check_think_foreign=True,
            prior_thinks=seen_thinks,
            max_lines=3 if ask_3lines else 4,
            max_sentences=0 if ask_3lines else 2,
            base_seed=seed0 + idx * 500,
            max_attempts=max_attempts,
            temp_start=temp_start,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
        )
        if res is None:
            return None, f"turn{idx}_{lang}_fail:{errs}"
        seen_thinks.add(" ".join(res["think"].split()))
        turns.append({"role": "assistant", "think": res["think"], "answer": res["answer"], "tool_calls": []})

    row: dict[str, Any] = {
        "id": rid,
        "group": "r4-multiturn-thinking",
        "effort": reasoning_effort,  # STRICT 1:1 parity!
        "tools": False,
        "history": "keep",
        "preserve_thinking": True,
        "part": f"r4-{source_tag}-{reasoning_effort}",
        "turns": turns,
    }
    try:
        parse_training_row(row)
    except Exception as exc:
        return None, f"schema_fail:{exc}"
    return row, "ok"


# ---------------------------------------------------------------------------
# Strict Self-Audit (Zero Overlap, 1:1 Effort, Zero Hint Leaks, Zero Contradictions)
# ---------------------------------------------------------------------------


def audit_r4_shards(out_data_dir: Path, eval_dir: Path) -> tuple[bool, dict[str, Any]]:
    import p4_agentic_eval as pae

    agentic_path = out_data_dir / "tool_calling_batch" / "05_r4_agentic.jsonl"
    mt_path = out_data_dir / "multiturn_conversation" / "05_r4_multiturn_thinking.jsonl"
    val_path = out_data_dir / "validation" / "val-r4-agentic.jsonl"

    problems: list[str] = []
    counts: dict[str, int] = {}

    train_slugs = {p["slug"] for p in R4_PROJECTS} | {p["root"] for p in R4_PROJECTS}
    val_slugs = {p["slug"] for p in VAL_R4_PROJECTS} | {p["root"] for p in VAL_R4_PROJECTS}
    if train_slugs & val_slugs:
        problems.append(f"train_val_project_overlap:{train_slugs & val_slugs}")

    eval_blob = "\n".join(ef.read_text(encoding="utf-8") for ef in sorted(eval_dir.glob("*.jsonl")))
    for tok in train_slugs | val_slugs:
        if tok in eval_blob:
            problems.append(f"project_in_eval:{tok}")

    for label, fp in (("agentic", agentic_path), ("mt_thinking", mt_path), ("val_agentic", val_path)):
        if not fp.is_file():
            problems.append(f"missing_file:{fp}")
            continue
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts[label] = len(rows)
        for r in rows:
            try:
                parse_training_row(r)
            except Exception as exc:
                problems.append(f"{label}/{r.get('id')}:schema:{exc}")
                continue
            eff = str(r.get("effort") or "")
            part = str(r.get("part") or "")
            if eff not in ("high", "xhigh") or not part.endswith(f"-{eff}"):
                problems.append(f"{label}/{r['id']}:effort_part_mismatch:{eff}/{part}")
            blob = json.dumps(r, ensure_ascii=False)
            if _CTRL_BYTE_RX.search(blob):
                problems.append(f"{label}/{r['id']}:ctrl_byte")
            if _SELF_CONFESS_RX.search(blob):
                problems.append(f"{label}/{r['id']}:self_confess_or_hint_leak")
            for mk in (*RESERVED_EVAL_VAL_MARKERS, *FORBIDDEN_EVAL_TERMS):
                if mk in blob:
                    problems.append(f"{label}/{r['id']}:forbidden_marker:{mk}")
            if label == "val_agentic":
                for ts in train_slugs:
                    if ts in blob:
                        problems.append(f"val_contains_train_proj:{r['id']}:{ts}")
            else:
                for vs in val_slugs:
                    if vs in blob:
                        problems.append(f"train_contains_val_proj:{r['id']}:{vs}")
            turns = r.get("turns") or []
            sys_txt = next((t.get("content") or "" for t in turns if t.get("role") == "system"), "")
            usr_txt = next((t.get("content") or "" for t in turns if t.get("role") == "user"), "")
            for idx in range(len(turns) - 1):
                if turns[idx].get("role") == "tool" and turns[idx + 1].get("role") == "user":
                    problems.append(f"{label}/{r['id']}:tool_to_user_break")
            ass_turns = [t for t in turns if t.get("role") == "assistant"]
            keep = (r.get("history") or "keep") == "keep"
            lln = r.get("learn_last_n")
            seen_learned_thinks: set[str] = set()
            is_mt = r.get("group") == "r4-multiturn-thinking"
            # Check Write/write_file exact UTF-8 byte counts & stdlib-only Python imports
            for t_idx, t in enumerate(turns):
                if t.get("role") == "assistant" and not t.get("mask"):
                    tcs = t.get("tool_calls") or []
                    for tc in tcs:
                        nm = tc.get("name") or ""
                        args = tc.get("arguments") or {}
                        if nm in ("Agent", "delegate_batch"):
                            for k in ("description", "prompt", "task_summary", "instructions"):
                                val = str(args.get(k) or "")
                                clean_v = re.sub(r"`[^`\n]+`", " ", val)
                                clean_sp = re.sub(r"비(?:ASCII|UTF)", " ", clean_v)
                                if _INTRAWORD_SPLICE_RX.search(clean_sp) or re.search(
                                    r"(?:\)[A-Za-z]{2,}[\uAC00-\uD7A3]|\b[a-z]{4,}(?:하여|해서|하고|하는|했다|했습|되며|된다|되어|해야))",
                                    clean_sp,
                                ):
                                    problems.append(f"{label}/{r['id']}:arg_splice:{k}")
                                if re.search(r"\bUTF-(?!8|16|32)", clean_v, re.I):
                                    problems.append(f"{label}/{r['id']}:arg_corrupt_utf:{k}")
                                if "hindi" in clean_v.lower() and "hindi" not in usr_txt.lower():
                                    problems.append(f"{label}/{r['id']}:arg_hallucinated_hindi:{k}")
                        if nm in ("Write", "write_file"):
                            code = str(args.get("content" if nm == "Write" else "text") or "")
                            wpath = str(args.get("path" if nm == "Write" else "file_path") or "")
                            exp_b = f"Wrote {len(code.encode('utf-8'))} bytes to "
                            if t_idx + 1 < len(turns) and turns[t_idx + 1].get("role") == "tool":
                                tout = str(turns[t_idx + 1].get("content") or "")
                                if not tout.startswith(exp_b):
                                    problems.append(f"{label}/{r['id']}:write_byte_mismatch")
                            if wpath.endswith(".py"):
                                try:
                                    tree = ast.parse(code)
                                    for nd in ast.walk(tree):
                                        if isinstance(nd, ast.Import):
                                            for al in nd.names:
                                                if al.name.split(".")[0] not in {"json", "pathlib", "__future__"}:
                                                    problems.append(f"{label}/{r['id']}:py_disallowed_import:{al.name}")
                                        elif (
                                            isinstance(nd, ast.ImportFrom)
                                            and nd.module
                                            and nd.module.split(".")[0] not in {"json", "pathlib", "__future__"}
                                        ):
                                            problems.append(f"{label}/{r['id']}:py_disallowed_import:{nd.module}")
                                except SyntaxError:
                                    problems.append(f"{label}/{r['id']}:py_syntax_err")
            for a_idx, t in enumerate(ass_turns):
                if t.get("mask"):
                    continue
                learned = (a_idx >= len(ass_turns) - lln) if lln is not None else (keep or a_idx == len(ass_turns) - 1)
                if learned:
                    th = (t.get("think") or "").strip()
                    ans = (t.get("answer") or "").strip()
                    tcs = t.get("tool_calls") or []
                    if _effective_think_len(th) < 35 or len(th) < 28:
                        problems.append(f"{label}/{r['id']}:short_learned_think:{len(th)}")
                    norm_th = " ".join(th.split())
                    if norm_th in seen_learned_thinks:
                        problems.append(f"{label}/{r['id']}:cloned_think")
                    seen_learned_thinks.add(norm_th)
                    t_pos = turns.index(t)
                    u_before = turns[t_pos - 1].get("content") or "" if t_pos > 0 and turns[t_pos - 1].get("role") == "user" else usr_txt
                    if _has_prompt_echo(th, sys_txt, u_before if is_mt else usr_txt):
                        problems.append(f"{label}/{r['id']}:verbatim_prompt_echo")
                    if len(_HESITATION_RX.findall(th)) >= 5:
                        problems.append(f"{label}/{r['id']}:cot_hesitation_loop")
                    if tcs and ans:
                        problems.append(f"{label}/{r['id']}:tool_turn_prose")
                    if a_idx == len(ass_turns) - 1 and not tcs and _UNEXECUTED_FINAL_INTENT_RX.search(th):
                        problems.append(f"{label}/{r['id']}:unexecuted_final_intent")
                    if pae.detect_cot_loop(th)[0]:
                        problems.append(f"{label}/{r['id']}:cot_loop")
                    if pae.detect_answer_rep(ans)[0]:
                        problems.append(f"{label}/{r['id']}:ans_rep")
                    if _check_slug_integrity(ans, strict_stem=True) or _check_slug_integrity(
                        json.dumps(tcs, ensure_ascii=False), strict_stem=True
                    ):
                        problems.append(f"{label}/{r['id']}:mangled_slug")
                    if _INTRAWORD_SPLICE_RX.search(ans):
                        problems.append(f"{label}/{r['id']}:intraword_splice")
                    if _CYRILLIC_COMBINING_RX.search(ans):
                        problems.append(f"{label}/{r['id']}:cyrillic_combining_accent")
                    if is_mt:
                        mt_langs = {
                            sp["id"]: [lg for lg, _ in sp["turns"]]
                            for sp in (*_MT_SPECS_TRAIN, *_MT_SPECS_VAL)
                        }
                        t_lang = (mt_langs.get(r["id"]) or ["", "", ""])[a_idx] if a_idx < 3 else ""
                        if t_lang in ("ko", "ja") and any(term in th or term in ans for term in _ZH_IN_JA_KO_TERMS):
                            problems.append(f"{label}/{r['id']}:zh_term_in_{t_lang}")
                        # Check per-turn sentence limit for 2-sentence MT prompts
                        if "3줄" not in u_before and _count_sentences(ans) > 2:
                            problems.append(f"{label}/{r['id']}:mt_too_many_sentences")
            # Sync vs async tool honesty on final answer
            if not is_mt and len(turns) >= 3:
                last_tool = next((x.get("content") or "" for x in reversed(turns) if x.get("role") == "tool"), "")
                final_ans = (ass_turns[-1].get("answer") or "") if ass_turns else ""
                if "Subagent completed batch" in last_tool and _SYNC_FALSE_DENY_RX.search(final_ans):
                    problems.append(f"{label}/{r['id']}:sync_false_denial")

    return len(problems) == 0, {"ok": len(problems) == 0, "counts": counts, "problems": problems[:30], "n_problems": len(problems)}


# ---------------------------------------------------------------------------
# CLI Driver with Resumable Cache & Parallel Workers
# ---------------------------------------------------------------------------


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("id"):
                out[str(r["id"])] = r
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8", newline="\n")


def run_draft(
    api_url: str,
    out_data_dir: Path,
    cache_path: Path,
    *,
    workers: int = 8,
    model: str = "",
    reasoning_effort: str = "high",
    source_tag: str = "stock",
    only_kinds: set[str] | None = None,
    seed_offset: int = 0,
    temp_start: float = 0.30,
    presence_penalty: float = 0.0,
    max_attempts: int = 8,
) -> dict[str, Any]:
    if reasoning_effort not in ("high", "xhigh"):
        raise ValueError(f"--effort must be 'high' or 'xhigh', got {reasoning_effort!r}")
    mdl = model or _detect_model(api_url)
    print(f"[r4-draft] API={api_url} model={mdl} source={source_tag} effort={reasoning_effort} workers={workers}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = _load_cache(cache_path)
    lock = threading.Lock()

    train_ag_specs = _build_agentic_specs(R4_PROJECTS, is_val=False)
    val_ag_specs = _build_agentic_specs(VAL_R4_PROJECTS, is_val=True)
    all_jobs: list[tuple[str, Any]] = (
        [("ag_train", s) for s in train_ag_specs]
        + [("ag_val", s) for s in val_ag_specs]
        + [("mt_train", s) for s in _MT_SPECS_TRAIN]
        + [("mt_val", s) for s in _MT_SPECS_VAL]
    )

    pending = [
        j
        for j in all_jobs
        if (j[1].rid if j[0].startswith("ag_") else j[1]["id"]) not in cached
        and (not only_kinds or j[0] in only_kinds)
    ]
    print(f"[r4-draft] Total={len(all_jobs)} | Cached={len(cached)} | Pending={len(pending)}", flush=True)
    fails: list[tuple[str, str]] = []
    done = 0

    def _run_one(job: tuple[str, Any]) -> None:
        nonlocal done
        kind, spec = job
        rid = spec.rid if kind.startswith("ag_") else spec["id"]
        if kind.startswith("ag_"):
            row, status = draft_agentic_spec(
                spec,
                api_url,
                mdl,
                reasoning_effort=reasoning_effort,
                source_tag=source_tag,
                seed_offset=seed_offset,
                temp_start=temp_start,
                presence_penalty=presence_penalty,
                max_attempts=max_attempts,
            )
        else:
            row, status = draft_multiturn_spec(
                spec,
                api_url,
                mdl,
                reasoning_effort=reasoning_effort,
                source_tag=source_tag,
                seed_offset=seed_offset,
                temp_start=temp_start,
                presence_penalty=presence_penalty,
                max_attempts=max_attempts,
            )
        with lock:
            done += 1
            if row is not None:
                cached[rid] = row
                with cache_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if done % 10 == 0 or done == len(pending):
                    print(f"[r4-draft] {done}/{len(pending)} OK ({rid}) fails={len(fails)}", flush=True)
            else:
                fails.append((rid, status))
                print(f"[r4-draft] FAIL {rid}: {status}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(_run_one, pending))

    tr_ag = [cached[s.rid] for s in train_ag_specs if s.rid in cached]
    tr_mt = [cached[s["id"]] for s in _MT_SPECS_TRAIN if s["id"] in cached]
    va_all = [cached[s.rid] for s in val_ag_specs if s.rid in cached] + [cached[s["id"]] for s in _MT_SPECS_VAL if s["id"] in cached]

    _write_jsonl(out_data_dir / "tool_calling_batch" / "05_r4_agentic.jsonl", tr_ag)
    _write_jsonl(out_data_dir / "multiturn_conversation" / "05_r4_multiturn_thinking.jsonl", tr_mt)
    _write_jsonl(out_data_dir / "validation" / "val-r4-agentic.jsonl", va_all)

    ok_audit, report = audit_r4_shards(out_data_dir, resolve_path("data/eval_suites"))
    return {
        "drafted": {"agentic": len(tr_ag), "mt_thinking": len(tr_mt), "val_agentic": len(va_all)},
        "expected": {"agentic": len(train_ag_specs), "mt_thinking": len(_MT_SPECS_TRAIN), "val_agentic": len(val_ag_specs) + len(_MT_SPECS_VAL)},
        "failures": fails,
        "audit_ok": ok_audit,
        "audit": report,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--api", default="http://127.0.0.1:8096/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", choices=("high", "xhigh"), default="high")
    ap.add_argument("--source", choices=("stock", "muse"), default="stock")
    ap.add_argument("--only", default="", help="Optional comma-separated subset: ag_train,ag_val,mt_train,mt_val")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--temp-start", type=float, default=0.30)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--max-attempts", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=Path("data_r4"))
    ap.add_argument("--cache", type=Path, default=Path("runs/r4_draft/r4_agentic_v2_cache.jsonl"))
    args = ap.parse_args(argv)

    out_dir = resolve_path(args.out_dir)
    if args.audit_only:
        ok, rep = audit_r4_shards(out_dir, resolve_path("data/eval_suites"))
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        raise SystemExit(0 if ok else 1)

    if args.draft:
        only_kinds = {x.strip() for x in args.only.split(",") if x.strip()} or None
        res = run_draft(
            args.api,
            out_dir,
            resolve_path(args.cache),
            workers=args.workers,
            model=args.model,
            reasoning_effort=args.effort,
            source_tag=args.source,
            only_kinds=only_kinds,
            seed_offset=args.seed_offset,
            temp_start=args.temp_start,
            presence_penalty=args.presence_penalty,
            max_attempts=args.max_attempts,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        raise SystemExit(0 if (res["audit_ok"] and not res["failures"]) else 1)

    ap.print_help()


if __name__ == "__main__":
    main()
