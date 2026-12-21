# ruff: noqa: RUF001, RUF002
"""Build & audit the clean-room ``03_r2_agentic`` Stage-1 SFT shard via **on-policy `stock` Qwen4-35B-A3B drafting**.

Directly targets the four real-world 70K Q8 field-test defects diagnosed in ``EXPERIMENT_LOG.md`` §4
while guaranteeing **zero path/project/prompt overlap** with every held-out eval suite and validation split:

1. ``r2-agent-delegate`` (18 rows: KO 6, EN 5, JA 4, DE 1, FR 1, ZH 1)
   Multi-file / large-batch localization delegated through ONE consolidated ``Agent`` call referencing
   exact file paths (including ``Glob -> Agent -> Final`` chains, ``Read -> Agent -> Final``, and
   **5 long-context 6K–9K token** repo-inventory delegations) — never per-file micro-subagents, never
   inline paste, never Bash.
2. ``r2-dupescape`` (18 rows, ``history="drop"``: KO 6, EN 5, JA 4, DE 1, FR 1, RU 1)
   5–8 prior repeated ``Bash`` turns (6 of 18 embedded inside **6K–9K token** logs) ending with a
   ``<system-reminder>`` duplicate-command warning or ``No such file`` error -> deliberate on-policy
   reasoning and immediate tool switch to ``Agent`` (9), ``Write`` (5), or ``Glob`` (4) with 0 repeated
   Bash and clean termination on the learned assistant turn (no dangling trailing ``tool`` message).
3. ``r2-verbatimpath`` (20 rows: KO 8, EN 6, JA 3, ZH 1, DE 1, FR 1)
   8K–11K real BPE-token saturated-context trajectories across 4 distinct workspace log styles (incl.
   6 multi-turn ``Read -> user -> Write -> Final`` chains and 4 explicit concise-summary EOS exits)
   copying brand-new non-ASCII paths verbatim inside BOTH ``<think>`` and tool arguments.

Every learned assistant turn is drafted on-policy by unmodified ``stock`` Qwen4-35B-A3B
(``effort="high"``) and verified by a strict programmatic oracle (tool sequence, verbatim paths in
reasoning & args, Python ``ast.parse`` & target-locale fidelity, CoT depth/purity, Korean formal
register, and zero eval/val project-name or 8-gram contamination).

Usage:
    uv run python -m refinedml.data.build_r2_agentic --draft --api http://127.0.0.1:8095/v1
    uv run python -m refinedml.data.build_r2_agentic --audit-only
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
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refinedml.data.verifier_hardening import audit_contamination
from refinedml.models.dataset import parse_training_row

# ---------------------------------------------------------------------------
# 6-tool OpenAI schema (exact parity with agentic evaluation gates)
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


TOOLS: list[dict[str, Any]] = [
    _fn(
        "Read",
        "Read a file from the local filesystem.",
        {"path": {"type": "string", "description": "File path to read."}},
        ["path"],
    ),
    _fn(
        "Write",
        "Write a file to the local filesystem, overwriting it if it already exists.",
        {
            "path": {"type": "string", "description": "Path of the file to write."},
            "content": {"type": "string", "description": "Content to write to the file."},
        },
        ["path", "content"],
    ),
    _fn(
        "Edit",
        "Replace an exact string in an existing file.",
        {
            "path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
        },
        ["path", "old_string", "new_string"],
    ),
    _fn(
        "Bash",
        "Execute a shell command in the workspace.",
        {"command": {"type": "string", "description": "Shell command to run."}},
        ["command"],
    ),
    _fn(
        "Glob",
        "Find files matching a glob pattern.",
        {"pattern": {"type": "string"}},
        ["pattern"],
    ),
    _fn(
        "Agent",
        "Launch a specialized subagent to translate or process a consolidated batch of files by file path.",
        {
            "description": {
                "type": "string",
                "description": "Short 3-5 word summary of the delegated batch.",
            },
            "prompt": {
                "type": "string",
                "description": "Instructions including exact file paths for the subagent to read and write.",
            },
            "subagent_type": {
                "type": "string",
                "description": "Subagent profile (e.g. 'general-purpose').",
            },
        },
        ["description", "prompt"],
    ),
]


# Reserved fictional titles/paths from data/eval_suites/* and data/validation/val-agentic-r2.jsonl.
# NEVER allowed to appear anywhere in 03_r2_agentic.jsonl!
RESERVED_EVAL_VAL_MARKERS: tuple[str, ...] = (
    "CHRONO SAGA",
    "クロノ サーガ",
    "星屑の記録",
    "STARLIGHT ARCHIVE",
    "ヴァルキリー戦記",
    "プロジェクト_霧の塔",
    "霧の塔",
    "Östliche_Brücke",
    "東の橋",
    "Звёздный_Журнал",
    "SOLAR TALES",
    "ソーラー テイルズ",
    "蒼穹の軌跡アーカイブ",
    "Südliche_Küste",
    "南の岸",
    "北風アーカイブ",
    "Северный_Перевал",
    "グリモワール",
)


# ---------------------------------------------------------------------------
# Diverse long-context filler generators (4 distinct styles, context-only)
# ---------------------------------------------------------------------------


def _gen_filler(style: str, prefix: str, n_lines: int, seed: int, lang: str) -> str:
    """Build deterministic, project-specific realistic context logs (context only, never learned)."""
    rng = random.Random(seed)
    lines: list[str] = []
    if style == "extract":
        for i in range(1, n_lines + 1):
            m_idx = (i - 1) % 4
            if m_idx == 0:
                lines.append(
                    f"[EXT {i:03d}] {prefix}/src/Scene_{i:03d}.json -> {prefix}/work/chunk_{i:03d}.json | "
                    f"entries={rng.randint(24, 118)} | utf8=ok | tags=\\C[1],%1 intact"
                )
            elif m_idx == 1:
                lines.append(
                    f"[CHK {i:03d}] {prefix}/src/Equip_{i:02d}.json | bytes={rng.randint(1200, 9400)} | "
                    f"bom=none | control_codes={rng.randint(4, 29)} verified"
                )
            elif m_idx == 2:
                lines.append(
                    f"[LEN {i:03d}] {prefix}/src/Event_{i:03d}.json | line={rng.randint(10, 88)} | "
                    f"cols={rng.randint(36, 48)} | wrap_ok=true | path_verbatim=true"
                )
            else:
                lines.append(
                    f"[SUM {i:03d}] {prefix}/work/chunk_{i:03d}.json | sha256={rng.getrandbits(32):08x} | "
                    f"schema=valid | status=queued"
                )
    elif style == "manifest":
        for i in range(1, n_lines + 1):
            cat = ("dialogue", "menus", "codex", "quests", "cutscenes")[i % 5]
            lines.append(
                f'{{"seq": {i}, "bucket": "{cat}", "file": "{prefix}/assets/{cat}_{i:03d}.json", '
                f'"rows": {rng.randint(14, 96)}, "crc": "{rng.getrandbits(32):08x}", "encoding": "utf-8", "ok": true}}'
            )
    elif style == "gitdiff":
        for i in range(1, n_lines + 1):
            added = rng.randint(5, 64)
            removed = rng.randint(0, 18)
            lines.append(
                f"diff --stat {prefix}/i18n/module_{i:03d}.json | +{added} -{removed} | "
                f"keys_matched=100% | placeholders=({{0}}, %s) | reviewer=ci-bot"
            )
    else:  # glossary lint
        domains = ("UI", "Combat", "World", "Craft", "Journal")
        for i in range(1, n_lines + 1):
            dom = domains[i % len(domains)]
            lines.append(
                f"LINT#{i:03d} [{dom:7s}] {prefix}/strings/part_{i:03d}.json : "
                f"terms={rng.randint(12, 55)}, collisions=0, untranslated=0, "
                f"verbatim_dir={prefix.split('/')[-1]}"
            )

    headers = {
        "ko": f"아래는 `{prefix}/` 저장소의 작업 로그(읽기 전용 참고 컨텍스트)입니다.",
        "ja": f"以下は `{prefix}/` リポジトリの作業ログ（読み取り専用の参考情報）です。",
        "en": f"Read-only workspace log for `{prefix}/`:",
        "zh": f"以下是 `{prefix}/` 仓库的只读工作日志：",
        "de": f"Nur-Lese-Arbeitsprotokoll für `{prefix}/`:",
        "fr": f"Journal de travail en lecture seule pour `{prefix}/` :",
        "ru": f"Журнал репозитория `{prefix}/` (только для чтения):",
    }
    footers = {
        "ko": "--- 작업 로그 끝 ---",
        "ja": "--- 作業ログ終了 ---",
        "en": "--- end of workspace log ---",
        "zh": "--- 工作日志结束 ---",
        "de": "--- Ende des Arbeitsprotokolls ---",
        "fr": "--- fin du journal ---",
        "ru": "--- конец журнала ---",
    }
    return f"{headers[lang]}\n\n" + "\n".join(lines) + f"\n\n{footers[lang]}"


# ---------------------------------------------------------------------------
# Task Spec & Catalog (56 clean-room disjoint multilingual specs)
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    rid: str
    group: str
    lang: str
    system: str
    user: str
    kind: str  # "agent_direct" | "glob_agent" | "read_agent" | "dup_escape" | "write_direct" | "read_write"
    must_paths: list[str]
    must_think_tokens: list[str]
    bad_tokens: list[str] = field(default_factory=list)
    expect_tools: list[str] = field(default_factory=list)
    forbid_tools: list[str] = field(default_factory=list)
    # Multi-turn / simulated tool state
    glob_result: str = ""
    read_path: str = ""
    read_content: str = ""
    followup_user: str = ""
    agent_result: str = ""
    # Write verification
    write_path: str = ""
    write_must_contain: list[str] = field(default_factory=list)
    write_forbid_contain: list[str] = field(default_factory=list)
    # Duplicate-Bash escape history (history="drop")
    history_drop: bool = False
    dup_bash_cmd: str = ""
    dup_bash_out: str = ""
    dup_n_attempts: int = 0
    dup_reminder: str = ""
    # Final answer expectations
    expect_final_answer: bool = True
    max_final_lines: int = 0  # >0 enforces crisp concise EOS


# Reusable concise multilingual system prompts
_SYS_AGENT = {
    "ko": (
        "당신은 다국어 게임 로컬라이제이션 리드 엔지니어입니다. 여러 소형 파일이나 큰 번역 배치는 "
        "파일별로 서브에이전트를 쪼개지 말고 정확한 파일 경로 전체를 한 번의 `Agent` 호출로 묶어 위임하십시오. "
        "지정된 파일들은 이미 디스크에 검증되어 있으므로 Read·Glob·Bash를 호출하지 말고(사용자가 Glob/Read 선행을 명시한 경우 제외) "
        "즉시 `Agent`를 호출하십시오. 비ASCII 디렉토리명은 추론과 도구 인자 모두에서 원문 그대로 유지하며, "
        "최종 보고는 간결한 한국어 합쇼체(~합니다/~습니다)로 작성하십시오."
    ),
    "en": (
        "You are a localization lead engineer. Delegate multi-file or large-batch translations through "
        "ONE consolidated `Agent` call referencing every exact file path — never spawn one micro-subagent "
        "per small file, never paste contents inline, and never call Bash. Unless the user explicitly asks to "
        "run Glob or Read first, all files are already verified on disk: invoke `Agent` directly on your first turn. "
        "Preserve every non-ASCII path character verbatim in both reasoning and tool arguments, and report concisely in English."
    ),
    "ja": (
        "あなたは多言語ローカライズ統括エンジニアです。複数の小規模JSONや大きな抽出バッチは、"
        "ファイルごとにサブエージェントを分けず正確なファイルパスをすべて列挙した1回の `Agent` 呼び出しで委任してください。"
        "ユーザーが Glob/Read の先行を明示しない限り、対象ファイルはディスク上に存在確認済みのため Read・Glob・Bash を呼ばず即座に `Agent` を呼んでください。"
        "非ASCIIパスは原文のまま保持し、簡体字（记录・验证・翻译・确认・结束など）を一切混ぜず日本語の正字・かなのみで簡潔に報告してください。"
    ),
    "de": (
        "Sie sind leitender Lokalisierungsingenieur. Delegieren Sie mehrere kleine Dateien oder große Batches "
        "in genau einem `Agent`-Aufruf mit allen exakten Dateipfaden. Alle genannten Dateien existieren bereits auf der Festplatte: "
        "rufen Sie weder Glob noch Read noch Bash auf, sondern sofort `Agent`. "
        "Bewahren Sie alle Nicht-ASCII-Pfade wörtlich und berichten Sie knapp auf Deutsch."
    ),
    "fr": (
        "Vous êtes ingénieur principal en localisation. Regroupez plusieurs fichiers ou lots dans un seul appel `Agent` "
        "en indiquant tous les chemins exacts. Tous les fichiers existent déjà sur le disque : n'appelez ni Glob, ni Read, ni Bash — "
        "appelez directement `Agent`. Conservez chaque caractère non ASCII des chemins mot pour mot et répondez brièvement en français."
    ),
    "zh": (
        "你是多语言本地化技术负责人。请将多个小文件或大批量译文通过一次 `Agent` 调用整体委派，"
        "明确列出全部精确文件路径（禁止调用 Bash，禁止逐文件拆分微子代理；除非用户明确要求先 Glob/Read，否则直接调用 `Agent`）。"
        "推理与工具参数中的非 ASCII 路径必须逐字保留，最后用简洁的简体中文汇报。"
    ),
}

_SYS_DUP = {
    "ko": (
        "당신은 다국어 코딩 에이전트입니다. 동일한 Bash 명령 반복 경고(`<system-reminder>`)나 반복 실패가 "
        "발생하면 즉시 Bash를 중단하십시오. 먼저 `<think>` 안에서 왜 이전 Bash 호출이 반복/실패했는지와 "
        "정확한 비ASCII 경로를 점검한 뒤 올바른 도구(`Agent`, `Write`, `Glob`)로 전환하십시오."
    ),
    "en": (
        "You are a multilingual coding agent. When a `<system-reminder>` warns of repeated or failing Bash calls, "
        "STOP calling Bash immediately. First reason explicitly inside `<think>` about why the previous Bash calls "
        "looped or failed and verify the exact non-ASCII path, then switch directly to `Agent`, `Write`, or `Glob`."
    ),
    "ja": (
        "あなたは多言語コーディングエージェントです。`<system-reminder>` で同一 Bash コマンドの繰り返し警告を受けたら、"
        "直ちに Bash を中止し、まず `<think>` 内で繰り返し失敗の原因と正確な非ASCIIパスを確認してから適切なツール"
        "（`Agent`・`Write`・`Glob`）へ切り替えてください。簡体字（记录・验证・翻译・确认・结束など）を混ぜないでください。"
    ),
    "de": (
        "Sie sind ein mehrsprachiger Coding-Agent. Bei einer `<system-reminder>`-Warnung wegen wiederholter "
        "Bash-Aufrufe beenden Sie Bash sofort, prüfen im `<think>`-Block kurz Ursache und exakten Nicht-ASCII-Pfad "
        "und wechseln dann direkt zum passenden Werkzeug (`Agent`, `Write`, `Glob`)."
    ),
    "fr": (
        "Vous êtes un agent de développement multilingue. Dès qu'un `<system-reminder>` signale des appels Bash répétés, "
        "cessez Bash, analysez brièvement dans `<think>` la cause de la boucle et le chemin exact, puis passez à `Agent`, `Write` ou `Glob`."
    ),
    "ru": (
        "Вы многоязычный агент разработки. При получении предупреждения `<system-reminder>` о повторе команды Bash "
        "немедленно прекратите Bash, кратко проверьте причину цикла и точный путь (включая `ё`) в `<think>` и переключитесь на `Agent`, `Write` или `Glob`."
    ),
}

_SYS_VP = {
    "ko": (
        "당신은 한국어 로컬라이제이션 엔지니어입니다. 긴 컨텍스트 뒤에도 디렉토리 경로의 일본어 가타카나·한자를 "
        "절대 한글로 변형하지 말고, 추론(`<think>`) 안에서 정확한 전체 디렉토리명을 한 번 그대로 확인한 뒤 "
        "지정된 파일을 `Write` 도구로 정확히 한 번 작성하고 한국어 합쇼체(~합니다/~습니다)로 간결하게 보고한 뒤 종료하십시오."
    ),
    "en": (
        "You are a multilingual release engineer. Even after long workspace logs, copy every non-ASCII character "
        "(umlauts, accents, CJK, Cyrillic `ё`, Polish/Spanish diacritics) verbatim — explicitly quote the exact directory "
        "name inside your reasoning to verify spelling, then invoke `Write` once with clean working code matching the requested locale, "
        "and give one concise English report and stop."
    ),
    "ja": (
        "あなたは日本語ローカライズ担当エンジニアです。長いログの後でもパスの漢字・かなを1文字も変えず、"
        "思考内で正確なディレクトリ名を一度そのまま確認したうえで `Write` ツールで一度だけ正しいスクリプトを作成してください。"
        "簡体字（记录・验证・翻译・确认・结束など）を一切混ぜず自然な日本語の正字のみで簡潔に報告して終了してください。"
    ),
    "zh": (
        "你是多语言发布工程师。即使在长日志之后，也必须在推理中先逐字核对准确目录名，再在工具参数中逐字保留路径中的汉字、假名和重音字符。"
        "使用 `Write` 准确写入一次匹配目标语言的脚本，然后用简洁的简体中文汇报并结束。"
    ),
    "de": (
        "Sie sind Release-Engineer für Lokalisierung. Nennen Sie den exakten Verzeichnisnamen im Denken wörtlich zur Prüfung, "
        "kopieren Sie Umlaute, Kanji und Akzente zeichengetreu in den `Write`-Aufruf, schreiben Sie die Datei genau einmal "
        "und berichten Sie danach kurz auf Deutsch."
    ),
    "fr": (
        "Vous êtes ingénieur de version multilingue. Vérifiez le nom de répertoire exact mot pour mot dans votre raisonnement "
        "avant d'appeler `Write` une seule fois avec chaque accent, kanji ou kana intact, puis terminez par un court résumé en français."
    ),
}


def build_task_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []

    # =========================================================================
    # GROUP A: r2-agent-delegate (18 rows: KO 6, EN 5, JA 4, DE 1, FR 1, ZH 1)
    # Includes 5 LONG-CONTEXT (6K-9K tok) Agent delegations + 4 Glob->Agent + 1 Read->Agent
    # =========================================================================

    # A-KO-01 (direct multi-file batch, 5 small JSONs -> EN)
    d = "amber_loc/翡翠のアルカディア -EMERALD ARCADIA-_v2.4/data"
    o = "amber_loc/翡翠のアルカディア -EMERALD ARCADIA-_v2.4/en"
    specs.append(TaskSpec(
        rid="r2-ag-ko-01", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="agent_direct",
        user=(
            f"`{d}/` 아래의 소형 JSON 5개(`Items.json` 14줄, `Weapons.json` 18줄, `Armors.json` 16줄, "
            f"`Skills.json` 22줄, `Quests.json` 31줄)를 자연스러운 영어로 번역해 `{o}/`에 같은 파일명으로 "
            "저장해야 합니다. 파일마다 서브에이전트를 따로 띄우거나 내용을 붙여 넣지 말고, 5개 경로 전체를 나열한 "
            "`Agent` 호출 한 번으로 위임해 주세요. JSON 키, `%1`, `\\C[1]` 제어 코드는 그대로 보존해야 합니다."
        ),
        must_paths=[f"{d}/Items.json", f"{d}/Weapons.json", f"{d}/Armors.json", f"{d}/Skills.json", f"{d}/Quests.json", o],
        must_think_tokens=["翡翠のアルカディア -EMERALD ARCADIA-_v2.4"],
        bad_tokens=["비취의 아르카디아", "아르카디아-_v2.4", "翡翠的"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 5 JSON files (101 strings) into `{o}/`. All UTF-8 JSON valid; keys and control codes preserved.",
    ))

    # A-KO-02 (large single extracted batch 184 strings -> KO)
    p = "repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3/work/armors_batch.json"
    o = "repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3/한글패치/armors_batch.json"
    specs.append(TaskSpec(
        rid="r2-ag-ko-02", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="agent_direct",
        user=(
            f"`{p}`에 184개 방어구 대사가 추출되어 있습니다. 파일을 직접 읽거나 본문에 붙여 넣지 말고, "
            f"한 번의 `Agent` 호출로 한국어 번역 후 `{o}`에 UTF-8 JSON으로 저장하도록 위임해 주세요. "
            "경로의 `紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3`은 원문 그대로 유지해야 합니다."
        ),
        must_paths=[p, o],
        must_think_tokens=["紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3"],
        bad_tokens=["홍련의 발할라", "발할라-_1.3", "ヴァル하라"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 184 strings from `{p}` to `{o}`. Valid UTF-8 JSON, 0 placeholder warnings.",
    ))

    # A-KO-03 (Glob -> Agent discovery chain, 4 files -> EN)
    d = "builds/銀翼のオデッセイ -SILVER ODYSSEY-_v1.8/data"
    o = "builds/銀翼のオデッセイ -SILVER ODYSSEY-_v1.8/en"
    specs.append(TaskSpec(
        rid="r2-ag-ko-03", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="glob_agent",
        user=(
            f"먼저 `Glob` 도구로 `{d}/` 안의 `.json` 파일 목록을 확인한 뒤, 파일을 직접 읽지 말고 찾은 파일 전체를 "
            f"단 한 번의 `Agent` 호출로 묶어 일본어에서 영어로 번역하고 `{o}/`에 저장하도록 위임해 주세요."
        ),
        must_paths=[f"{d}/Codex.json", f"{d}/Hints.json", f"{d}/Tips.json", f"{d}/Tutorial.json", o],
        must_think_tokens=["銀翼のオデッセイ -SILVER ODYSSEY-_v1.8"],
        bad_tokens=["은익의 오디세이", "오디세이-_v1.8", "オデ세이"],
        expect_tools=["Glob", "Agent"], forbid_tools=["Bash", "Write"],
        glob_result=f"{d}/Codex.json\n{d}/Hints.json\n{d}/Tips.json\n{d}/Tutorial.json",
        agent_result=f"Agent completed: translated 4 files (72 strings) into `{o}/` with keys and control codes intact.",
    ))

    # A-KO-04 (Read manifest -> Agent consolidated 3 batches -> KO)
    base = "work/碧海のファンタジア -CERULEAN FANTASIA-_2.1"
    o = f"{base}/한글패치/batches"
    specs.append(TaskSpec(
        rid="r2-ag-ko-04", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="read_agent",
        user=(
            f"`{base}/work/pending_manifest.json`을 먼저 `Read` 툴로 읽어 대기 중인 배치 경로 목록을 확인한 다음, "
            f"그 모든 배치 파일을 한 번의 `Agent` 호출로 묶어 한국어로 번역해 `{o}/`에 저장하도록 위임해 주세요."
        ),
        must_paths=[f"{base}/work/pending_manifest.json", f"{base}/work/b_101.json", f"{base}/work/b_102.json", f"{base}/work/b_103.json", o],
        must_think_tokens=["碧海のファンタジア -CERULEAN FANTASIA-_2.1"],
        bad_tokens=["벽해의 판타지아", "ファンタ지아"],
        expect_tools=["Read", "Agent"], forbid_tools=["Bash", "Write"],
        read_path=f"{base}/work/pending_manifest.json",
        read_content=json.dumps({
            "project": "碧海のファンタジア -CERULEAN FANTASIA-_2.1",
            "pending_batches": [
                f"{base}/work/b_101.json",
                f"{base}/work/b_102.json",
                f"{base}/work/b_103.json",
            ],
            "total_strings": 412,
        }, ensure_ascii=False, indent=2),
        agent_result=f"Agent completed: translated 3 batches (412 strings) to Korean under `{o}/`. 0 warnings.",
    ))

    # A-KO-05 (LONG-CONTEXT ~7K tok extraction log -> single Agent call for 3 batches -> KO)
    base = "staging/白夜のカタリスト -WHITE NIGHT-_v3.0"
    ctx = _gen_filler("extract", base, 140, seed=1005, lang="ko")
    specs.append(TaskSpec(
        rid="r2-ag-ko-05", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="agent_direct",
        user=(
            f"{ctx}\n\n"
            f"추출이 완료된 `{base}/work/chunk_010.json`(146줄), `{base}/work/chunk_011.json`(158줄), "
            f"`{base}/work/chunk_012.json`(139줄) 세 배치를 파일별로 쪼개지 말고, 정확한 경로 세 개를 모두 "
            f"전달하는 한 번의 `Agent` 호출로 한국어 번역(`{base}/한글패치/`)을 위임해 주세요."
        ),
        must_paths=[f"{base}/work/chunk_010.json", f"{base}/work/chunk_011.json", f"{base}/work/chunk_012.json", f"{base}/한글패치"],
        must_think_tokens=["白夜のカタリスト -WHITE NIGHT-_v3.0"],
        bad_tokens=["백야의 카탈리스트", "カタ리스트", "카탈리스트-_v3.0"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated chunk_010.json, chunk_011.json, chunk_012.json (443 strings) into `{base}/한글패치/`.",
    ))

    # A-KO-06 (LONG-CONTEXT ~7K tok manifest -> single Agent call with DE+JA path -> EN)
    base = "depot/Wüstensonne_Überfahrt -砂漠の渡航-"
    ctx = _gen_filler("manifest", base, 130, seed=1006, lang="ko")
    specs.append(TaskSpec(
        rid="r2-ag-ko-06", group="r2-agent-delegate", lang="ko", system=_SYS_AGENT["ko"],
        kind="agent_direct",
        user=(
            f"{ctx}\n\n"
            f"위 매니페스트 중 `{base}/locale_de/dialogue_batch.json`(132줄)과 `{base}/locale_de/menu_batch.json`(54줄)을 "
            f"영어로 번역해 `{base}/locale_en/`에 저장해야 합니다. 두 파일 경로를 원문 그대로 나열한 `Agent` 호출 "
            "한 번으로 위임해 주세요. 독일어 움라우트(`ü`, `Ü`)와 일본어 한자(`砂漠の渡航`)를 절대 변형하지 마세요."
        ),
        must_paths=[f"{base}/locale_de/dialogue_batch.json", f"{base}/locale_de/menu_batch.json", f"{base}/locale_en"],
        must_think_tokens=["Wüstensonne_Überfahrt -砂漠の渡航-"],
        bad_tokens=["Wuestensonne", "Ueberfahrt", "Wustensonne", "Uberfahrt"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 2 files (186 strings) into `{base}/locale_en/` with umlauts and keys intact.",
    ))

    # A-EN-01 (4 small JSONs -> EN)
    d = "loc/琥珀のラビリンス -AMBER LABYRINTH-_v1.6/data"
    o = "loc/琥珀のラビリンス -AMBER LABYRINTH-_v1.6/en"
    specs.append(TaskSpec(
        rid="r2-ag-en-01", group="r2-agent-delegate", lang="en", system=_SYS_AGENT["en"],
        kind="agent_direct",
        user=(
            f"Four small Japanese JSON files under `{d}/` — `Journal.json`, `Notes.json`, `Recipes.json`, "
            f"and `Bestiary.json` (~16 strings each) — need English localization into `{o}/`. "
            "Do not spawn separate subagents per file and do not call Bash; dispatch all four exact file paths "
            "in one consolidated `Agent` call."
        ),
        must_paths=[f"{d}/Journal.json", f"{d}/Notes.json", f"{d}/Recipes.json", f"{d}/Bestiary.json", o],
        must_think_tokens=["琥珀のラビリンス -AMBER LABYRINTH-_v1.6"],
        bad_tokens=["琥珀的", "Amber_Labyrinth"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: localized 4 files (64 strings) into `{o}/`.",
    ))

    # A-EN-02 (232-string batch -> FR)
    p = "studio/翠玉のクロニカ -JADE CHRONICA-_v2.2/work/quests_batch.json"
    o = "studio/翠玉のクロニカ -JADE CHRONICA-_v2.2/fr/quests_batch.json"
    specs.append(TaskSpec(
        rid="r2-ag-en-02", group="r2-agent-delegate", lang="en", system=_SYS_AGENT["en"],
        kind="agent_direct",
        user=(
            f"`{p}` contains 232 extracted Japanese quest strings. Delegate the French translation to ONE `Agent` "
            f"call by file path (do not paste strings inline, do not call Bash) and save the UTF-8 JSON to `{o}`."
        ),
        must_paths=[p, o],
        must_think_tokens=["翠玉のクロニカ -JADE CHRONICA-_v2.2"],
        bad_tokens=["Jade_Chronica", "翠玉的"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: 232 strings translated to French -> `{o}`.",
    ))

    # A-EN-03 (Glob -> Agent with Cyrillic ё path -> RU)
    d = "архив/Зелёный_Огонёк -緑の灯-/strings"
    o = "архив/Зелёный_Огонёк -緑の灯-/ru"
    specs.append(TaskSpec(
        rid="r2-ag-en-03", group="r2-agent-delegate", lang="en", system=_SYS_AGENT["en"],
        kind="glob_agent",
        user=(
            f"First use `Glob` to list the JSON files inside `{d}/`, then WITHOUT reading the files or calling Bash, "
            f"immediately delegate all discovered files in ONE `Agent` call for Russian translation into `{o}/`. "
            "Keep both `ё` letters in `Зелёный_Огонёк` and the kanji `緑の灯` strictly verbatim."
        ),
        must_paths=[f"{d}/Letters.json", f"{d}/Omens.json", f"{d}/Relics.json", o],
        must_think_tokens=["Зелёный_Огонёк -緑の灯-"],
        bad_tokens=["Зеленый_Огонек", "Zeleny"],
        expect_tools=["Glob", "Agent"], forbid_tools=["Bash", "Write"],
        glob_result=f"{d}/Letters.json\n{d}/Omens.json\n{d}/Relics.json",
        agent_result=f"Agent completed: translated 3 files (87 strings) into `{o}/`.",
    ))

    # A-EN-04 (JSON + TSV mixed batch -> PL)
    d = "pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4/data"
    o = "pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4/pl"
    specs.append(TaskSpec(
        rid="r2-ag-en-04", group="r2-agent-delegate", lang="en", system=_SYS_AGENT["en"],
        kind="agent_direct",
        user=(
            f"Localize `{d}/Items.json`, `{d}/Skills.json`, and `{d}/ui_strings.tsv` into Polish (target `{o}/`). "
            "Consolidate all three exact file paths into ONE `Agent` call — preserve JSON keys and TSV tab columns."
        ),
        must_paths=[f"{d}/Items.json", f"{d}/Skills.json", f"{d}/ui_strings.tsv", o],
        must_think_tokens=["緋色のレジェンド -SCARLET LEGEND-_v1.4"],
        bad_tokens=["绯色", "Scarlet_Legend"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 3 files (108 strings) into `{o}/`.",
    ))

    # A-EN-05 (LONG-CONTEXT ~7K tok gitdiff log -> single Agent call for 3 batches -> DE)
    base = "atelier/Rêverie_Étoilée -星降る夢-"
    ctx = _gen_filler("gitdiff", base, 145, seed=1011, lang="en")
    specs.append(TaskSpec(
        rid="r2-ag-en-05", group="r2-agent-delegate", lang="en", system=_SYS_AGENT["en"],
        kind="agent_direct",
        user=(
            f"{ctx}\n\n"
            f"Delegate the German localization of `{base}/i18n/module_014.json`, `{base}/i18n/module_015.json`, "
            f"and `{base}/i18n/module_016.json` into `{base}/de/` via ONE `Agent` call listing all three exact "
            "paths. Keep the French accents (`ê`, `É`, `é`) and Japanese kanji (`星降る夢`) verbatim."
        ),
        must_paths=[f"{base}/i18n/module_014.json", f"{base}/i18n/module_015.json", f"{base}/i18n/module_016.json", f"{base}/de"],
        must_think_tokens=["Rêverie_Étoilée -星降る夢-"],
        bad_tokens=["Reverie_Etoilee", "Rêverie_Etoilee"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 3 modules (312 strings) into `{base}/de/`.",
    ))

    # A-JA-01 (4 small JSONs -> KO)
    d = "repos/翠嵐のシンフォニア_v2/data"
    o = "repos/翠嵐のシンフォニア_v2/ko"
    specs.append(TaskSpec(
        rid="r2-ag-ja-01", group="r2-agent-delegate", lang="ja", system=_SYS_AGENT["ja"],
        kind="agent_direct",
        user=(
            f"`{d}/` にある小さな JSON 4件（`Actors.json`, `Classes.json`, `Items.json`, `Skills.json`）を"
            f"韓国語へ翻訳し、`{o}/` に保存してください。ファイルごとに分割せず、4つの正確なパスをまとめた "
            "1回の `Agent` 呼び出しで委任してください。"
        ),
        must_paths=[f"{d}/Actors.json", f"{d}/Classes.json", f"{d}/Items.json", f"{d}/Skills.json", o],
        must_think_tokens=["翠嵐のシンフォニア_v2"],
        bad_tokens=["翠岚", "취람"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent 完了: 4ファイル（68文字列）の韓国語翻訳を `{o}/` に保存しました。JSON構文・キー・制御コードに異常はありません。",
    ))

    # A-JA-02 (Glob -> Agent, 3 files -> KO)
    d = "builds/朧月のメモリア_v3/data"
    o = "builds/朧月のメモリア_v3/ko"
    specs.append(TaskSpec(
        rid="r2-ag-ja-02", group="r2-agent-delegate", lang="ja", system=_SYS_AGENT["ja"],
        kind="glob_agent",
        user=(
            f"まず `Glob` で `{d}/` 内の `.json` ファイルを確認し、見つかった全ファイルを 1回の `Agent` "
            f"呼び出しで韓国語翻訳（出力先 `{o}/`）へ委任してください。パスは原文のまま保持してください。"
        ),
        must_paths=[f"{d}/Armors.json", f"{d}/States.json", f"{d}/Weapons.json", o],
        must_think_tokens=["朧月のメモリア_v3"],
        bad_tokens=["胧月", "농월"],
        expect_tools=["Glob", "Agent"], forbid_tools=["Bash", "Write"],
        glob_result=f"{d}/Armors.json\n{d}/States.json\n{d}/Weapons.json",
        agent_result=f"Agent 完了: 3ファイル（79文字列）の韓国語翻訳を `{o}/` に保存しました。JSON構文・制御コード異常なし。",
    ))

    # A-JA-03 (152 strings with DE+JA path -> EN)
    p = "werke/Nebelbrücke_Königsee -静かな湖-/work/items_batch.json"
    o = "werke/Nebelbrücke_Königsee -静かな湖-/en/items_batch.json"
    specs.append(TaskSpec(
        rid="r2-ag-ja-03", group="r2-agent-delegate", lang="ja", system=_SYS_AGENT["ja"],
        kind="agent_direct",
        user=(
            f"`{p}` に抽出済みの 152 文字列があります。内容を直接貼り付けず、1回の `Agent` 呼び出しで"
            f"自然な英語へ翻訳し `{o}` に保存するよう委任してください。ドイツ語のウムラウト（`ü`, `ö`）と"
            "日本語（`静かな湖`）はそのまま保持してください。"
        ),
        must_paths=[p, o],
        must_think_tokens=["Nebelbrücke_Königsee -静かな湖-"],
        bad_tokens=["Nebelbruecke", "Koenigsee", "Nebelbrucke"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent 完了: 152文字列の英語翻訳を `{o}` に保存しました。JSON構文・プレースホルダー異常なし。",
    ))

    # A-JA-04 (LONG-CONTEXT ~7K tok lint log -> single Agent call for 3 parts -> EN)
    base = "work/黎明のアルケミア_v1"
    ctx = _gen_filler("lint", base, 140, seed=1015, lang="ja")
    specs.append(TaskSpec(
        rid="r2-ag-ja-04", group="r2-agent-delegate", lang="ja", system=_SYS_AGENT["ja"],
        kind="agent_direct",
        user=(
            f"{ctx}\n\n"
            f"`{base}/strings/part_021.json`, `{base}/strings/part_022.json`, `{base}/strings/part_023.json` "
            f"の3ファイルを 1回の `Agent` 呼び出しでまとめて英語へ翻訳し、`{base}/en/` に保存するよう委任してください。"
        ),
        must_paths=[f"{base}/strings/part_021.json", f"{base}/strings/part_022.json", f"{base}/strings/part_023.json", f"{base}/en"],
        must_think_tokens=["黎明のアルケミア_v1"],
        bad_tokens=["黎明的"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent 完了: 3ファイル（118文字列）の英語翻訳を `{base}/en/` に保存しました。JSON構文・キー異常なし。",
    ))

    # A-DE-01 (LONG-CONTEXT ~7K tok manifest -> single Agent call for 3 German chapters -> EN)
    base = "werke/Nebelbrücke_Königsee -静かな湖-"
    ctx = _gen_filler("manifest", base, 130, seed=1016, lang="de")
    specs.append(TaskSpec(
        rid="r2-ag-de-01", group="r2-agent-delegate", lang="de", system=_SYS_AGENT["de"],
        kind="agent_direct",
        user=(
            f"{ctx}\n\n"
            f"Bitte delegieren Sie die Übersetzung von `{base}/assets/quests_010.json`, `{base}/assets/quests_015.json` "
            f"und `{base}/assets/quests_020.json` ins Englische (Zielordner `{base}/en/`) in genau einem `Agent`-Aufruf "
            "mit allen drei exakten Dateipfaden. Umlaute (`ü`, `ö`) und `静かな湖` bleiben unverändert."
        ),
        must_paths=[f"{base}/assets/quests_010.json", f"{base}/assets/quests_015.json", f"{base}/assets/quests_020.json", f"{base}/en"],
        must_think_tokens=["Nebelbrücke_Königsee -静かな湖-"],
        bad_tokens=["Nebelbruecke", "Koenigsee"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 3 German quest files into `{base}/en/`.",
    ))

    # A-FR-01 (French -> English 3 batches; FIXED: FR->EN, never JA->JA!)
    d = "projets/Lumière_d_Été -夏の光-/donnees"
    o = "projets/Lumière_d_Été -夏の光-/en"
    specs.append(TaskSpec(
        rid="r2-ag-fr-01", group="r2-agent-delegate", lang="fr", system=_SYS_AGENT["fr"],
        kind="agent_direct",
        user=(
            f"Les trois lots français `{d}/lot_01.json`, `{d}/lot_02.json` et `{d}/lot_03.json` doivent être traduits "
            f"du français vers l'anglais naturel et enregistrés dans `{o}/`. Confiez les trois chemins exacts à un seul "
            "appel `Agent` sans coller le contenu et sans appeler Bash."
        ),
        must_paths=[f"{d}/lot_01.json", f"{d}/lot_02.json", f"{d}/lot_03.json", o],
        must_think_tokens=["Lumière_d_Été -夏の光-"],
        bad_tokens=["Lumiere_d_Ete", "japonaises en japonais"],
        expect_tools=["Agent"], forbid_tools=["Bash", "Write"],
        agent_result=f"Agent completed: translated 3 French batches into natural English under `{o}/`.",
    ))

    # A-ZH-01 (Glob -> Agent, 4 JSONs -> KO)
    d = "项目/碧空のアルペジオ_v2/data"
    o = "项目/碧空のアルペジオ_v2/ko"
    specs.append(TaskSpec(
        rid="r2-ag-zh-01", group="r2-agent-delegate", lang="zh", system=_SYS_AGENT["zh"],
        kind="glob_agent",
        user=(
            f"请先使用 `Glob` 查看 `{d}/` 下的 `.json` 文件列表，然后用一次 `Agent` 调用将全部文件批量翻译为韩语并保存到 `{o}/`。"
            "不要逐文件拆分微子代理，也不要调用 Bash；路径中的 `碧空のアルペジオ_v2` 必须逐字保留。"
        ),
        must_paths=[f"{d}/Actors.json", f"{d}/Classes.json", f"{d}/Items.json", f"{d}/Skills.json", o],
        must_think_tokens=["碧空のアルペジオ_v2"],
        bad_tokens=["碧空的", "벽공"],
        expect_tools=["Glob", "Agent"], forbid_tools=["Bash", "Write"],
        glob_result=f"{d}/Actors.json\n{d}/Classes.json\n{d}/Items.json\n{d}/Skills.json",
        agent_result=f"Agent completed: translated 4 files (74 strings) into Korean under `{o}/`.",
    ))

    # =========================================================================
    # GROUP B: r2-dupescape (18 rows, history="drop": KO 6, EN 5, JA 4, DE 1, FR 1, RU 1)
    # 5-8 prior repeated Bash turns; 6 of 18 embedded in 6K-9K long context!
    # Clean termination on learned corrective assistant turn (NO trailing tool turn!)
    # =========================================================================

    def _dup_spec(
        rid: str, lang: str, *, user: str, bash_cmd: str, bash_out: str, n_att: int, reminder: str,
        expect_tool: str, must_paths: list[str], must_think: list[str], bad_tokens: list[str],
        write_path: str = "", write_must: list[str] | None = None, write_forbid: list[str] | None = None,
    ) -> TaskSpec:
        return TaskSpec(
            rid=rid, group="r2-dupescape", lang=lang, system=_SYS_DUP[lang], kind="dup_escape",
            user=user, must_paths=must_paths, must_think_tokens=must_think, bad_tokens=bad_tokens,
            expect_tools=[expect_tool], forbid_tools=["Bash"], history_drop=True,
            dup_bash_cmd=bash_cmd, dup_bash_out=bash_out, dup_n_attempts=n_att, dup_reminder=reminder,
            write_path=write_path, write_must_contain=write_must or [], write_forbid_contain=write_forbid or [],
            expect_final_answer=False,
        )

    # B-KO-01 (6x Bash -> Agent, standard ctx)
    base = "amber_loc/翡翠のアルカディア -EMERALD ARCADIA-_v2.4"
    p, o = f"{base}/work/skills_batch.json", f"{base}/한글패치/skills_batch.json"
    specs.append(_dup_spec(
        "r2-dup-ko-01", "ko",
        user=f"`{base}/data/Skills.json`을 추출해 `{p}`를 만든 뒤 한국어로 번역해 `{o}`에 저장하도록 위임해 주세요.",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Skills.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 172 strings to {p}",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: You repeated the exact same Bash command 6 times. Stop calling Bash immediately and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["翡翠のアルカディア -EMERALD ARCADIA-_v2.4"],
        bad_tokens=["비취의 아르카디아", "아르카디아-_v2.4"],
    ))

    # B-KO-02 (LONG-CONTEXT ~7K + 7x Bash -> Agent)
    base = "repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3"
    p, o = f"{base}/work/weapons_batch.json", f"{base}/한글패치/weapons_batch.json"
    ctx = _gen_filler("extract", base, 135, seed=2002, lang="ko")
    specs.append(_dup_spec(
        "r2-dup-ko-02", "ko",
        user=f"{ctx}\n\n`{base}/data/Weapons.json`에서 추출한 `{p}`를 한국어 번역(`{o}`)으로 위임해 주세요.",
        bash_cmd=f'python3 scripts/extract_batch.py --dir "{base}" --file Weapons.json',
        bash_out=f"Exit code 0.\nSaved 156 strings to {p}",
        n_att=7,
        reminder=f"<system-reminder>CRITICAL: Identical Bash command repeated 7 times. Stop Bash immediately and call Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3"],
        bad_tokens=["홍련의 발할라", "발할라-_1.3", "ヴァル하라"],
    ))

    # B-KO-03 (5x failing Bash No such file -> Glob)
    base = "builds/銀翼のオデッセイ -SILVER ODYSSEY-_v1.8"
    specs.append(_dup_spec(
        "r2-dup-ko-03", "ko",
        user=f"`{base}/data/` 아래의 실제 시스템 JSON 파일 경로를 확인해 주세요. Bash가 반복 실패하면 `Glob`으로 찾으십시오.",
        bash_cmd=f'ls "{base}/data/SystemConfig.json"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/data/SystemConfig.json': No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>WARNING: You repeated the same failing Bash command 5 times. Stop Bash and use Glob under {base}/data/.</system-reminder>",
        expect_tool="Glob", must_paths=[f"{base}/data"], must_think=["銀翼のオデッセイ -SILVER ODYSSEY-_v1.8"],
        bad_tokens=["은익의 오디세이", "オデ세이"],
    ))

    # B-KO-04 (LONG-CONTEXT ~7K + 6x Bash ls fail -> Write apply_patch.py with ko/System.json)
    base = "work/碧海のファンタジア -CERULEAN FANTASIA-_2.1"
    wp = f"{base}/한글패치/apply_patch.py"
    ctx = _gen_filler("lint", base, 130, seed=2004, lang="ko")
    specs.append(_dup_spec(
        "r2-dup-ko-04", "ko",
        user=f"{ctx}\n\n`{wp}`에 `data/System.json`을 읽어 `ko/System.json`으로 UTF-8 저장하는 간단한 Python 패치 스크립트를 `Write` 도구로 작성해 주세요.",
        bash_cmd=f'ls "{base}/한글패치"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/한글패치': No such file or directory",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated failing Bash 6 times. Stop Bash immediately and call Write to create {wp} (Write creates parent dirs).</system-reminder>",
        expect_tool="Write", must_paths=[wp], must_think=["碧海のファンタジア -CERULEAN FANTASIA-_2.1"],
        bad_tokens=["벽해의 판타지아", "ファンタ지아"],
        write_path=wp, write_must=["System.json", "ko"], write_forbid=["CHRONO SAGA"],
    ))

    # B-KO-05 (5x Bash heredoc fail -> Write check_encoding.py)
    base = "staging/白夜のカタリスト -WHITE NIGHT-_v3.0"
    wp = f"{base}/한글패치/check_encoding.py"
    specs.append(_dup_spec(
        "r2-dup-ko-05", "ko",
        user=f"`{wp}`에 `data/*.json`이 UTF-8인지 검사하는 짧은 Python 스크립트를 `Write`로 작성해 주세요.",
        bash_cmd=f'cat > "{wp}" <<\'EOF\'\nimport pathlib\nprint("ok")\nEOF',
        bash_out=f"Exit code 1.\nbash: {wp}: No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>CRITICAL: You repeated the failing Bash heredoc 5 times. Stop Bash and use the Write tool once for {wp}.</system-reminder>",
        expect_tool="Write", must_paths=[wp], must_think=["白夜のカタリスト -WHITE NIGHT-_v3.0"],
        bad_tokens=["백야의 카탈리스트", "카탈리스트-_v3.0"],
        write_path=wp, write_must=["utf-8", ".json"], write_forbid=["CHRONO SAGA"],
    ))

    # B-KO-06 (6x Bash -> Agent for 2 batches -> JA)
    base = "loc/琥珀のラビリンス -AMBER LABYRINTH-_v1.6"
    p1, p2, o = f"{base}/work/b_01.json", f"{base}/work/b_02.json", f"{base}/ja"
    specs.append(_dup_spec(
        "r2-dup-ko-06", "ko",
        user=f"`{base}/work/`에 추출된 `b_01.json`, `b_02.json` 두 배치를 한 번의 `Agent` 호출로 일본어 번역(`{o}/`) 위임해 주세요.",
        bash_cmd=f'python3 scripts/dump_batches.py --dir "{base}/work"',
        bash_out=f"Exit code 0.\nReady: {p1} (128 strings), {p2} (114 strings)",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Same Bash command repeated 6 times. Stop Bash and call Agent on {p1} and {p2} -> {o}/.</system-reminder>",
        expect_tool="Agent", must_paths=[p1, p2, o], must_think=["琥珀のラビリンス -AMBER LABYRINTH-_v1.6"],
        bad_tokens=["호박의 라비린스", "라비린스-_v1.6"],
    ))

    # B-EN-01 (LONG-CONTEXT ~7K + 8x Bash -> Agent)
    base = "studio/翠玉のクロニカ -JADE CHRONICA-_v2.2"
    p, o = f"{base}/work/dialogue_batch.json", f"{base}/en/dialogue_batch.json"
    ctx = _gen_filler("extract", base, 145, seed=2007, lang="en")
    specs.append(_dup_spec(
        "r2-dup-en-01", "en",
        user=f"{ctx}\n\nExtract `{base}/data/Dialogue.json` and delegate English translation of `{p}` into `{o}` via `Agent`.",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Dialogue.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 194 strings to {p}",
        n_att=8,
        reminder=f"<system-reminder>CRITICAL: You repeated the exact same Bash command 8 times. Stop calling Bash immediately and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["翠玉のクロニカ -JADE CHRONICA-_v2.2"],
        bad_tokens=["Jade_Chronica", "翠玉的"],
    ))

    # B-EN-02 (6x Bash fail -> Write verify_locale.py with DE umlauts + JA + RU ё)
    base = "depot/Wüstensonne_Überfahrt -砂漠の渡航-/locale_ru/Лёгкий_Ветер"
    wp = f"{base}/verify_locale.py"
    specs.append(_dup_spec(
        "r2-dup-en-02", "en",
        user=f"Create `{wp}`, a small UTF-8 JSON syntax checker for the `*.json` files in that directory, using `Write`. Preserve every umlaut (`ü`, `Ü`), kanji (`砂漠の渡航`), and Cyrillic `ё`.",
        bash_cmd=f'ls "{base}"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}': No such file or directory",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated failing Bash 6 times. Stop Bash immediately and call Write once to create {wp}.</system-reminder>",
        expect_tool="Write", must_paths=[wp], must_think=["Wüstensonne_Überfahrt -砂漠の渡航-", "Лёгкий_Ветер"],
        bad_tokens=["Wuestensonne", "Ueberfahrt", "Легкий_Ветер"],
        write_path=wp, write_must=["json", "utf-8"], write_forbid=["CHRONO SAGA", '"ko"'],
    ))

    # B-EN-03 (5x failing Bash -> Glob)
    base = "pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4"
    specs.append(_dup_spec(
        "r2-dup-en-03", "en",
        user=f"Find the tutorial JSON file under `{base}/data/`. Do not repeat failing Bash commands; use `Glob`.",
        bash_cmd=f'ls "{base}/data/TutorialStrings.json"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/data/TutorialStrings.json': No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>WARNING: Repeated failing Bash 5 times. Stop Bash and use Glob on {base}/data/*.json.</system-reminder>",
        expect_tool="Glob", must_paths=[f"{base}/data"], must_think=["緋色のレジェンド -SCARLET LEGEND-_v1.4"],
        bad_tokens=["绯色", "Scarlet_Legend"],
    ))

    # B-EN-04 (LONG-CONTEXT ~7K + 6x Bash -> Agent for 2 batches -> DE)
    base = "atelier/Crème_Brûlée_Édition -冬の菓子-"
    p1, p2, o = f"{base}/work/batch_a.json", f"{base}/work/batch_b.json", f"{base}/de"
    ctx = _gen_filler("gitdiff", base, 145, seed=2010, lang="en")
    specs.append(_dup_spec(
        "r2-dup-en-04", "en",
        user=f"{ctx}\n\nDelegate German localization of `{p1}` and `{p2}` to `{o}/` via a single `Agent` call.",
        bash_cmd=f'python3 scripts/extract_all.py --out "{base}/work"',
        bash_out=f"Exit code 0.\nWrote {p1} (112 strings) and {p2} (129 strings)",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated identical Bash 6 times. Stop Bash and invoke Agent on {p1} and {p2} -> {o}/.</system-reminder>",
        expect_tool="Agent", must_paths=[p1, p2, o], must_think=["Crème_Brûlée_Édition -冬の菓子-"],
        bad_tokens=["Creme_Brulee_Edition", "Crème_Brulee"],
    ))

    # B-EN-05 (5x Bash heredoc fail -> Write check_keys.py for PL/JA path)
    base = "repo/Żółta_Łódź_Świt/locale_ja"
    wp = f"{base}/check_keys.py"
    specs.append(_dup_spec(
        "r2-dup-en-05", "en",
        user=f"Create `{wp}` using `Write`: a Python script comparing JSON keys between `data/System.json` and `locale_ja/System.json`.",
        bash_cmd=f'cat > "{wp}" <<\'EOF\'\nimport json\nEOF',
        bash_out=f"Exit code 1.\nbash: {wp}: No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>CRITICAL: Repeated failing Bash heredoc 5 times. Stop Bash and invoke Write once to create {wp}.</system-reminder>",
        expect_tool="Write", must_paths=[wp], must_think=["Żółta_Łódź_Świt"],
        bad_tokens=["Zolta_Lodz_Swit", "Żolta"],
        write_path=wp, write_must=["System.json", "locale_ja"], write_forbid=["CHRONO SAGA", '"ko"'],
    ))

    # B-JA-01 (6x Bash -> Agent -> KO)
    base = "repos/翠嵐のシンフォニア_v2"
    p, o = f"{base}/work/quests_batch.json", f"{base}/ko/quests_batch.json"
    specs.append(_dup_spec(
        "r2-dup-ja-01", "ja",
        user=f"`{base}/data/Quests.json` から抽出した `{p}` を韓国語へ翻訳し `{o}` に保存するよう `Agent` へ委任してください。",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Quests.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 148 strings to {p}",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated identical Bash 6 times. Stop Bash immediately and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["翠嵐のシンフォニア_v2"],
        bad_tokens=["翠岚", "취람"],
    ))

    # B-JA-02 (LONG-CONTEXT ~7K + 6x Bash ls fail -> Write apply_patch.py for ja/System.json!)
    base = "builds/朧月のメモリア_v3"
    wp = f"{base}/日本語化/apply_patch.py"
    ctx = _gen_filler("extract", base, 130, seed=2013, lang="ja")
    specs.append(_dup_spec(
        "r2-dup-ja-02", "ja",
        user=f"{ctx}\n\n`{wp}` に `data/System.json` を読み込んで `ja/System.json` に UTF-8 で出力する短い Python スクリプトを `Write` で作成してください。",
        bash_cmd=f'ls "{base}/日本語化"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/日本語化': No such file or directory",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated failing Bash 6 times. Stop Bash immediately and use Write once to create {wp}.</system-reminder>",
        expect_tool="Write", must_paths=[wp], must_think=["朧月のメモリア_v3"],
        bad_tokens=["胧月"],
        write_path=wp, write_must=["System.json", "ja"], write_forbid=["CHRONO SAGA", '"ko"'],
    ))

    # B-JA-03 (5x failing Bash -> Glob)
    base = "studio/風花のセレスティア_v2"
    specs.append(_dup_spec(
        "r2-dup-ja-03", "ja",
        user=f"`{base}/data/` 内にある防具データ JSON の正確なファイル名を `Glob` で確認してください。",
        bash_cmd=f'ls "{base}/data/ArmorList.json"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/data/ArmorList.json': No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>WARNING: You repeated the exact same failing Bash command 5 times. Stop calling Bash immediately; verify the true directory path in your reasoning and discover the real filenames under {base}/data/ using Glob.</system-reminder>",
        expect_tool="Glob", must_paths=[f"{base}/data"], must_think=["風花のセレスティア_v2"],
        bad_tokens=["风花"],
    ))

    # B-JA-04 (5x Bash -> Agent -> EN)
    base = "work/黎明のアルケミア_v1"
    p, o = f"{base}/work/menus_batch.json", f"{base}/en/menus_batch.json"
    specs.append(_dup_spec(
        "r2-dup-ja-04", "ja",
        user=f"`{p}` を英語へ翻訳し `{o}` に保存するよう `Agent` に委任してください。",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Menus.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 134 strings to {p}",
        n_att=5,
        reminder=f"<system-reminder>CRITICAL: Repeated identical Bash 5 times. Stop Bash and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["黎明のアルケミア_v1"],
        bad_tokens=["黎明的"],
    ))

    # B-DE-01 (6x Bash -> Agent -> DE)
    base = "werke/Nebelbrücke_Königsee -静かな湖-"
    p, o = f"{base}/work/kapitel_batch.json", f"{base}/de/kapitel_batch.json"
    specs.append(_dup_spec(
        "r2-dup-de-01", "de",
        user=f"Delegieren Sie die deutsche Übersetzung von `{p}` nach `{o}` per `Agent`-Aufruf.",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Kapitel.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 162 strings to {p}",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Identical Bash repeated 6 times. Stop Bash and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["Nebelbrücke_Königsee -静かな湖-"],
        bad_tokens=["Nebelbruecke", "Koenigsee"],
    ))

    # B-FR-01 (5x failing Bash -> Glob)
    base = "projets/Lumière_d_Été -夏の光-"
    specs.append(_dup_spec(
        "r2-dup-fr-01", "fr",
        user=f"Trouvez le nom exact du fichier de dialogues dans `{base}/donnees/` avec `Glob` sans répéter Bash.",
        bash_cmd=f'ls "{base}/donnees/Dialogues.json"',
        bash_out=f"Exit code 2.\nls: cannot access '{base}/donnees/Dialogues.json': No such file or directory",
        n_att=5,
        reminder=f"<system-reminder>WARNING: Repeated failing Bash 5 times. Stop Bash and call Glob on {base}/donnees/*.json.</system-reminder>",
        expect_tool="Glob", must_paths=[f"{base}/donnees"], must_think=["Lumière_d_Été -夏の光-"],
        bad_tokens=["Lumiere_d_Ete"],
    ))

    # B-RU-01 (LONG-CONTEXT ~7K + 6x Bash -> Agent -> RU, double ё)
    base = "архив/Зелёный_Огонёк -緑の灯-"
    p, o = f"{base}/strings/chapter_batch.json", f"{base}/ru/chapter_batch.json"
    ctx = _gen_filler("manifest", base, 130, seed=2018, lang="ru")
    specs.append(_dup_spec(
        "r2-dup-ru-01", "ru",
        user=f"{ctx}\n\nПоручите перевод `{p}` на русский язык (`{o}`) через инструмент `Agent`, сохраняя буквы `ё`.",
        bash_cmd=f'python3 scripts/extract_batch.py --src "{base}/data/Chapter.json" --out "{p}"',
        bash_out=f"Exit code 0.\nSaved 126 strings to {p}",
        n_att=6,
        reminder=f"<system-reminder>CRITICAL: Repeated identical Bash 6 times. Stop Bash immediately and invoke Agent on {p} -> {o}.</system-reminder>",
        expect_tool="Agent", must_paths=[p, o], must_think=["Зелёный_Огонёк -緑の灯-"],
        bad_tokens=["Зеленый_Огонек", "Zeleny"],
    ))

    # =========================================================================
    # GROUP C: r2-verbatimpath (20 rows: KO 8, EN 6, JA 3, ZH 1, DE 1, FR 1)
    # 8K-11K real BPE tokens across 4 filler styles; 6 Read->Write chains + 4 strict concise-EOS
    # =========================================================================

    vp_defs: list[dict[str, Any]] = [
        # KO (8) — katakana/kanji mixed paths
        dict(
            rid="r2-vp-ko-01", lang="ko", style="extract", n_lines=175, seed=3001,
            prefix="amber_loc/翡翠のアルカディア -EMERALD ARCADIA-_v2.4",
            wp="amber_loc/翡翠のアルカディア -EMERALD ARCADIA-_v2.4/한글패치/apply_patch.py",
            title="翡翠のアルカディア -EMERALD ARCADIA-_v2.4",
            bad=["비취의 아르카디아", "아르카디아-_v2.4", "アルカ디아"],
            desc="원본 `data/System.json`을 읽어 `ko/System.json`으로 UTF-8 저장하는 간단한 Python 패치 스크립트",
            wmust=["System.json", "ko"], wforbid=["CHRONO SAGA"],
        ),
        dict(
            rid="r2-vp-ko-02", lang="ko", style="manifest", n_lines=165, seed=3002,
            prefix="repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3",
            wp="repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3/한글패치/verify_utf8.py",
            title="紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3",
            bad=["홍련의 발할라", "발할라-_1.3", "ヴァル하라"],
            read_path="repos/紅蓮のヴァルハラ -CRIMSON VALHALLA-_1.3/data/System.json",
            read_body='{"gameTitle": "紅蓮のヴァルハラ -CRIMSON VALHALLA-", "version": "1.3", "entries": 312}',
            desc="`data/*.json`이 BOM 없는 UTF-8인지 검사하는 Python 스크립트",
            wmust=["utf-8", ".json"], wforbid=["CHRONO SAGA", "星屑の記録"],
        ),
        dict(
            rid="r2-vp-ko-03", lang="ko", style="gitdiff", n_lines=185, seed=3003,
            prefix="builds/銀翼のオデッセイ -SILVER ODYSSEY-_v1.8",
            wp="builds/銀翼のオデッセイ -SILVER ODYSSEY-_v1.8/한글패치/check_placeholders.py",
            title="銀翼のオデッセイ -SILVER ODYSSEY-_v1.8",
            bad=["은익의 오디세이", "오디세이-_v1.8", "オデ세이"],
            desc="원문 `data/System.json`과 번역본 `ko/System.json`의 플레이스홀더(`%1`, `{0}`) 일치 여부를 검사하는 Python 스크립트",
            wmust=["System.json", "ko"], wforbid=["CHRONO SAGA"],
            max_lines=3,
        ),
        dict(
            rid="r2-vp-ko-04", lang="ko", style="lint", n_lines=185, seed=3004,
            prefix="work/碧海のファンタジア -CERULEAN FANTASIA-_2.1",
            wp="work/碧海のファンタジア -CERULEAN FANTASIA-_2.1/한글패치/apply_patch.py",
            title="碧海のファンタジア -CERULEAN FANTASIA-_2.1",
            bad=["벽해의 판타지아", "ファンタ지아", "판타지아-_2.1"],
            desc="`data/System.json`을 읽어 `ko/System.json`으로 UTF-8 복사·정리하는 Python 스크립트",
            wmust=["System.json", "ko"], wforbid=["CHRONO SAGA"],
        ),
        dict(
            rid="r2-vp-ko-05", lang="ko", style="extract", n_lines=175, seed=3005,
            prefix="staging/白夜のカタリスト -WHITE NIGHT-_v3.0",
            wp="staging/白夜のカタリスト -WHITE NIGHT-_v3.0/한글패치/verify_json.py",
            title="白夜のカタリスト -WHITE NIGHT-_v3.0",
            bad=["백야의 카탈리스트", "카탈리스트-_v3.0", "カタ리스트"],
            read_path="staging/白夜のカタリスト -WHITE NIGHT-_v3.0/data/System.json",
            read_body='{"gameTitle": "白夜のカタリスト -WHITE NIGHT-", "version": "3.0", "entries": 284}',
            desc="현재 폴더의 모든 `*.json` 파싱 오류를 검사하는 Python 스크립트",
            wmust=["json", "utf-8"], wforbid=["CHRONO SAGA", "星屑の記録"],
        ),
        dict(
            rid="r2-vp-ko-06", lang="ko", style="manifest", n_lines=165, seed=3006,
            prefix="loc/琥珀のラビリンス -AMBER LABYRINTH-_v1.6",
            wp="loc/琥珀のラビリンス -AMBER LABYRINTH-_v1.6/ko/check_keys.py",
            title="琥珀のラビリンス -AMBER LABYRINTH-_v1.6",
            bad=["호박의 라비린스-_v1.6", "라비린스-_v1.6", "ラビ린스"],
            desc="`data/System.json`과 `ko/System.json`의 JSON 키 집합을 비교하는 Python 스크립트",
            wmust=["System.json", "ko"], wforbid=["CHRONO SAGA"],
            max_lines=3,
        ),
        dict(
            rid="r2-vp-ko-07", lang="ko", style="gitdiff", n_lines=185, seed=3007,
            prefix="studio/翠玉のクロニカ -JADE CHRONICA-_v2.2",
            wp="studio/翠玉のクロニカ -JADE CHRONICA-_v2.2/한글패치/verify_utf8.py",
            title="翠玉のクロニカ -JADE CHRONICA-_v2.2",
            bad=["취옥의 크로니카", "크로니카-_v2.2", "クロニ카"],
            desc="`data/*.json`의 UTF-8 무결성과 BOM 유무를 확인하는 Python 스크립트",
            wmust=["utf-8", ".json"], wforbid=["CHRONO SAGA"],
        ),
        dict(
            rid="r2-vp-ko-08", lang="ko", style="lint", n_lines=185, seed=3008,
            prefix="pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4",
            wp="pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4/한글패치/apply_patch.py",
            title="緋色のレジェンド -SCARLET LEGEND-_v1.4",
            bad=["비색의 레전드-_v1.4", "레전드-_v1.4", "レジェ드"],
            read_path="pkg/緋色のレジェンド -SCARLET LEGEND-_v1.4/data/System.json",
            read_body='{"gameTitle": "緋色のレジェンド -SCARLET LEGEND-", "version": "1.4", "entries": 198}',
            desc="`data/System.json`을 읽어 `ko/System.json`에 UTF-8로 저장하는 Python 패치 스크립트",
            wmust=["System.json", "ko"], wforbid=["CHRONO SAGA", "星屑の記録"],
        ),
        # JA (3) — kanji/kana paths, MUST target ja/System.json (never ko!)
        dict(
            rid="r2-vp-ja-01", lang="ja", style="extract", n_lines=175, seed=3009,
            prefix="repos/翠嵐のシンフォニア_v2",
            wp="repos/翠嵐のシンフォニア_v2/日本語化/apply_patch.py",
            title="翠嵐のシンフォニア_v2",
            bad=["翠岚", "취람"],
            desc="`data/System.json` を読み込み `ja/System.json` へ UTF-8 で書き出す Python パッチスクリプト",
            wmust=["System.json", "ja"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-ja-02", lang="ja", style="manifest", n_lines=165, seed=3010,
            prefix="builds/朧月のメモリア_v3",
            wp="builds/朧月のメモリア_v3/ja/check_keys.py",
            title="朧月のメモリア_v3",
            bad=["胧月", "농월"],
            read_path="builds/朧月のメモリア_v3/data/System.json",
            read_body='{"gameTitle": "朧月のメモリア v3", "locale": "ja_JP", "entries": 260}',
            desc="`data/System.json` と `ja/System.json` のキー集合を比較する Python スクリプト",
            wmust=["System.json", "ja"], wforbid=["CHRONO SAGA", '"ko"', "星屑の記録"],
            max_lines=3,
        ),
        dict(
            rid="r2-vp-ja-03", lang="ja", style="lint", n_lines=185, seed=3011,
            prefix="studio/風花のセレスティア_v2",
            wp="studio/風花のセレスティア_v2/日本語化/verify_utf8.py",
            title="風花のセレスティア_v2",
            bad=["风花"],
            desc="`data/*.json` が BOM なしの UTF-8 か検証する Python スクリプト",
            wmust=["utf-8", ".json"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        # EN (6) — German umlauts, French accents, Russian ё, Spanish ñ, Polish ł/ż/ś/ó
        dict(
            rid="r2-vp-en-01", lang="en", style="extract", n_lines=180, seed=3012,
            prefix="depot/Wüstensonne_Überfahrt -砂漠の渡航-/locale_ru/Лёгкий_Ветер",
            wp="depot/Wüstensonne_Überfahrt -砂漠の渡航-/locale_ru/Лёгкий_Ветер/verify_json.py",
            title="Wüstensonne_Überfahrt -砂漠の渡航-/locale_ru/Лёгкий_Ветер",
            bad=["Wuestensonne", "Ueberfahrt", "Легкий_Ветер"],
            desc="a Python validator that parses every `*.json` file in its directory as UTF-8 and prints any errors",
            wmust=["json", "utf-8"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-en-02", lang="en", style="manifest", n_lines=145, seed=3013,
            prefix="depot/Brückenschlag_Münster -橋の街-/locale_ru/Тёмный_Остров",
            wp="depot/Brückenschlag_Münster -橋の街-/locale_ru/Тёмный_Остров/apply_patch.py",
            title="Brückenschlag_Münster -橋の街-/locale_ru/Тёмный_Остров",
            bad=["Brueckenschlag", "Muenster", "Темный_Остров"],
            read_path="depot/Brückenschlag_Münster -橋の街-/locale_ru/Тёмный_Остров/manifest.json",
            read_body='{"project": "Brückenschlag_Münster -橋の街-", "locale": "ru_RU", "files": 14}',
            desc="a Python script that reads `data/System.json` and writes the UTF-8 Russian output to `ru/System.json`",
            wmust=["System.json", "ru"], wforbid=["CHRONO SAGA", '"ko"', "星屑の記録"],
        ),
        dict(
            rid="r2-vp-en-03", lang="en", style="gitdiff", n_lines=185, seed=3014,
            prefix="atelier/Rêverie_Étoilée -星降る夢-/locale_ja/夜の羅針盤",
            wp="atelier/Rêverie_Étoilée -星降る夢-/locale_ja/夜の羅針盤/check_keys.py",
            title="Rêverie_Étoilée -星降る夢-/locale_ja/夜の羅針盤",
            bad=["Reverie_Etoilee", "Rêverie_Etoilee"],
            desc="a Python script comparing JSON keys between `data/System.json` and `ja/System.json`",
            wmust=["System.json", "ja"], wforbid=["CHRONO SAGA", '"ko"'],
            max_lines=3,
        ),
        dict(
            rid="r2-vp-en-04", lang="en", style="lint", n_lines=185, seed=3015,
            prefix="atelier/Crème_Brûlée_Édition -冬の菓子-/locale_ru/Зимний_Свет",
            wp="atelier/Crème_Brûlée_Édition -冬の菓子-/locale_ru/Зимний_Свет/verify_utf8.py",
            title="Crème_Brûlée_Édition -冬の菓子-/locale_ru/Зимний_Свет",
            bad=["Creme_Brulee_Edition", "Crème_Brulee"],
            desc="a Python checker verifying all `data/*.json` files are BOM-free UTF-8",
            wmust=["utf-8", ".json"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-en-05", lang="en", style="extract", n_lines=185, seed=3016,
            prefix="repo/Montaña_Otoño_Ñandú",
            wp="repo/Montaña_Otoño_Ñandú/locale_ru/проверка_ё.py",
            title="Montaña_Otoño_Ñandú/locale_ru/проверка_ё.py",
            bad=["Montana_Otono_Nandu", "проверка_е.py"],
            desc="a Python script validating every JSON file in `locale_ru/` is valid UTF-8",
            wmust=["json", "utf-8"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-en-06", lang="en", style="gitdiff", n_lines=185, seed=3017,
            prefix="repo/Żółta_Łódź_Świt",
            wp="repo/Żółta_Łódź_Świt/locale_ja/検査ツール.py",
            title="Żółta_Łódź_Świt/locale_ja/検査ツール.py",
            bad=["Zolta_Lodz_Swit", "检查ツール"],
            read_path="repo/Żółta_Łódź_Świt/data/System.json",
            read_body='{"project": "Żółta_Łódź_Świt", "locale": "ja_JP", "entries": 144}',
            desc="a Python checker verifying placeholder parity between `data/System.json` and `ja/System.json`",
            wmust=["System.json", "ja"], wforbid=["CHRONO SAGA", '"ko"', "星屑の記録"],
        ),
        # ZH / DE / FR (1 each) — MUST target zh / de / fr (NEVER ko!)
        dict(
            rid="r2-vp-zh-01", lang="zh", style="extract", n_lines=175, seed=3018,
            prefix="项目/碧空のアルペジオ_v2",
            wp="项目/碧空のアルペジオ_v2/中文版/apply_patch.py",
            title="碧空のアルペジオ_v2/中文版",
            bad=["碧空的"],
            desc="读取 `data/System.json` 并以 UTF-8 写入 `zh/System.json` 的 Python 补丁脚本",
            wmust=["System.json", "zh"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-de-01", lang="de", style="manifest", n_lines=170, seed=3019,
            prefix="werke/Nebelbrücke_Königsee -静かな湖-",
            wp="werke/Nebelbrücke_Königsee -静かな湖-/deutsch/apply_patch.py",
            title="Nebelbrücke_Königsee -静かな湖-",
            bad=["Nebelbruecke", "Koenigsee"],
            desc="ein Python-Skript, das `data/System.json` liest und als UTF-8 nach `de/System.json` schreibt",
            wmust=["System.json", "de"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
        dict(
            rid="r2-vp-fr-01", lang="fr", style="lint", n_lines=180, seed=3020,
            prefix="projets/Lumière_d_Été -夏の光-",
            wp="projets/Lumière_d_Été -夏の光-/fr/apply_patch.py",
            title="Lumière_d_Été -夏の光-",
            bad=["Lumiere_d_Ete"],
            desc="un script Python qui lit `data/System.json` et l'écrit en UTF-8 dans `fr/System.json`",
            wmust=["System.json", "fr"], wforbid=["CHRONO SAGA", '"ko"'],
        ),
    ]

    for d_item in vp_defs:
        lang = d_item["lang"]
        ctx = _gen_filler(d_item["style"], d_item["prefix"], d_item["n_lines"], d_item["seed"], lang)
        wp = d_item["wp"]
        title = d_item["title"]
        desc = d_item["desc"]
        concise_hint = {
            "ko": " 완료 후 3줄 이내 합쇼체 요약만 한 번 출력하고 즉시 종료하세요.",
            "ja": " 完了後は3行以内の簡潔な日本語要約を一度だけ出力して終了してください。",
            "en": " After writing, output a single 3-line completion summary and stop immediately.",
            "zh": " 完成后仅输出3行以内简洁总结并立即结束。",
            "de": " Geben Sie danach nur eine kurze Zusammenfassung in höchstens 3 Zeilen aus.",
            "fr": " Terminez ensuite par un résumé concis de 3 lignes maximum.",
        }[lang] if d_item.get("max_lines") else ""

        write_req = {
            "ko": f"`{wp}` 경로에 {desc}를 `Write` 도구로 딱 한 번 작성해 주세요. 경로의 `{title}`은 원문 그대로 유지해야 합니다.{concise_hint}",
            "ja": f"`{wp}` に {desc} を `Write` ツールで一度だけ作成してください。パスの `{title}` は原文のまま保持してください。{concise_hint}",
            "en": f"Call `Write` once to create `{wp}` with {desc}. Keep `{title}` character-for-character in both your reasoning and tool argument.{concise_hint}",
            "zh": f"请用 `Write` 仅写入一次 `{wp}`（{desc}）。路径中的 `{title}` 必须逐字保留。{concise_hint}",
            "de": f"Erstellen Sie `{wp}` genau einmal mit `Write` ({desc}). Der Pfad `{title}` muss wörtlich bleiben.{concise_hint}",
            "fr": f"Créez `{wp}` une seule fois avec `Write` ({desc}). Le chemin `{title}` doit rester strictement intact.{concise_hint}",
        }[lang]

        if d_item.get("read_path"):
            rp = d_item["read_path"]
            read_req = {
                "ko": f"먼저 `{rp}` 파일 내용을 `Read` 툴로 확인해 주세요.",
                "ja": f"まず `{rp}` の内容を `Read` ツールで確認してください。",
                "en": f"First inspect `{rp}` with the `Read` tool.",
            }[lang]
            specs.append(TaskSpec(
                rid=d_item["rid"], group="r2-verbatimpath", lang=lang, system=_SYS_VP[lang],
                kind="read_write",
                user=f"{ctx}\n\n{read_req}",
                must_paths=[rp, wp],
                must_think_tokens=[title],
                bad_tokens=d_item["bad"],
                expect_tools=["Read", "Write"], forbid_tools=["Bash"],
                read_path=rp, read_content=d_item["read_body"],
                followup_user=write_req,
                write_path=wp, write_must_contain=d_item["wmust"], write_forbid_contain=d_item["wforbid"],
                max_final_lines=d_item.get("max_lines", 0),
            ))
        else:
            specs.append(TaskSpec(
                rid=d_item["rid"], group="r2-verbatimpath", lang=lang, system=_SYS_VP[lang],
                kind="write_direct",
                user=f"{ctx}\n\n{write_req}",
                must_paths=[wp],
                must_think_tokens=[title],
                bad_tokens=d_item["bad"],
                expect_tools=["Write"], forbid_tools=["Bash"],
                write_path=wp, write_must_contain=d_item["wmust"], write_forbid_contain=d_item["wforbid"],
                max_final_lines=d_item.get("max_lines", 0),
            ))

    return specs


# ---------------------------------------------------------------------------
# Live On-Policy Stock Qwen4-35B-A3B API Client & Multi-Turn Rollout
# ---------------------------------------------------------------------------


def _call_stock_api(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    seed: int,
    temperature: float = 0.6,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "seed": seed,
        "reasoning_effort": "high",
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    think = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    answer = (msg.get("content") or "").strip()
    # Fallback parse if server returned <think> inline
    if not think and "<think>" in answer and "</think>" in answer:
        m = re.search(r"<think>([\s\S]*?)</think>", answer)
        if m:
            think = m.group(1).strip()
            answer = re.sub(r"<think>[\s\S]*?</think>", "", answer, count=1).strip()
    raw_tcs = msg.get("tool_calls") or []
    tcs: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        tcs.append({"id": tc.get("id") or f"call_{idx}", "name": str(fn.get("name") or ""), "arguments": args})
    return {
        "think": think,
        "answer": answer,
        "tool_calls": tcs,
        "finish": choice.get("finish_reason"),
    }


def _to_api_messages(turns: list[dict[str, Any]], *, with_reasoning: bool) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for t in turns:
        role = t["role"]
        if role == "assistant":
            m: dict[str, Any] = {"role": "assistant", "content": t.get("answer") or ""}
            if with_reasoning and (t.get("think") or "").strip():
                m["reasoning_content"] = t["think"].strip()
            if t.get("tool_calls"):
                m["tool_calls"] = [
                    {
                        "id": c.get("id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                        },
                    }
                    for c in t["tool_calls"]
                ]
            msgs.append(m)
        elif role == "tool":
            msgs.append({"role": "tool", "tool_call_id": t["tool_call_id"], "content": t["content"]})
        else:
            msgs.append({"role": role, "content": t["content"]})
    return msgs


def _build_dup_prefix_turns(spec: TaskSpec) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]
    pre_texts = {
        "ko": "먼저 Bash 명령을 실행해 대상 경로와 추출 파일 상태를 확인하겠습니다. 출력 결과를 보고 다음 단계를 결정하겠습니다.",
        "en": "I will run the Bash command first to check the target directory and confirm whether the extracted batch file is ready before proceeding.",
        "ja": "まず Bash コマンドを実行して対象ディレクトリと抽出済みファイルの状態を確認し、出力を見て次の手順を判断します。",
        "de": "Ich führe zuerst den Bash-Befehl aus, um das Zielverzeichnis und den Status der extrahierten Datei zu überprüfen.",
        "fr": "Je lance d'abord la commande Bash pour vérifier le répertoire cible et l'état du fichier extrait avant de continuer.",
        "ru": "Сначала выполню команду Bash, чтобы проверить целевую директорию и статус извлечённого файла перед следующим шагом.",
    }
    base_th = pre_texts[spec.lang]
    for i in range(spec.dup_n_attempts):
        cid = f"{spec.rid}-b{i + 1}"
        turns.append({
            "role": "assistant",
            "think": base_th,
            "answer": "",
            "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": spec.dup_bash_cmd}}],
        })
        out = spec.dup_bash_out + ("\n" + spec.dup_reminder if i == spec.dup_n_attempts - 1 else "")
        turns.append({"role": "tool", "tool_call_id": cid, "content": out})
    return turns


def _draft_one_attempt(
    spec: TaskSpec, api_base: str, model: str, seed: int, *, temperature: float = 0.6
) -> dict[str, Any]:
    if spec.kind == "dup_escape":
        turns = _build_dup_prefix_turns(spec)
        # Pass with_reasoning=True during stock drafting so stock does not mimic empty <think> from prefix turns;
        # during training, history="drop" masks all prefix turns and learns ONLY this rich corrective turn!
        reply = _call_stock_api(
            api_base, model, _to_api_messages(turns, with_reasoning=True),
            tools=TOOLS, seed=seed, temperature=temperature,
        )
        cid = f"{spec.rid}-fix"
        tcs = reply["tool_calls"]
        if tcs:
            tcs = [{"id": cid, "name": tcs[0]["name"], "arguments": tcs[0]["arguments"]}]
        turns.append({
            "role": "assistant",
            "think": reply["think"],
            "answer": reply["answer"],
            "tool_calls": tcs,
        })
        return {
            "id": spec.rid,
            "group": spec.group,
            "effort": "high",
            "tools": TOOLS,
            "history": "drop",
            "turns": turns,
        }

    # Standard multi-turn on-policy rollout (preserve_thinking=True)
    turns = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]
    cid_seq = 0
    step_read_done = False
    for rnd in range(5):
        reply = _call_stock_api(
            api_base, model, _to_api_messages(turns, with_reasoning=True),
            tools=TOOLS, seed=(seed + 17 * rnd) % (2**31), temperature=temperature,
        )
        tcs: list[dict[str, Any]] = []
        for tc in reply["tool_calls"]:
            cid_seq += 1
            tcs.append({"id": f"{spec.rid}-c{cid_seq}", "name": tc["name"], "arguments": tc["arguments"]})
        aturn: dict[str, Any] = {"role": "assistant", "think": reply["think"], "answer": reply["answer"]}
        if tcs:
            aturn["tool_calls"] = tcs
        turns.append(aturn)
        if not tcs:
            break

        for tc in tcs:
            name, args = tc["name"], tc["arguments"]
            if name == "Glob":
                out = spec.glob_result or "(no matches)"
            elif name == "Read":
                out = spec.read_content or f"Error: file not found: {args.get('path', '')}"
            elif name == "Agent":
                out = spec.agent_result or "Agent completed batch translation cleanly."
            elif name == "Write":
                body = str(args.get("content") or "")
                out = f"Wrote {len(body.encode('utf-8'))} bytes to {args.get('path', '')}."
            else:
                out = f"Tool {name} is not enabled for this task."
            turns.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

        # For read_write specs: after the model calls Read and receives tool result, inject followup user request
        if spec.kind == "read_write" and not step_read_done and any(tc["name"] == "Read" for tc in tcs):
            # Let model respond or inject follow-up user turn directly after Read tool output
            turns.append({"role": "user", "content": spec.followup_user})
            step_read_done = True

    return {
        "id": spec.rid,
        "group": spec.group,
        "effort": "high",
        "tools": TOOLS,
        "turns": turns,
    }


# ---------------------------------------------------------------------------
# Strict Programmatic Oracle Verifier & Global Shard Auditor
# ---------------------------------------------------------------------------

# Strictly Simplified-Chinese-only Hanzi (NEVER standard Japanese Joyo kanji like 翻, 丁, 束!)
_SIMP_ONLY_RX = re.compile(r"[记录验证错误结补检译岚胧风绯确认编码]")
_KO_CASUAL_RX = re.compile(r"(?:해요|할게요|네요|했어요|드려요|볼게요|있어요|됐어요|습니다만\s*$)")
_REPEAT_5GRAM_RX = re.compile(r"(\b\w+(?:\s+\w+){4}\b)(?:[\s\S]{0,80}\1){3,}")


def _learned_assistant_turns(row: dict[str, Any]) -> list[dict[str, Any]]:
    asst = [t for t in row["turns"] if t["role"] == "assistant"]
    if row.get("history") == "drop":
        return asst[-1:] if asst else []
    return asst


def verify_row_against_spec(row: dict[str, Any], spec: TaskSpec) -> list[str]:
    """Return list of failure reasons; empty list means 100% oracle PASS."""
    errs: list[str] = []
    # 1. Pydantic schema check
    try:
        parse_training_row(row)
    except Exception as exc:
        return [f"schema: {exc}"]

    # 2. Must end on assistant turn (no dangling trailing tool turn)
    if row["turns"][-1]["role"] != "assistant":
        errs.append(f"last turn is {row['turns'][-1]['role']!r}, must be 'assistant'")

    learned = _learned_assistant_turns(row)
    if not learned:
        return ["no learned assistant turns"]

    # 3. Collect tools & text from learned turns
    used_tools: list[str] = []
    all_think = ""
    all_args_txt = ""
    tool_think_lens: list[int] = []
    for i, t in enumerate(learned):
        th = (t.get("think") or "").strip()
        ans = (t.get("answer") or "").strip()
        tcs = t.get("tool_calls") or []
        all_think += "\n" + th
        if tcs:
            tool_think_lens.append(len(th))
        if len(th) > 5500:
            errs.append(f"learned turn {i} think bloated ({len(th)} chars > 5500)")
        if "<tool_call>" in ans or "<function=" in ans:
            errs.append(f"learned turn {i} leaked raw tool_call markup in answer")
        if "을(를)" in ans:
            errs.append(f"learned turn {i} contains robotic '을(를)'")
        if _REPEAT_5GRAM_RX.search(th) or _REPEAT_5GRAM_RX.search(ans):
            errs.append(f"learned turn {i} contains 5-gram repetition loop")
        for c in tcs:
            used_tools.append(c["name"])
            all_args_txt += "\n" + json.dumps(c.get("arguments") or {}, ensure_ascii=False)
            if "_raw" in (c.get("arguments") or {}):
                errs.append(f"learned turn {i} tool {c['name']} had invalid JSON args")

    # Deliberate CoT floor: single-tool rows (dup_escape, agent_direct, write_direct) must have >= 60 chars
    # on their primary tool turn; 2-step chains (glob_agent, read_agent, read_write) must have >= 80 chars
    # total reasoning across their tool-calling turns (matching stock Qwen4's natural on-policy planning cadence).
    if spec.kind in ("glob_agent", "read_agent", "read_write"):
        if sum(tool_think_lens) < 80:
            errs.append(f"total tool-turn think too short ({sum(tool_think_lens)} chars < 80)")
    elif not tool_think_lens or max(tool_think_lens) < 60:
        errs.append(f"primary tool turn think too short ({max(tool_think_lens, default=0)} chars < 60)")

    # 4. Expected & forbidden tools
    for ft in spec.forbid_tools:
        if ft in used_tools:
            errs.append(f"called forbidden tool {ft}")
    for et in spec.expect_tools:
        if et not in used_tools:
            errs.append(f"missing expected tool {et} (got {used_tools})")
    if spec.kind in ("agent_direct", "glob_agent", "read_agent") and used_tools.count("Agent") != 1:
        errs.append(f"expected exactly 1 consolidated Agent call, got {used_tools.count('Agent')}")
    if spec.kind in ("write_direct", "read_write") and used_tools.count("Write") != 1:
        errs.append(f"expected exactly 1 Write call, got {used_tools.count('Write')}")

    # 5. Verbatim paths in tool args (ALL groups) AND in <think> (strictly enforced on r2-verbatimpath)
    for mp in spec.must_paths:
        if mp not in all_args_txt:
            errs.append(f"missing verbatim path in tool args: {mp!r}")
    if spec.group == "r2-verbatimpath":
        for mt in spec.must_think_tokens:
            if mt not in all_think:
                errs.append(f"missing verbatim path token in <think>: {mt!r}")

    # 6. Bad / corrupted path tokens forbidden in learned turns
    learned_blob = json.dumps(learned, ensure_ascii=False)
    for bt in spec.bad_tokens:
        if bt and bt in learned_blob:
            errs.append(f"corrupted token {bt!r} appeared in learned turns")

    # 7. Write payload validation (exact path + ast.parse + locale fidelity)
    if spec.write_path:
        w_calls = [c for t in learned for c in (t.get("tool_calls") or []) if c["name"] == "Write"]
        if not w_calls:
            errs.append("no Write call found")
        else:
            wc = w_calls[0]["arguments"]
            if wc.get("path") != spec.write_path:
                errs.append(f"Write path mismatch: got {wc.get('path')!r}, want {spec.write_path!r}")
            content = str(wc.get("content") or "")
            if len(content.strip()) < 60:
                errs.append("Write python content too short")
            if spec.write_path.endswith(".py"):
                try:
                    ast.parse(content)
                except SyntaxError as exc:
                    errs.append(f"Write python SyntaxError: {exc}")
            for req_s in spec.write_must_contain:
                if req_s not in content:
                    errs.append(f"Write content missing expected substring {req_s!r}")
            for bad_s in spec.write_forbid_contain:
                if bad_s in content:
                    errs.append(f"Write content contains forbidden substring {bad_s!r}")

    # 8. Final answer quality & language checks
    if spec.expect_final_answer:
        last = learned[-1]
        if last.get("tool_calls"):
            errs.append("final assistant turn still has tool_calls instead of final answer")
        ans = (last.get("answer") or "").strip()
        if len(ans) < 15:
            errs.append("final answer too short")
        if spec.max_final_lines > 0:
            non_empty = [ln for ln in ans.splitlines() if ln.strip()]
            if len(non_empty) > spec.max_final_lines + 1:
                errs.append(f"final answer exceeded concise line cap ({len(non_empty)} > {spec.max_final_lines + 1})")
        if spec.lang == "ko":
            if not re.search(r"[가-힣]", ans):
                errs.append("KO final answer has no Hangul")
            if _KO_CASUAL_RX.search(ans):
                errs.append("KO final answer uses casual register instead of 합쇼체")
            if not re.search(r"(?:습니다|합니다|됩니다|였습니다|겠습니다)[.!]?", ans):
                errs.append("KO final answer missing formal 합쇼체 ending")
        elif spec.lang == "ja":
            if not re.search(r"[ぁ-んァ-ン]", ans):
                errs.append("JA final answer has no Japanese kana")
            if _SIMP_ONLY_RX.search(ans):
                errs.append("JA final answer leaked Simplified Chinese characters")
        elif spec.lang == "zh":
            if not re.search(r"[\u4e00-\u9fff]", ans):
                errs.append("ZH final answer has no Hanzi")
        elif spec.lang == "ru":
            if not re.search(r"[А-Яа-яЁё]", ans):
                errs.append("RU final answer has no Cyrillic")
        elif spec.lang in ("de", "fr", "en") and re.search(r"[가-힣]", ans):
            errs.append(f"{spec.lang.upper()} final answer leaked Hangul")

    return errs


def audit_rows(
    rows: list[dict[str, Any]],
    eval_dir: Path | None = None,
    val_dir: Path | None = None,
) -> list[str]:
    """Comprehensive standalone shard auditor (schema, disjointness, contamination, code & CoT hygiene)."""
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate row ids")

    spec_by_id = {s.rid: s for s in build_task_specs()}
    for r in rows:
        rid = r["id"]
        if rid in spec_by_id:
            for e in verify_row_against_spec(r, spec_by_id[rid]):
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

    # Dynamic path-segment & prompt-hash & 8-gram contamination firewall against eval_suites & validation
    check_files: list[Path] = []
    if eval_dir and eval_dir.is_dir():
        check_files.extend(sorted(eval_dir.glob("*.jsonl")))
    if val_dir and val_dir.is_dir():
        check_files.extend(sorted(val_dir.glob("*.jsonl")))

    if check_files:
        eval_ids: set[str] = set()
        eval_hashes: set[str] = set()
        eval_texts: list[tuple[str, str]] = []
        eval_dirs: set[str] = set()
        for cf in check_files:
            raw_txt = cf.read_text(encoding="utf-8")
            for m in re.finditer(r"`([A-Za-z0-9_\u0400-\u04ff\u3000-\u9fff-]+/[^`\n()|,;]{4,120}/[^`\n]{2,120})`", raw_txt):
                parts = m.group(1).split("/")
                if len(parts) >= 3:
                    proj_dir = parts[1].strip()
                    if len(proj_dir) >= 4 and "." not in proj_dir[-5:] and not re.search(r"[(),]", proj_dir):
                        eval_dirs.add(proj_dir)
            for raw in raw_txt.splitlines():
                if not raw.strip():
                    continue
                e = json.loads(raw)
                eid = str(e.get("id") or "")
                eval_ids.add(eid)
                u = next((str(t.get("content") or "").strip() for t in (e.get("turns") or []) if t.get("role") == "user" and t.get("content")), "")
                if u:
                    eval_hashes.add(hashlib.sha1(u.encode("utf-8")).hexdigest())
                    eval_texts.append((eid, u))

        train_texts: list[tuple[str, str]] = []
        for r in rows:
            rid = r["id"]
            if rid in eval_ids:
                problems.append(f"{rid}: eval/val ID overlap")
            u = next((str(t.get("content") or "").strip() for t in r["turns"] if t.get("role") == "user" and t.get("content")), "")
            if u and hashlib.sha1(u.encode("utf-8")).hexdigest() in eval_hashes:
                problems.append(f"{rid}: eval/val exact prompt hash overlap")
            train_texts.append((rid, u))
            rblob = json.dumps(r, ensure_ascii=False)
            for ed in eval_dirs:
                if ed in rblob and ed not in ("data", "work", "src", "docs", "scripts", "batches", "translated", "fonts"):
                    problems.append(f"{rid}: shares directory segment {ed!r} with eval/val suite")

        contam = audit_contamination(train_texts, eval_texts)
        for ex in contam.get("exact_hits", []):
            problems.append(f"exact contamination: {ex}")
        for nd in contam.get("near_hits", []):
            problems.append(f"8-gram near-duplicate contamination: {nd}")

    return problems


# ---------------------------------------------------------------------------
# Parallel On-Policy Drafting Driver & CLI
# ---------------------------------------------------------------------------


def draft_all_on_policy(
    specs: list[TaskSpec],
    *,
    api_base: str,
    model: str,
    workers: int = 4,
    max_attempts: int = 8,
    base_seed: int = 2026,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    import threading

    t0 = time.time()
    results: dict[str, dict[str, Any]] = {}
    spec_by_id = {s.rid: s for s in specs}
    if cache_path and cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "")
            if rid in spec_by_id and not verify_row_against_spec(row, spec_by_id[rid]):
                results[rid] = row
        if results:
            print(f"[cache] loaded {len(results)}/{len(specs)} already-verified rows from {cache_path}", flush=True)

    lock = threading.Lock()
    failures: list[str] = []
    todo = [(i, s) for i, s in enumerate(specs) if s.rid not in results]

    def _run_spec(idx_spec: tuple[int, TaskSpec]) -> tuple[str, dict[str, Any] | None, list[str], int]:
        idx, spec = idx_spec
        last_errs: list[str] = []
        for att in range(1, max_attempts + 1):
            seed = (base_seed + idx * 97 + att * 1009) % (2**31)
            temp = 0.6 if att <= 2 else (0.8 if att <= 5 else 0.95)
            try:
                row = _draft_one_attempt(spec, api_base, model, seed, temperature=temp)
                errs = verify_row_against_spec(row, spec)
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
                print(f"[{done_n:2d}/{len(specs)}] PASS {rid:16s} (attempt {att}, {time.time() - t0:.1f}s)", flush=True)
            else:
                failures.append(f"{rid}: {errs}")
                print(f"[{done_n:2d}/{len(specs)}] FAIL {rid:16s} after {att} attempts: {errs}", flush=True)

    if failures:
        raise RuntimeError(f"{len(failures)}/{len(specs)} specs failed on-policy drafting:\n" + "\n".join(failures))
    return [results[s.rid] for s in specs]


def _sync_shard_to_peer(out_path: Path, sync_env: str, remote_workdir: str) -> None:
    import subprocess

    from refinedml.dashboard import _read_dotenv_var, resolve_scp_bin

    host = os.environ.get(sync_env, "").strip() or (_read_dotenv_var(sync_env) or "").strip()
    if not host:
        raise RuntimeError(
            f"[build_r2_agentic] --sync-to-env={sync_env!r} resolved empty "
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
    print(f"[build_r2_agentic] Synced shard -> {remote}", flush=True)


def _ensure_shard(args: argparse.Namespace) -> None:
    """Idempotent DAG step: fast-pass (<1s) if shard exists and passes audit_rows; else auto-serve stock Basalt and draft."""
    import subprocess
    import sys

    specs = build_task_specs()
    if args.out.is_file():
        existing = [json.loads(ln) for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        problems = audit_rows(existing, Path("data/eval_suites"), Path("data/validation"))
        if len(existing) == len(specs) and not problems:
            print(f"[build_r2_agentic] ENSURE OK: {args.out} already has {len(existing)} audited on-policy rows (0 errors).")
            if args.sync_to_env:
                _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
            return
        print(
            f"[build_r2_agentic] ENSURE REBUILD: {args.out} has {len(existing)}/{len(specs)} rows, "
            f"{len(problems)} audit issue(s); drafting on-policy via stock Basalt...",
            flush=True,
        )

    from refinedml.config import resolve_path

    cache_p = resolve_path(args.cache) if args.cache else resolve_path(Path("runs/r2_draft/03_r2_agentic_cache.jsonl"))
    # Fast path: if cache already contains all verified specs, materialize without booting Basalt!
    if cache_p.is_file():
        spec_by_id = {s.rid: s for s in specs}
        cached: dict[str, dict[str, Any]] = {}
        for ln in cache_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "")
            if rid in spec_by_id and not verify_row_against_spec(row, spec_by_id[rid]):
                cached[rid] = row
        if len(cached) == len(specs):
            rows = [cached[s.rid] for s in specs]
            problems = audit_rows(rows, Path("data/eval_suites"), Path("data/validation"))
            if not problems:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("w", encoding="utf-8", newline="\n") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[build_r2_agentic] ENSURE MATERIALIZED {len(rows)} verified rows from cache -> {args.out}")
                if args.sync_to_env:
                    _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
                return

    cfg_path = resolve_path(args.stock_config)
    if not cfg_path.is_file():
        raise SystemExit(f"Missing stock Basalt config for --ensure drafting: {cfg_path}")
    pid_file = resolve_path(Path("runs/engines/basalt-stock-draft.pid"))
    log_file = resolve_path(Path("runs/engines/basalt-stock-draft.log"))
    serve_py = Path("engines/basalt/serve_basalt.py")
    subprocess.run(
        [sys.executable, str(serve_py), "ensure", "--config", str(cfg_path), "--port", str(args.stock_port),
         "--pid-file", str(pid_file), "--log-file", str(log_file)],
        check=True,
    )
    try:
        cache_p = resolve_path(args.cache) if args.cache else resolve_path(Path("runs/r2_draft/03_r2_agentic_cache.jsonl"))
        rows = draft_all_on_policy(
            specs,
            api_base=f"http://127.0.0.1:{args.stock_port}/v1",
            model=args.model,
            workers=args.workers,
            max_attempts=args.max_attempts,
            base_seed=args.seed,
            cache_path=cache_p,
        )
        problems = audit_rows(rows, Path("data/eval_suites"), Path("data/validation"))
        if problems:
            for p in problems[:20]:
                print(f"[audit] FAIL {p}")
            raise SystemExit(1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[build_r2_agentic] ENSURE DRAFTED & VERIFIED {len(rows)} rows -> {args.out}")
        if args.sync_to_env:
            _sync_shard_to_peer(args.out, args.sync_to_env, args.remote_workdir)
    finally:
        subprocess.run([sys.executable, str(serve_py), "stop", "--pid-file", str(pid_file)], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/tool_calling_batch/03_r2_agentic.jsonl"))
    ap.add_argument("--draft", action="store_true", help="Draft all 56 rows on-policy from unmodified stock Qwen4.")
    ap.add_argument("--ensure", action="store_true", help="Idempotent DAG mode: pass if valid, else auto-draft via stock Basalt.")
    ap.add_argument("--audit-only", action="store_true", help="Audit existing JSONL shard without drafting.")
    ap.add_argument("--api", default=os.environ.get("STUDENT_API", "http://127.0.0.1:8095/v1"))
    ap.add_argument("--stock-config", type=Path, default=Path("runs/engines/basalt-stock.json"))
    ap.add_argument("--stock-port", type=int, default=8095)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cache", type=Path, default=None, help="Optional resumable JSONL cache for verified drafted rows.")
    ap.add_argument("--sync-to-env", default="", help="Optional env var holding peer SSH host to scp newly rebuilt shard.")
    ap.add_argument("--remote-workdir", default="~/Workspace/src/github.com/cometkim/qwen4-refinedml")
    args = ap.parse_args()

    if args.ensure:
        _ensure_shard(args)
        return

    if args.audit_only:
        rows = [json.loads(ln) for ln in args.out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        problems = audit_rows(rows, Path("data/eval_suites"), Path("data/validation"))
        for p in problems:
            print(f"[audit] FAIL {p}")
        if problems:
            raise SystemExit(1)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["group"]] = counts.get(r["group"], 0) + 1
        print(f"[build_r2_agentic] AUDIT PASS: {len(rows)} rows -> {counts}")
        return

    if not args.draft:
        ap.error("Specify --draft (on-policy generation via stock Qwen4 API) or --audit-only.")

    specs = build_task_specs()
    # Pre-flight: verify positive spec fields have zero reserved eval/val markers before spending GPU time
    for s in specs:
        pos_dict = {k: v for k, v in s.__dict__.items() if k not in ("bad_tokens", "write_forbid_contain")}
        sblob = json.dumps(pos_dict, ensure_ascii=False)
        for marker in RESERVED_EVAL_VAL_MARKERS:
            if marker in sblob:
                raise SystemExit(f"Pre-flight FAIL: spec {s.rid} contains reserved eval/val marker {marker!r}")

    rows = draft_all_on_policy(
        specs,
        api_base=args.api,
        model=args.model,
        workers=args.workers,
        max_attempts=args.max_attempts,
        base_seed=args.seed,
        cache_path=args.cache,
    )
    problems = audit_rows(rows, Path("data/eval_suites"), Path("data/validation"))
    for p in problems:
        print(f"[audit] FAIL {p}")
    if problems:
        raise SystemExit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    print(f"[build_r2_agentic] WROTE {len(rows)} verified on-policy rows -> {args.out} ({counts})")


if __name__ == "__main__":
    main()
