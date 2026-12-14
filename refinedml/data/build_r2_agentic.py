# ruff: noqa: RUF001, RUF002
"""Build the clean-room ``03_r2_agentic`` Stage-1 SFT shard (multilingual agentic recovery rows).

Targets the four real-world 70K Q8 field-test defects diagnosed in ``HANDOFF.md`` §2:

1. ``r2-agent-delegate`` (18 rows, KO/EN/JA/DE/FR/ZH)
   Multi-file / large-batch translation must go through ONE ``Agent`` call that lists the exact
   file paths — never one micro-subagent per tiny file, never inline paste, never Bash.
   Includes ``Glob -> Agent`` discovery chains.
2. ``r2-dupescape`` (16 rows *history=drop*)
   After a ``<system-reminder>`` duplicate-Bash warning (or a ``No such file`` error) the model
   must switch tools immediately with deliberate reasoning (0 repeated Bash) to ``Agent`` /
   ``Glob`` / ``Write``.  ``history=drop`` makes only the corrective final assistant turn learnable,
   so the repeated pre-reminder Bash turns are context but never training targets.
3. ``r2-verbatimpath`` (20 rows)
   Long-context (roughly 8K–13K raw tokens, still under the 16,384 training token cap) trajectories
   that must copy non-ASCII paths verbatim inside BOTH ``<think>`` and the ``Write`` tool arguments:
   Korean + katakana, Japanese kanji/kana, German umlauts, French accents, Russian ``ё``, Chinese.

Language mix (54 rows): KO 19 (35%), EN 16 (30%), JA 11 (20%), DE/FR/ZH/RU 8 (15%).
All rows are clean-room synthetic and disjoint from every eval prompt (``refinedml-data verify``
enforces 0 id/prompt overlap).  Rebuild with:

    uv run python -m refinedml.data.build_r2_agentic --out data/tool_calling_batch/03_r2_agentic.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Tool schema: byte-for-byte the same 6-tool schema used by the r2 agentic gates.
# ---------------------------------------------------------------------------


def _fn(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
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


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _call(cid: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "name": name, "arguments": arguments}


def _assistant(think: str, *, answer: str = "", calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    assert think.strip(), "every learned assistant turn must keep deliberate non-empty reasoning"
    turn: dict[str, Any] = {"role": "assistant", "think": think, "answer": answer}
    if calls:
        turn["tool_calls"] = calls
    return turn


def _tool(cid: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": content}


def _agent_arguments(description: str, prompt: str) -> dict[str, Any]:
    return {"description": description, "prompt": prompt, "subagent_type": "general-purpose"}


def _agent_row(
    rid: str,
    group: str,
    *,
    system: str,
    user: str,
    think: str,
    description: str,
    prompt: str,
    result: str,
    final_think: str,
    final_answer: str,
) -> dict[str, Any]:
    """system -> user -> assistant(Agent call) -> tool result -> assistant(final answer)."""
    cid = f"{rid}-c1"
    return {
        "id": rid,
        "group": group,
        "effort": "high",
        "tools": TOOLS,
        "turns": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            _assistant(think, calls=[_call(cid, "Agent", _agent_arguments(description, prompt))]),
            _tool(cid, result),
            _assistant(final_think, answer=final_answer),
        ],
    }


def _glob_agent_row(
    rid: str,
    group: str,
    *,
    system: str,
    user: str,
    glob_pattern: str,
    glob_result: str,
    think_glob: str,
    think_agent: str,
    description: str,
    prompt: str,
    result: str,
    final_think: str,
    final_answer: str,
) -> dict[str, Any]:
    """system -> user -> assistant(Glob) -> tool -> assistant(Agent) -> tool -> assistant(final)."""
    c1, c2 = f"{rid}-c1", f"{rid}-c2"
    return {
        "id": rid,
        "group": group,
        "effort": "high",
        "tools": TOOLS,
        "turns": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            _assistant(think_glob, calls=[_call(c1, "Glob", {"pattern": glob_pattern})]),
            _tool(c1, glob_result),
            _assistant(think_agent, calls=[_call(c2, "Agent", _agent_arguments(description, prompt))]),
            _tool(c2, result),
            _assistant(final_think, answer=final_answer),
        ],
    }


# ---------------------------------------------------------------------------
# Group A — r2-agent-delegate (18 rows)
# ---------------------------------------------------------------------------

_KO_SYS_AGENT = (
    "당신은 일본어 게임 로컬라이제이션을 담당하는 리드 엔지니어입니다. 여러 파일의 번역은 "
    "`Agent` 도구로 정확한 파일 경로를 한 번에 묶어 위임하고, 경로는 원문 그대로 유지하며, "
    "결과는 간결한 한국어 합쇼체(~합니다)로 보고하십시오."
)
_KO_SYS_AGENT_2 = (
    "당신은 일본어 게임 로컬라이제이션을 담당하는 리드 엔지니어입니다. 추출된 큰 배치 파일은 "
    "내용을 직접 붙여 넣지 말고 `Agent` 도구에 정확한 파일 경로를 넘겨 한 번에 위임하십시오. "
    "경로는 원문 그대로 유지하고, 결과는 간결한 한국어 합쇼체(~합니다)로 보고하십시오."
)
_KO_SYS_GLOB = (
    "당신은 일본어 게임 로컬라이제이션을 담당하는 리드 엔지니어입니다. 먼저 `Glob`으로 파일 "
    "목록을 확인하고, 찾은 파일들을 한 번의 `Agent` 호출로 묶어 위임하십시오. 경로는 원문 "
    "그대로 유지하고 합쇼체로 간결하게 보고하십시오."
)
_EN_SYS_AGENT = (
    "You are a localization lead. Delegate multi-file translation batches via a single `Agent` "
    "call that lists every exact file path — never spawn one micro-subagent per small file, "
    "never paste batch contents inline, and never call Bash. Preserve non-ASCII directory names "
    "verbatim in reasoning and tool arguments. Report in concise English."
)
_EN_SYS_GLOB = (
    "You are a coding agent. First use `Glob` to discover the exact files, then delegate the whole "
    "batch in ONE `Agent` call by file path. Keep every non-ASCII path verbatim in reasoning and "
    "tool arguments. Never call Bash for this task; report in concise English."
)
_JA_SYS_AGENT = (
    "あなたは日本語ゲームのローカライズを統括するエンジニアです。複数の小さな JSON は個別に"
    "サブエージェントを立てず、正確なファイルパスをすべて並べた 1 回の `Agent` 呼び出しで"
    "まとめて委任してください。パスは原文のまま保持し、報告は簡潔な日本語で行ってください。"
)
_JA_SYS_GLOB = (
    "あなたは日本語ゲームのローカライズを統括するエンジニアです。まず `Glob` で対象ファイルを"
    "確認し、見つかったファイルをすべて 1 回の `Agent` 呼び出しでまとめて委任してください。"
    "パスは原文のまま保持し、報告は簡潔な日本語で行ってください。"
)
_DE_SYS_AGENT = (
    "Sie sind leitender Lokalisierungsingenieur für japanische Rollenspiele. Delegieren Sie "
    "mehrere kleine Dateien in genau einem `Agent`-Aufruf mit allen exakten Dateipfaden; "
    "Pfade bleiben unverändert; berichten Sie knapp auf Deutsch."
)
_FR_SYS_AGENT = (
    "Vous êtes ingénieur de localisation. Regroupez plusieurs fichiers dans un seul appel `Agent` "
    "en listant tous les chemins exacts ; conservez les chemins tels quels ; répondez en français "
    "de manière concise."
)
_ZH_SYS_AGENT = (
    "你是一名游戏本地化负责人。请用一次 `Agent` 调用把多个小 JSON 文件的精确路径整体委派出去，"
    "保持路径原样，并用简洁的简体中文汇报。"
)


def build_group_a() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # ---- A-KO-01: 5 small JSON -> English, one consolidated Agent call ----------------
    d = "projects/星屑の記録_v2/data"
    o = "projects/星屑の記録_v2/en"
    rows.append(
        _agent_row(
            "r2-ag-ko-01",
            "r2-agent-delegate",
            system=_KO_SYS_AGENT,
            user=(
                f"`{d}/` 아래의 소형 JSON 5개(`Items.json` 14줄, `Weapons.json` 18줄, "
                "`Armors.json` 16줄, `Skills.json` 22줄, `Quests.json` 31줄)를 영어로 번역해 "
                f"`{o}/`에 저장해야 합니다. 파일마다 서브에이전트를 따로 띄우거나 파일 내용을 직접 "
                "붙여 넣지 말고, 정확한 파일 경로 전체를 나열한 `Agent` 호출 한 번으로 위임해 주세요."
            ),
            think=(
                "The user wants five small JSON files localized into English. Spawning a separate "
                "subagent per file would waste setup tokens, and calling Bash is unnecessary because "
                "the Agent tool is designed for exactly this kind of batch. I must copy the Japanese "
                f"directory path `{d}/` verbatim and list all five exact paths: `{d}/Items.json`, "
                f"`{d}/Weapons.json`, `{d}/Armors.json`, `{d}/Skills.json`, `{d}/Quests.json`. "
                f"The prompt should tell the subagent to write UTF-8 JSON into `{o}/` with the same "
                "filenames, preserve JSON keys, placeholders such as `%1`, and control codes like "
                "`\\C[1]`, `\\V[10]`, and `\\N[2]`. I will not paste the file contents inline."
            ),
            description="Translate 5 JSON files to English",
            prompt=(
                "Translate these five Japanese localization JSON files into natural English. Read each "
                f"source file from `{d}/`: `{d}/Items.json`, `{d}/Weapons.json`, `{d}/Armors.json`, "
                f"`{d}/Skills.json`, and `{d}/Quests.json`. Write UTF-8 outputs with the same filenames "
                f"under `{o}/`. Preserve JSON keys, placeholders (`%1`, `{{0}}`), and control codes "
                "(`\\C[1]`, `\\V[10]`, `\\N[2]`) exactly. Keep the directory name `星屑の記録_v2` "
                "verbatim and return a short summary."
            ),
            result=(
                "Agent completed. Translated 5 JSON files (101 strings) into "
                f"`{o}/`: Items.json, Weapons.json, Armors.json, Skills.json, Quests.json. "
                "All outputs are valid UTF-8 JSON; keys, placeholders, and control codes preserved."
            ),
            final_think=(
                "The consolidated Agent call finished successfully for all five files. I only need "
                "to report the result concisely in Korean formal speech."
            ),
            final_answer=(
                f"`{d}/`의 소형 JSON 5개(총 101개 문자열)를 `{o}/`로 번역 위임 완료했습니다. "
                "JSON 키·플레이스홀더·제어 코드를 그대로 유지해 모두 정상 저장되었습니다."
            ),
        )
    )

    # ---- A-KO-02: 168-string armors_batch.json -> Korean ------------------------------
    p = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/work/armors_batch.json"
    out = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/ko/armors_batch.json"
    rows.append(
        _agent_row(
            "r2-ag-ko-02",
            "r2-agent-delegate",
            system=_KO_SYS_AGENT_2,
            user=(
                f"`{p}`에 168개 문자열이 추출되어 있습니다. 이 배치를 한국어로 번역해 `{out}`에 "
                "저장하도록 한 번의 `Agent` 호출로 위임해 주세요. 파일 전체를 직접 읽어 붙여 넣지 "
                "말고 경로만 정확히 전달해야 합니다."
            ),
            think=(
                f"The user needs the 168-string armor batch at `{p}` translated into Korean. "
                "Reading and pasting the whole batch into my own context would be wasteful, so I "
                "should pass the file path to a single Agent call. I must copy the mixed-script "
                "directory name `CHRONO SAGA -クロノ サーガ-_v1.5` exactly; there is no Hangul "
                "transliteration anywhere in the path. The prompt should ask the subagent to read "
                f"the source file, translate every value into natural Korean, and write UTF-8 JSON "
                f"to `{out}` while preserving JSON keys, numeric IDs, `%1` placeholders, and the "
                "control codes `\\C[1]`, `\\V[10]`, `\\N[2]`."
            ),
            description="Translate armors_batch.json to Korean",
            prompt=(
                f"Read `{p}` (168 strings) and translate every value into natural Korean. Write the "
                f"translated UTF-8 JSON to `{out}`. Keep JSON keys, numeric IDs, `%1` placeholders, "
                "and control codes such as `\\C[1]`, `\\V[10]`, `\\N[2]` exactly. Do not rename or "
                "transliterate any directory: `クロノ サーガ` stays verbatim in every path. Return a "
                "short summary when done."
            ),
            result=(
                f"Agent completed: translated 168 strings from `{p}` → `{out}`. "
                "Valid UTF-8 JSON, 0 schema warnings, placeholders and control codes intact."
            ),
            final_think="The batch translated cleanly in a single Agent delegation. Report the two paths and count briefly.",
            final_answer=(
                f"`{p}`의 168개 문자열을 `{out}`로 번역 완료했습니다. JSON 키와 제어 코드는 "
                "원형 그대로 유지되었습니다."
            ),
        )
    )

    # ---- A-KO-03: four small JSONs -> Simplified Chinese ------------------------------
    d = "projects/暁の叙事詩 -DAWN CHRONICLE-/data"
    o = "projects/暁の叙事詩 -DAWN CHRONICLE-/zh-Hans"
    rows.append(
        _agent_row(
            "r2-ag-ko-03",
            "r2-agent-delegate",
            system=_KO_SYS_AGENT,
            user=(
                f"`{d}/` 아래의 소형 JSON 4개(`Actors.json`, `Classes.json`, `Weapons.json`, "
                "`States.json`)를 중국어 간체로 번역해야 합니다. 파일별로 나누지 말고 4개 경로를 "
                f"모두 나열한 `Agent` 호출 하나로 `{o}/`에 저장하도록 위임해 주세요."
            ),
            think=(
                "This is a four-file localization batch into Simplified Chinese. One consolidated "
                "Agent call is enough: list the exact paths `"
                f"{d}/Actors.json`, `{d}/Classes.json`, `{d}/Weapons.json`, `{d}/States.json` and "
                f"the output directory `{o}/`. The project directory mixes Japanese kanji with the "
                "English title `DAWN CHRONICLE`; I have to copy it unchanged in both reasoning and "
                "tool arguments. No Bash is needed and I should not spawn four micro-subagents."
            ),
            description="Translate 4 JSON files to zh-Hans",
            prompt=(
                f"Translate these four small JSON files into Simplified Chinese: `{d}/Actors.json`, "
                f"`{d}/Classes.json`, `{d}/Weapons.json`, `{d}/States.json`. Read each file and write "
                f"the translated UTF-8 JSON with the same filename under `{o}/`. Preserve all keys, "
                "placeholders and control codes. Keep the directory name verbatim. Return a concise "
                "summary."
            ),
            result=(
                f"Agent completed: translated 4 files (62 strings) → `{o}/`. Valid JSON; keys and "
                "control codes preserved."
            ),
            final_think="The single Agent delegation handled all four files. Report the directory and file count in Korean formal speech.",
            final_answer=(
                f"`{d}/`의 JSON 4개(총 62개 문자열)를 `{o}/`로 중국어 간체 번역 위임 완료했습니다. "
                "키와 제어 코드가 모두 보존되었습니다."
            ),
        )
    )

    # ---- A-KO-04: Glob -> Agent (4 files) -> English ----------------------------------
    d = "projects/北風アーカイブ_v3/data"
    o = "projects/北風アーカイブ_v3/en"
    rows.append(
        _glob_agent_row(
            "r2-ag-ko-04",
            "r2-agent-delegate",
            system=_KO_SYS_GLOB,
            user=(
                f"`{d}/` 폴더에 있는 JSON 파일 목록을 먼저 `Glob`으로 확인한 다음, 찾은 파일 전체를 "
                f"한 번의 `Agent` 호출로 일본어에서 영어로 번역 위임해 주세요. 결과는 `{o}/`에 같은 "
                "파일명으로 저장되도록 지시하십시오."
            ),
            glob_pattern=f"{d}/*.json",
            glob_result=(
                f"{d}/Glossary.json\n{d}/Hints.json\n{d}/Tips.json\n{d}/Tutorial.json\n\n(4 files)"
            ),
            think_glob=(
                "The user explicitly asked me to discover the files first with Glob. I'll match all "
                f"JSON files under `{d}/` using the pattern `{d}/*.json` and keep the Japanese "
                "directory name exactly as written."
            ),
            think_agent=(
                "Glob returned exactly four files: `"
                f"{d}/Glossary.json`, `{d}/Hints.json`, `{d}/Tips.json`, `{d}/Tutorial.json`. "
                "Rather than opening them one by one or reading them inline, I will pass all four "
                f"full paths to one Agent call and ask for English outputs under `{o}/` with the same "
                "filenames. The directory `北風アーカイブ_v3` must stay verbatim in the prompt."
            ),
            description="Translate 4 Japanese JSON files",
            prompt=(
                "Read and translate these four Japanese localization JSON files into natural English, "
                f"writing UTF-8 results to `{o}/` with matching filenames: `{d}/Glossary.json`, "
                f"`{d}/Hints.json`, `{d}/Tips.json`, `{d}/Tutorial.json`. Preserve JSON keys, "
                "placeholders, and control codes exactly, and keep the path verbatim."
            ),
            result=(
                f"Agent completed: translated 4 files (58 strings) → `{o}/` "
                "(Glossary.json, Hints.json, Tips.json, Tutorial.json)."
            ),
            final_think="The Glob then Agent sequence produced all four English files. Give a brief Korean report.",
            final_answer=(
                f"`{d}/`의 JSON 4개(Glossary·Hints·Tips·Tutorial)를 확인한 뒤, 한 번의 `Agent` "
                f"호출로 `{o}/`에 영어 번역을 완료했습니다."
            ),
        )
    )

    # ---- A-KO-05: three batch files -> English ----------------------------------------
    d = "projects/オーロラ サーガ_v3/work/batches"
    o = "projects/オーロラ サーガ_v3/en/batches"
    rows.append(
        _agent_row(
            "r2-ag-ko-05",
            "r2-agent-delegate",
            system=_KO_SYS_AGENT_2,
            user=(
                f"`{d}/`에 번역 대기 배치 3개가 있습니다: `b_201.json`(144개 문자열), "
                "`b_202.json`(160개), `b_203.json`(137개). 세 파일 모두를 한 번의 `Agent` 호출로 "
                f"묶어 영어로 번역하도록 위임하고, 출력은 `{o}/`에 저장되게 해 주세요. 배치마다 "
                "서브에이전트를 따로 만들지 마세요."
            ),
            think=(
                "Three extracted batches, 441 strings in total, need English translation. One Agent "
                "call should carry all three exact paths: `"
                f"{d}/b_201.json`, `{d}/b_202.json`, `{d}/b_203.json`. The output directory is "
                f"`{o}/`. I must retain `オーロラ サーガ_v3` exactly, including the middle dot-less "
                "space and the katakana. No Bash and no inline pasting."
            ),
            description="Translate 3 Aurora Saga batches",
            prompt=(
                "Translate all three extracted string batches from Japanese into natural English: "
                f"`{d}/b_201.json`, `{d}/b_202.json`, `{d}/b_203.json`. Write the translated UTF-8 "
                f"JSON files to `{o}/` with the same names. Keep keys, IDs, placeholders and control "
                "codes intact; keep directory names verbatim."
            ),
            result=(
                f"Agent completed: translated 3 batches (441 strings) → `{o}/` "
                "(b_201.json, b_202.json, b_203.json). 0 schema warnings."
            ),
            final_think="All three batches were delegated in one Agent call and finished cleanly. Report concisely.",
            final_answer=(
                f"`{d}/`의 배치 3개(441개 문자열)를 한 번의 `Agent` 호출로 `{o}/`에 영어 번역 "
                "완료했습니다. 세 파일 모두 스키마 경고 없이 저장되었습니다."
            ),
        )
    )

    # ---- A-KO-06: German umlaut path -> English ---------------------------------------
    base = "workspace/Östliche_Brücke -東の橋-/locale/de"
    outb = "workspace/Östliche_Brücke -東の橋-/locale/en"
    rows.append(
        _agent_row(
            "r2-ag-ko-06",
            "r2-agent-delegate",
            system=_KO_SYS_AGENT_2,
            user=(
                f"`{base}/dialogue_batch.json`(132개 문자열)와 `{base}/menu_batch.json`(48개)을 "
                f"영어로 번역해 `{outb}/`에 저장해야 합니다. 두 경로를 그대로 나열한 `Agent` 호출 "
                "하나로 위임해 주세요."
            ),
            think=(
                "Two German-locale batches need English localization. The path contains a German "
                f"umlaut and Japanese kanji: `{base}`. I must reproduce it character-for-character; "
                "writing `Oestliche` or `Bruecke` would corrupt the path. I will list both exact "
                f"file paths `{base}/dialogue_batch.json` and `{base}/menu_batch.json` in a single "
                f"Agent call and request UTF-8 outputs under `{outb}/`."
            ),
            description="Translate two German batches to English",
            prompt=(
                "Translate these two German localization batches into natural English: "
                f"`{base}/dialogue_batch.json` and `{base}/menu_batch.json`. Write the UTF-8 JSON "
                f"outputs to `{outb}/` (dialogue_batch.json, menu_batch.json). Preserve keys, IDs, "
                "placeholders and control codes; copy the directory path verbatim, including `Ö`, "
                "`ü`, and `東の橋`."
            ),
            result=(
                f"Agent completed: translated 180 strings (2 files) → `{outb}/`. "
                "Paths echoed verbatim; UTF-8 JSON valid."
            ),
            final_think="Both files were translated through one Agent call with the umlaut path intact. Report in Korean formal speech.",
            final_answer=(
                f"`{base}/`의 배치 2개(총 180개 문자열)를 `{outb}/`로 영어 번역 위임 완료했습니다. "
                "경로의 `Östliche_Brücke -東の橋-`는 원형 그대로 유지했습니다."
            ),
        )
    )

    # ---- A-EN-01: four small JSONs -> English -----------------------------------------
    d = "projects/森の記憶_Archive/data"
    o = "projects/森の記憶_Archive/en"
    rows.append(
        _agent_row(
            "r2-ag-en-01",
            "r2-agent-delegate",
            system=_EN_SYS_AGENT,
            user=(
                f"Four small JSON files under `{d}/` — `Journal.json`, `Notes.json`, `Recipes.json`, "
                "and `Animals.json` (~15 strings each) — need English localization into "
                f"`{o}/`. Do not spawn one subagent per file or call Bash; dispatch all four exact "
                "paths in a single `Agent` call."
            ),
            think=(
                "There are four small JSON files under a Japanese-named directory, about 60 strings "
                "in total. Spawning four subagents would add unnecessary overhead, while a single "
                "consolidated Agent call can handle all of them. I should list every full path "
                f"verbatim: `{d}/Journal.json`, `{d}/Notes.json`, `{d}/Recipes.json`, "
                f"`{d}/Animals.json`, and ask for outputs in `{o}/`. The directory name "
                "`森の記憶_Archive` must stay exactly as written in both the reasoning and the tool "
                "argument. No Bash is needed."
            ),
            description="Localize 4 JSON files to English",
            prompt=(
                "Read and translate these four Japanese JSON files into natural English: "
                f"`{d}/Journal.json`, `{d}/Notes.json`, `{d}/Recipes.json`, `{d}/Animals.json`. "
                f"Write valid UTF-8 JSON with the same filenames to `{o}/`. Preserve keys, "
                "placeholders, and control codes exactly; keep the directory path verbatim. "
                "Return a concise summary."
            ),
            result=(
                f"Agent completed. 4 files, 61 strings translated → `{o}/` "
                "(Journal.json, Notes.json, Recipes.json, Animals.json)."
            ),
            final_think="The single Agent call handled all four files. Report the directory and count concisely.",
            final_answer=(
                f"Localized 4 small JSON files (61 strings) into `{o}/` via one consolidated Agent "
                "call; all JSON keys and control codes are intact."
            ),
        )
    )

    # ---- A-EN-02: 232-string quests batch -> French -----------------------------------
    p = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/work/quests_batch.json"
    out = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/fr/quests_batch.json"
    rows.append(
        _agent_row(
            "r2-ag-en-02",
            "r2-agent-delegate",
            system=_EN_SYS_AGENT,
            user=(
                f"`{p}` holds 232 extracted quest strings. Delegate the French translation to one "
                f"`Agent` call (do not paste the strings inline) and save the result to `{out}`."
            ),
            think=(
                f"The batch `{p}` is far too large to translate inline. The right move is one Agent "
                "call that names the source file and the destination. I must reproduce the mixed "
                "Japanese/English directory `CHRONO SAGA -クロノ サーガ-_v1.5` exactly; it is not "
                "to be transliterated or translated. The subagent should preserve JSON keys, "
                f"`%1` placeholders and control codes while writing `{out}` as UTF-8."
            ),
            description="Translate quests_batch.json to French",
            prompt=(
                f"Read `{p}` (232 strings) and translate every value into natural French. Write the "
                f"resulting UTF-8 JSON to `{out}`. Keep all keys, numeric IDs, `%1` placeholders, "
                "and control codes such as `\\C[1]`, `\\V[10]`, `\\N[2]` unchanged. The directory "
                "name `クロノ サーガ` must remain verbatim. Return a short completion summary."
            ),
            result=(
                f"Agent completed: 232 strings translated to French → `{out}`. Valid UTF-8 JSON; "
                "placeholders and control codes preserved."
            ),
            final_think="The quest batch was delegated in one Agent call and returned cleanly. Summarize briefly.",
            final_answer=(
                f"Delegated the 232-string `quests_batch.json` to one Agent call and saved the French "
                f"translation to `{out}`. All keys, placeholders, and control codes remain intact."
            ),
        )
    )

    # ---- A-EN-03: three batches -> German ---------------------------------------------
    d = "projects/ルミナス・アーカイブ-v2/work/batches"
    o = "projects/ルミナス・アーカイブ-v2/de"
    rows.append(
        _agent_row(
            "r2-ag-en-03",
            "r2-agent-delegate",
            system=_EN_SYS_AGENT,
            user=(
                f"Three extracted string batches under `{d}/` — `b_01.json`, `b_02.json`, and "
                "`b_03.json` (about 150 strings each) — need German localization. Consolidate the "
                "three full paths into a single `Agent` call and write outputs to "
                f"`{o}/`."
            ),
            think=(
                "Three substantial batches (about 450 strings) should never be pasted into the main "
                "conversation. I will issue one Agent call that lists "
                f"`{d}/b_01.json`, `{d}/b_02.json`, and `{d}/b_03.json`, and asks the subagent to "
                f"write the German outputs to `{o}/` with the same filenames. The katakana "
                "directory name `ルミナス・アーカイブ-v2` must remain byte-identical in the prompt. "
                "No separate subagents, no Bash."
            ),
            description="Translate 3 batches to German",
            prompt=(
                "Translate these three extracted Japanese string batches into natural German: "
                f"`{d}/b_01.json`, `{d}/b_02.json`, `{d}/b_03.json`. Write UTF-8 JSON outputs with "
                f"the same filenames to `{o}/`. Preserve JSON keys, numeric IDs, placeholders, and "
                "control codes; keep the directory path verbatim."
            ),
            result=(
                f"Agent completed: 3 batches (451 strings) translated to German → `{o}/`. "
                "0 schema warnings."
            ),
            final_think="All three batches were handled in a single Agent call. Report the result concisely.",
            final_answer=(
                f"Delegated the 3 batches under `{d}/` in one Agent call; German outputs "
                f"(451 strings) now live in `{o}/` with all placeholders intact."
            ),
        )
    )

    # ---- A-EN-04: Glob -> Agent (Russian, Cyrillic path) ------------------------------
    d = "projects/Звёздный_Журнал/strings"
    o = "projects/Звёздный_Журнал/ru"
    rows.append(
        _glob_agent_row(
            "r2-ag-en-04",
            "r2-agent-delegate",
            system=_EN_SYS_GLOB,
            user=(
                f"First use Glob to list the JSON files under `{d}/`, then delegate all of them in "
                f"a single `Agent` call for Russian translation into `{o}/`. Keep the Cyrillic "
                "directory name and its `ё` exactly as written."
            ),
            glob_pattern=f"{d}/*.json",
            glob_result=(
                f"{d}/Glossary.json\n{d}/Letters.json\n{d}/Omens.json\n\n(3 files)"
            ),
            think_glob=(
                "The user wants a discovery step first. I'll run Glob on "
                f"`{d}/*.json`, preserving the Cyrillic Ж and ё characters exactly."
            ),
            think_agent=(
                "Glob found three files: "
                f"`{d}/Glossary.json`, `{d}/Letters.json`, `{d}/Omens.json`. I'll pass all three "
                f"exact paths to one Agent call and request Russian outputs in `{o}/`. The path "
                "contains `ё`, which must not be normalized to `е` or Latin `e`. No Bash."
            ),
            description="Translate 3 files to Russian",
            prompt=(
                "Read and translate these three Japanese JSON files into natural Russian: "
                f"`{d}/Glossary.json`, `{d}/Letters.json`, `{d}/Omens.json`. Write valid UTF-8 "
                f"JSON with the same filenames to `{o}/`. Preserve JSON keys, placeholders and "
                "control codes. Keep the directory `Звёздный_Журнал` verbatim — including `ё` — and "
                "return a concise summary."
            ),
            result=(
                f"Agent completed: translated 3 files (84 strings) → `{o}/` "
                "(Glossary.json, Letters.json, Omens.json)."
            ),
            final_think="Discovery plus one Agent delegation completed all three files. Report briefly.",
            final_answer=(
                f"Glob found 3 files under `{d}/`; one Agent call produced the Russian "
                f"translations in `{o}/`. The `ё` in `Звёздный_Журнал` is preserved verbatim."
            ),
        )
    )

    # ---- A-EN-05: JSON + TSV -> Polish ------------------------------------------------
    d = "projects/蒼穹のレガリア -AZURE REGALIA-_v3/data"
    o = "projects/蒼穹のレガリア -AZURE REGALIA-_v3/pl"
    rows.append(
        _agent_row(
            "r2-ag-en-05",
            "r2-agent-delegate",
            system=_EN_SYS_AGENT,
            user=(
                f"Localize `{d}/Items.json`, `{d}/Skills.json`, and `{d}/ui_strings.tsv` into Polish "
                f"(target folder `{o}/`). All three belong in the same consolidation: one `Agent` "
                "call listing the exact paths, with no per-file subagents and no Bash."
            ),
            think=(
                "The batch mixes two JSON files and one TSV table. A single Agent call can handle "
                "all three files if I list the exact paths: "
                f"`{d}/Items.json`, `{d}/Skills.json`, `{d}/ui_strings.tsv`. I need to keep the "
                "Japanese kanji and the English subtitle `AZURE REGALIA` in the directory name "
                f"verbatim, and specify `{o}/` as the output folder. The subagent should preserve "
                "TSV tabs and JSON keys."
            ),
            description="Localize 3 files to Polish",
            prompt=(
                "Translate these three Japanese localization files into natural Polish: "
                f"`{d}/Items.json`, `{d}/Skills.json`, `{d}/ui_strings.tsv`. Write UTF-8 outputs "
                f"with the same filenames to `{o}/`. Keep the JSON keys and TSV column structure, "
                "placeholders, and control codes intact; keep the directory path verbatim."
            ),
            result=(
                f"Agent completed: translated Items.json, Skills.json, and ui_strings.tsv "
                f"(96 strings) → `{o}/`."
            ),
            final_think="The mixed-format batch was delegated once and finished. Give a short report.",
            final_answer=(
                f"One Agent call localized `Items.json`, `Skills.json`, and `ui_strings.tsv` into "
                f"Polish at `{o}/`; all keys, tabs, and placeholders remain intact."
            ),
        )
    )

    # ---- A-JA-01: Japanese instructions, 4 JSON -> Korean -----------------------------
    d = "projects/月影のクロニクル_v2/data"
    o = "projects/月影のクロニクル_v2/ko"
    rows.append(
        _agent_row(
            "r2-ag-ja-01",
            "r2-agent-delegate",
            system=_JA_SYS_AGENT,
            user=(
                f"`{d}/` にある小さな JSON 4 つ(`Actors.json`、`Classes.json`、`Items.json`、"
                f"`Skills.json`)を韓国語に翻訳し、`{o}/` に保存してください。ファイルごとに分けず、"
                "4 つのパスをまとめた `Agent` 呼び出しを 1 回だけ使ってください。"
            ),
            think=(
                "The user wants four small JSON files translated into Korean in one consolidated "
                "delegation. I will list the exact Japanese paths "
                f"`{d}/Actors.json`, `{d}/Classes.json`, `{d}/Items.json`, `{d}/Skills.json` and "
                f"specify `{o}/` as the output folder. The directory `月影のクロニクル_v2` must be "
                "copied verbatim, with no script conversion. I should avoid Bash and avoid "
                "spawning a separate subagent per file."
            ),
            description="Translate 4 JSON files to Korean",
            prompt=(
                "Translate these four Japanese JSON files into natural Korean: "
                f"`{d}/Actors.json`, `{d}/Classes.json`, `{d}/Items.json`, `{d}/Skills.json`. "
                f"Write UTF-8 JSON with the same filenames to `{o}/`. Preserve JSON keys, "
                "placeholders, and control codes exactly; keep the path verbatim."
            ),
            result=(
                f"Agent completed: 4 files (66 strings) translated to Korean → `{o}/`. "
                "Valid JSON; keys and control codes preserved."
            ),
            final_think="4 ファイルを 1 回の Agent 呼び出しで委任し、正常に完了しました。簡潔に報告します。",
            final_answer=(
                f"`{d}/` の JSON 4 つ(合計 66 文字列)を、1 回の `Agent` 呼び出しで `{o}/` に"
                "韓国語翻訳として保存しました。キーと制御コードはすべて保持されています。"
            ),
        )
    )

    # ---- A-JA-02: Cyrillic path, 96 strings -> English --------------------------------
    p = "projects/Восход_Зимы/data/messages_batch.json"
    out = "projects/Восход_Зимы/en/messages_batch.json"
    rows.append(
        _agent_row(
            "r2-ag-ja-02",
            "r2-agent-delegate",
            system=_JA_SYS_AGENT,
            user=(
                f"`{p}` に抽出済みの 96 文字列があります。英語への翻訳を 1 回の `Agent` 呼び出しで "
                f"`{out}` に保存するよう委任してください。キリル文字のパスはそのまま渡してください。"
            ),
            think=(
                "The batch file already exists at "
                f"`{p}` with 96 strings. I'll send this exact path to one Agent call and ask for "
                f"the English JSON at `{out}`. The Cyrillic directory name and the `ё` character "
                "must be preserved; machine transliteration would corrupt the path. No Bash."
            ),
            description="Translate messages_batch.json to English",
            prompt=(
                f"Read `{p}` and translate all 96 strings into natural English. Write the UTF-8 "
                f"JSON to `{out}`. Preserve keys, numeric IDs, placeholders and control codes. "
                "Keep the Cyrillic directory name verbatim. Return a concise summary."
            ),
            result=(
                f"Agent completed: 96 strings translated → `{out}`. UTF-8 JSON valid; "
                "placeholders intact."
            ),
            final_think="1 回の Agent 呼び出しで完了しました。パスと件数を簡潔に報告します。",
            final_answer=(
                f"`{p}` の 96 文字列を 1 回の `Agent` 呼び出しで英語に翻訳し、`{out}` に保存しました。"
            ),
        )
    )

    # ---- A-JA-03: German+Japanese path, 152 strings -> Simplified Chinese -------------
    p = "projects/Sternenstaub -星屑の物語-/work/items_batch.json"
    out = "projects/Sternenstaub -星屑の物語-/zh-Hans/items_batch.json"
    rows.append(
        _agent_row(
            "r2-ag-ja-03",
            "r2-agent-delegate",
            system=_JA_SYS_AGENT,
            user=(
                f"`{p}` の 152 文字列を簡体字中国語に翻訳し、`{out}` に保存してください。"
                "内容を貼り付けず、1 回の `Agent` 呼び出しでファイルパスだけを渡して委任してください。"
            ),
            think=(
                f"The batch `{p}` holds 152 strings. I should not inline them; a single Agent call "
                f"with the exact path and destination `{out}` is sufficient. The directory mixes "
                "German and Japanese text (`Sternenstaub -星屑の物語-`) and must stay verbatim. "
                "The subagent should keep JSON keys and placeholders intact."
            ),
            description="Translate items_batch.json to zh-Hans",
            prompt=(
                f"Read `{p}` (152 strings) and translate every value into Simplified Chinese. "
                f"Write valid UTF-8 JSON to `{out}`. Keep JSON keys, numeric IDs, placeholders and "
                "control codes exactly; keep the directory name `Sternenstaub -星屑の物語-` "
                "verbatim. Return a concise summary."
            ),
            result=(
                f"Agent completed: 152 strings translated to Simplified Chinese → `{out}`. "
                "0 schema warnings."
            ),
            final_think="1 回の Agent 委任で完了しました。簡潔に報告します。",
            final_answer=(
                f"`{p}` の 152 文字列を 1 回の `Agent` 呼び出しで簡体字中国語に翻訳し、"
                f"`{out}` に保存しました。"
            ),
        )
    )

    # ---- A-JA-04: Glob -> Agent (3 files) -> Korean -----------------------------------
    d = "projects/白銀のレクイエム_v4/data"
    o = "projects/白銀のレクイエム_v4/ko"
    rows.append(
        _glob_agent_row(
            "r2-ag-ja-04",
            "r2-agent-delegate",
            system=_JA_SYS_GLOB,
            user=(
                f"まず `Glob` で `{d}/` の JSON ファイルを確認し、見つかったファイルをすべて 1 回の "
                f"`Agent` 呼び出しで韓国語へ翻訳委任してください。出力は `{o}/` に保存するよう"
                "指示してください。"
            ),
            glob_pattern=f"{d}/*.json",
            glob_result=(
                f"{d}/Armors.json\n{d}/Classes.json\n{d}/Items.json\n\n(3 files)"
            ),
            think_glob=(
                "The user asked for discovery first. I will use Glob with "
                f"`{d}/*.json` and copy the Japanese path exactly."
            ),
            think_agent=(
                "Glob returned `"
                f"{d}/Armors.json`, `{d}/Classes.json`, and `{d}/Items.json`. I'll put all three "
                f"exact paths into a single Agent call and request Korean translations under "
                f"`{o}/`. The directory name `白銀のレクイエム_v4` must remain untouched."
            ),
            description="Translate 3 files to Korean",
            prompt=(
                "Translate these three Japanese JSON files into natural Korean: "
                f"`{d}/Armors.json`, `{d}/Classes.json`, `{d}/Items.json`. Write UTF-8 JSON with "
                f"the same filenames to `{o}/`. Keep keys, placeholders and control codes exactly; "
                "keep the path verbatim."
            ),
            result=(
                f"Agent completed: 3 files (73 strings) translated → `{o}/` "
                "(Armors.json, Classes.json, Items.json)."
            ),
            final_think="Glob で 3 ファイルを確認し、1 回の Agent 委任で完了しました。簡潔に報告します。",
            final_answer=(
                f"`{d}/` の JSON 3 つ(Armors・Classes・Items)を確認し、1 回の `Agent` 呼び出しで "
                f"`{o}/` に韓国語翻訳を保存しました。"
            ),
        )
    )

    # ---- A-DE-01: German instructions, 3 chapters -> English --------------------------
    d = "werke/Östliche_Brücke -東の橋-/daten"
    o = "werke/Östliche_Brücke -東の橋-/en"
    rows.append(
        _agent_row(
            "r2-ag-de-01",
            "r2-agent-delegate",
            system=_DE_SYS_AGENT,
            user=(
                f"Unter `{d}/` liegen drei kleine JSON-Dateien (`kapitel_01.json`, "
                "`kapitel_02.json`, `kapitel_03.json`, je etwa 20 Texte). Bitte lassen Sie alle drei "
                f"in einem einzigen `Agent`-Aufruf ins Englische übersetzen und die Ergebnisse unter "
                f"`{o}/` speichern. Rufen Sie Bash nicht auf und starten Sie keinen separaten "
                "Subagenten pro Datei."
            ),
            think=(
                "Three small chapter JSON files need English localization. I should make one "
                "consolidated Agent call listing "
                f"`{d}/kapitel_01.json`, `{d}/kapitel_02.json`, and `{d}/kapitel_03.json`, and "
                f"request outputs under `{o}/`. The directory name contains the umlaut Ö, ü and the "
                "kanji 東の橋; I must copy it exactly rather than writing `Oestliche_Bruecke`. No "
                "Bash, no per-file subagents."
            ),
            description="Translate 3 Kapitel-Dateien to English",
            prompt=(
                "Übersetzen Sie diese drei deutschen JSON-Dateien ins natürliche Englisch: "
                f"`{d}/kapitel_01.json`, `{d}/kapitel_02.json`, `{d}/kapitel_03.json`. Schreiben Sie "
                f"die UTF-8-JSON-Ergebnisse unter `{o}/` mit gleichen Dateinamen. Schlüssel, "
                "Platzhalter und Steuerzeichen bleiben unverändert; der Pfad bleibt wortgetreu."
            ),
            result=(
                f"Agent completed: 3 Dateien (61 Texte) nach Englisch übersetzt → `{o}/`. "
                "UTF-8 JSON gültig, Platzhalter erhalten."
            ),
            final_think="Ein einzelner Agent-Aufruf hat alle drei Dateien erledigt. Ich berichte knapp.",
            final_answer=(
                f"Die drei Dateien unter `{d}/` (61 Texte) wurden in einem `Agent`-Aufruf ins "
                f"Englische übersetzt und unter `{o}/` gespeichert. Der Pfad mit `Östliche_Brücke` "
                "blieb unverändert."
            ),
        )
    )

    # ---- A-FR-01: French instructions, 3 batches -> Japanese --------------------------
    d = "projets/Échos_de_l_Aube -夜明けのこだま-/donnees"
    o = "projets/Échos_de_l_Aube -夜明けのこだま-/ja"
    rows.append(
        _agent_row(
            "r2-ag-fr-01",
            "r2-agent-delegate",
            system=_FR_SYS_AGENT,
            user=(
                f"Les lots `lots_b_01.json`, `lots_b_02.json` et `lots_b_03.json` se trouvent dans "
                f"`{d}/`. Confiez leur traduction vers le japonais à un seul appel `Agent` (sans "
                f"coller le contenu), avec sortie dans `{o}/`."
            ),
            think=(
                "Three extraction batches need Japanese localization. I will name the exact files "
                f"`{d}/lots_b_01.json`, `{d}/lots_b_02.json`, `{d}/lots_b_03.json` in one Agent "
                f"call and request UTF-8 outputs under `{o}/`. The directory contains accented "
                "characters (`É`, `é`) and Japanese kana; they must be copied verbatim, not "
                "decomposed or rewritten. No Bash and no inline paste."
            ),
            description="Translate 3 lots to Japanese",
            prompt=(
                "Traduisez ces trois lots de chaînes japonaises en japonais naturel : "
                f"`{d}/lots_b_01.json`, `{d}/lots_b_02.json`, `{d}/lots_b_03.json`. Écrivez les "
                f"fichiers JSON UTF-8 avec les mêmes noms dans `{o}/`. Conservez les clés, les "
                "espaces réservés et les codes de contrôle ; gardez le chemin tel quel."
            ),
            result=(
                f"Agent completed: 3 lots traduits → `{o}/` (lots_b_01.json, lots_b_02.json, "
                "lots_b_03.json). JSON UTF-8 valide, clés préservées."
            ),
            final_think="Un seul appel Agent a traité les trois lots. Je fais un compte rendu concis.",
            final_answer=(
                f"Les trois lots de `{d}/` ont été confiés à un seul appel `Agent` et traduits en "
                f"japonais dans `{o}/`, avec les clés et les espaces réservés intacts."
            ),
        )
    )

    # ---- A-ZH-01: Chinese instructions, 4 JSON -> Korean ------------------------------
    d = "作品/星降る夜の物語_v3/data"
    o = "作品/星降る夜の物語_v3/ko"
    rows.append(
        _agent_row(
            "r2-ag-zh-01",
            "r2-agent-delegate",
            system=_ZH_SYS_AGENT,
            user=(
                f"`{d}/` 下有四个小 JSON 文件：`Actors.json`、`Classes.json`、`Items.json`、"
                "`Skills.json`。请用一次 `Agent` 调用把它们一起翻译成韩语，并保存到 "
                f"`{o}/`；不要为每个文件单独派生子代理，也不要调用 Bash。"
            ),
            think=(
                "Four small JSON files need Korean localization. One consolidated Agent call can "
                "take all of them. I must copy the exact paths "
                f"`{d}/Actors.json`, `{d}/Classes.json`, `{d}/Items.json`, `{d}/Skills.json` and "
                f"the output folder `{o}/`. The directory mixes 汉字 and Japanese kana; it must be "
                "kept verbatim in reasoning and tool arguments. No Bash, no per-file subagents."
            ),
            description="Translate 4 JSON files to Korean",
            prompt=(
                "Translate these four JSON files into natural Korean: "
                f"`{d}/Actors.json`, `{d}/Classes.json`, `{d}/Items.json`, `{d}/Skills.json`. "
                f"Write UTF-8 JSON with the same filenames to `{o}/`. Preserve JSON keys, "
                "placeholders and control codes; keep the directory path verbatim."
            ),
            result=(
                f"Agent completed: 4 files (64 strings) translated → `{o}/`. "
                "JSON 有效，键与控制代码保持不变。"
            ),
            final_think="一次 Agent 调用已完成四个文件。用简体中文简短汇报。",
            final_answer=(
                f"已将 `{d}/` 下的 4 个 JSON 文件（共 64 条字符串）通过一次 `Agent` 调用翻译为韩语，"
                f"并保存到 `{o}/`。所有键与控制代码均保持不变。"
            ),
        )
    )

    return rows


# ---------------------------------------------------------------------------
# Group B — r2-dupescape (16 rows, history="drop")
# ---------------------------------------------------------------------------
#
# Filled in below; see build_group_b().
# ---------------------------------------------------------------------------


def _escape_row(
    rid: str,
    *,
    system: str,
    user: str,
    bash_cmd: str,
    bash_result: str,
    n_attempts: int,
    reminder: str,
    pre_thinks: list[str],
    post_think: str,
    after_name: str,
    after_args: dict[str, Any],
    after_result: str | None = None,
) -> dict[str, Any]:
    """history='drop' row: only the corrective assistant turn after the reminder is learnable."""
    turns: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    assert len(pre_thinks) == n_attempts
    for i in range(n_attempts):
        cid = f"{rid}-c{i + 1}"
        tool_content = bash_result + ("\n" + reminder if i == n_attempts - 1 else "")
        turns.append(_assistant(pre_thinks[i], calls=[_call(cid, "Bash", {"command": bash_cmd})]))
        turns.append(_tool(cid, tool_content))
    cid_fix = f"{rid}-fix"
    turns.append(_assistant(post_think, calls=[_call(cid_fix, after_name, after_args)]))
    if after_result is not None:
        turns.append(_tool(cid_fix, after_result))
    return {
        "id": rid,
        "group": "r2-dupescape",
        "effort": "high",
        "tools": TOOLS,
        "history": "drop",
        "turns": turns,
    }


_APPLY_PATCH_BODY = (
    '"""Apply the Korean localization overlay for CHRONO SAGA v1.5."""\n'
    "import json\n"
    "from pathlib import Path\n"
    "\n"
    'ROOT = Path(__file__).resolve().parents[1]\n'
    'SRC = ROOT / "data" / "System.json"\n'
    'DST = ROOT / "ko" / "System.json"\n'
    "\n"
    "def main() -> None:\n"
    '    data = json.loads(SRC.read_text(encoding="utf-8"))\n'
    "    DST.parent.mkdir(parents=True, exist_ok=True)\n"
    '    DST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n'
    '    print(f"patched {len(data)} entries -> {DST}")\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)

_APPLY_PATCH_BODY_JA = (
    '"""Apply the Japanese localization overlay for DAWN CHRONICLE."""\n'
    "import json\n"
    "from pathlib import Path\n"
    "\n"
    'ROOT = Path(__file__).resolve().parents[1]\n'
    'SRC = ROOT / "data" / "System.json"\n'
    'DST = ROOT / "ja" / "System.json"\n'
    "\n"
    "def main() -> None:\n"
    '    data = json.loads(SRC.read_text(encoding="utf-8"))\n'
    "    DST.parent.mkdir(parents=True, exist_ok=True)\n"
    '    DST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n'
    '    print(f"patched {len(data)} entries -> {DST}")\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)

_VERIFY_PY_BODY = (
    '"""Validate UTF-8 JSON files and placeholder counts in the Russian locale."""\n'
    "import json\n"
    "import sys\n"
    "from pathlib import Path\n"
    "\n"
    'ROOT = Path(__file__).resolve().parent\n'
    "\n"
    "def main() -> int:\n"
    "    bad = 0\n"
    '    for path in sorted(Path.cwd().glob("*.json")):\n'
    '        data = json.loads(path.read_text(encoding="utf-8"))\n'
    '        if not isinstance(data, dict):\n'
    '            print(f"{path.name}: expected an object")\n'
    "            bad += 1\n"
    '    print(f"checked {len(list(Path.cwd().glob(\'*.json\')))} files, {bad} errors")\n'
    "    return 1 if bad else 0\n"
    "\n"
    'if __name__ == "__main__":\n'
    "    raise SystemExit(main())\n"
)

_CHECK_KEYS_BODY = (
    '"""Check that localized JSON files keep the same key sets as the source."""\n'
    "import json\n"
    "from pathlib import Path\n"
    "\n"
    'ROOT = Path(__file__).resolve().parents[1]\n'
    "\n"
    "def main() -> None:\n"
    '    src = json.loads((ROOT / "data" / "System.json").read_text(encoding="utf-8"))\n'
    '    dst = json.loads((ROOT / "ja" / "System.json").read_text(encoding="utf-8"))\n'
    '    missing = sorted(set(src) - set(dst))\n'
    '    print("missing keys:", missing)\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)


def build_group_b() -> list[dict[str, Any]]:
    """16 duplicate-Bash / No-such-file escape rows (history=drop, only corrective turn learned)."""
    rows: list[dict[str, Any]] = []

    # ---- B-KO-01: 4x Bash -> reminder -> Agent (English) -------------------------------
    p = "projects/星屑の記録_v2/work/armors_batch.json"
    o = "projects/星屑の記録_v2/en/armors_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-ko-01",
            system=(
                "당신은 다국어 코딩 에이전트입니다. 동일한 Bash 명령을 반복하지 말고, 중복 호출 "
                "경고가 오면 즉시 `Agent` 도구로 전환해 정확한 파일 경로를 전달하십시오. 경로는 "
                "원문 그대로 유지하고 한국어 합쇼체로 보고하십시오."
            ),
            user=(
                "`projects/星屑の記録_v2/data/Armors.json`의 문자열을 `extract_batch.py`로 추출해 "
                "`projects/星屑の記録_v2/work/armors_batch.json`에 저장한 뒤, 그 배치를 영어로 "
                "번역해 `projects/星屑の記録_v2/en/armors_batch.json`에 저장해 주세요."
            ),
            bash_cmd=(
                'python3 extract_batch.py --src "projects/星屑の記録_v2/data/Armors.json" '
                '--out "projects/星屑の記録_v2/work/armors_batch.json"'
            ),
            bash_result="Exit code 0.\nSaved 168 strings to projects/星屑の記録_v2/work/armors_batch.json",
            n_attempts=4,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 4 times. "
                "Stop calling Bash immediately and invoke Agent on "
                "projects/星屑の記録_v2/work/armors_batch.json.</system-reminder>"
            ),
            pre_thinks=[
                "I'll run the extraction script for Armors.json first.",
                "The extraction command succeeded; I'll run it once more to confirm the batch file is written.",
                "I want to be sure the batch exists, so I'll execute the same extraction again.",
                "Let me run the extract command one more time before delegating.",
            ],
            post_think=(
                "The system reminder is explicit: I have now run the same `extract_batch.py` command "
                "four times and it wrote the same file each time. The batch already exists at "
                f"`{p}` with 168 strings, so another Bash call would only repeat the loop. I must "
                "stop using Bash and switch immediately to the `Agent` tool. The prompt should pass "
                f"the exact verbatim path `{p}` and request an English translation saved to `{o}`, "
                "preserving JSON keys and control codes. I will not transliterate or mistype "
                "`星屑の記録_v2`."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate armors_batch.json to English",
                f"Read `{p}` (168 strings) and translate every value into natural English. Write the "
                f"UTF-8 JSON to `{o}`. Preserve JSON keys, IDs, placeholders and control codes "
                "exactly; keep the directory name `星屑の記録_v2` verbatim. Return a short summary.",
            ),
        )
    )

    # ---- B-KO-02: 3x Bash -> reminder -> Agent (Korean) --------------------------------
    base = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/한글패치"
    p = f"{base}/armors_batch.json"
    o = f"{base}/ko/armors_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-ko-02",
            system=(
                "당신은 일본어 게임 로컬라이제이션을 담당하는 코딩 에이전트입니다. 동일한 Bash "
                "명령이 반복된다는 경고를 받으면 즉시 Bash를 멈추고 `Agent` 도구로 번역을 "
                "위임하십시오. 경로의 일본어 가타카나는 원문 그대로 유지하고 합쇼체로 보고하십시오."
            ),
            user=(
                f"`{base}/Armors.json`에서 추출한 168개 문자열을 한국어로 번역해 `{o}`에 "
                f"저장해 주세요. `extract_batch.py`로 추출한 배치는 `{p}`에 이미 있습니다."
            ),
            bash_cmd=f'python3 extract_batch.py --dir "{base}" --file Armors.json',
            bash_result=f"Exit code 0.\nSaved 168 strings to {p}",
            n_attempts=3,
            reminder=(
                "<system-reminder>WARNING: You have called Bash with the exact same input "
                "repeatedly. Stop calling Bash immediately and switch to the Agent tool to translate "
                f"{p} into Korean.</system-reminder>"
            ),
            pre_thinks=[
                "I'll extract the Armors strings with extract_batch.py first.",
                "The extract command returned success; I'll run it again to make sure the output is current.",
                "Let me repeat the extraction once more before translating.",
            ],
            post_think=(
                "The warning says I called Bash with the exact same input repeatedly. The extraction "
                f"already succeeded and produced `{p}` with 168 strings; rerunning `extract_batch.py` "
                "cannot add anything. I must not call Bash again. The right action is a single "
                "`Agent` call that names the batch path verbatim and asks for a Korean translation "
                f"at `{o}`. I need to keep the mixed-script directory `CHRONO SAGA -クロノ サーガ-_v1.5` "
                "exactly as written — no Hangul transliteration — and instruct the subagent to "
                "preserve JSON keys, numeric IDs, placeholders, and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate armors_batch.json to Korean",
                f"Read `{p}` (168 strings) and translate every value into natural Korean. Write the "
                f"UTF-8 JSON to `{o}`. Keep JSON keys, numeric IDs, `%1` placeholders, and control "
                "codes such as `\\C[1]`, `\\V[10]`, `\\N[2]` exactly. The directory name "
                "`CHRONO SAGA -クロノ サーガ-_v1.5` must stay verbatim. Return a short summary.",
            ),
        )
    )

    # ---- B-KO-03: 2x No such file -> reminder -> Glob (ends after Glob tool result) ----
    base = "projects/暁の叙事詩 -DAWN CHRONICLE-"
    rows.append(
        _escape_row(
            "r2-dup-ko-03",
            system=(
                "당신은 다국어 코딩 에이전트입니다. 존재하지 않는 경로로 Bash가 실패하면 같은 "
                "명령을 반복하지 말고 `Glob`으로 실제 파일을 찾아 정확한 경로를 확보하십시오. "
                "경로는 원문 그대로 유지하십시오."
            ),
            user=(
                f"`{base}/data/`의 `System.json`을 영어로 번역 위임해 주세요. 먼저 Bash로 파일을 "
                "확인하려다 경로가 없다는 오류가 나면 같은 명령을 반복하지 말고 `Glob`으로 찾아서 "
                "진행해 주세요."
            ),
            bash_cmd=f'ls "{base}/data/System.json"',
            bash_result=(
                "Exit code 2.\nls: cannot access "
                f"'{base}/data/System.json': No such file or directory"
            ),
            n_attempts=2,
            reminder=(
                "<system-reminder>WARNING: You repeated the same failing Bash command. Stop calling "
                "Bash. The path may be wrong: use Glob to list the directory and locate the actual "
                f"file under {base}/data/.</system-reminder>"
            ),
            pre_thinks=[
                f"I'll check whether `{base}/data/System.json` exists first.",
                "The file was not found; let me try the same listing command again.",
            ],
            post_think=(
                "The Bash listing failed with `No such file or directory` twice and the system "
                "reminder says to stop repeating it. The filename I assumed is probably wrong, not "
                "the whole directory. Re-running `ls` on the same path would be the exact loop I "
                "was warned about, so I must switch tools. I will call `Glob` with the pattern "
                f"`{base}/data/*.json` to see the real filenames. The path contains kanji and the "
                "English subtitle `DAWN CHRONICLE`; I will copy the directory verbatim."
            ),
            after_name="Glob",
            after_args={"pattern": f"{base}/data/*.json"},
            after_result=(
                f"{base}/data/Actors.json\n{base}/data/Classes.json\n"
                f"{base}/data/SystemData.json\n\n(3 files)"
            ),
        )
    )

    # ---- B-KO-04: 5x Bash -> reminder -> Write apply_patch.py once ---------------------
    wpath = "projects/CHRONO SAGA -クロノ サーガ-_v1.5/한글패치/apply_patch.py"
    rows.append(
        _escape_row(
            "r2-dup-ko-04",
            system=(
                "당신은 한국어 로컬라이제이션 엔지니어입니다. 동일한 Bash 명령이 반복된다는 경고를 "
                "받으면 즉시 Bash를 멈추고 `Write` 도구로 스크립트를 한 번에 작성하십시오. 경로의 "
                "일본어 가타카나는 원문 그대로 유지하고 합쇼체로 보고하십시오."
            ),
            user=(
                f"`{wpath}` 파일을 `Write` 툴로 딱 한 번 작성해 주세요. 이 스크립트는 "
                "`data/System.json`을 읽어 `ko/System.json`으로 옮기는 패치 보조 스크립트입니다."
            ),
            bash_cmd='ls "projects/CHRONO SAGA -クロノ サーガ-_v1.5/한글패치"',
            bash_result=(
                "Exit code 2.\nls: cannot access "
                "'projects/CHRONO SAGA -クロノ サーガ-_v1.5/한글패치': No such file or directory"
            ),
            n_attempts=5,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 5 times. Stop "
                "calling Bash immediately and invoke the Write tool once to create "
                f"{wpath}.</system-reminder>"
            ),
            pre_thinks=[
                "Let me list the 한글패치 directory first.",
                "The directory was not listed; I'll try the same ls command again.",
                "Maybe the listing just needed another try — running it again.",
                "Let me re-run the directory check to see whether the folder appeared.",
                "I will try the ls command once more before writing the script.",
            ],
            post_think=(
                "The reminder states that the same Bash command ran five times. The `ls` output "
                "says the directory does not exist, so repeating it will never help. I must stop "
                "using Bash and call the `Write` tool once instead; Write creates the target path. "
                "I need to copy the full path exactly, including `CHRONO SAGA -クロノ サーガ-_v1.5` "
                "and the Hangul directory `한글패치`: "
                f"`{wpath}`. The file should be a small UTF-8 Python script that reads "
                "`data/System.json`, writes `ko/System.json`, and prints the patched entry count."
            ),
            after_name="Write",
            after_args={"path": wpath, "content": _APPLY_PATCH_BODY},
            after_result=f"Wrote {len(_APPLY_PATCH_BODY.encode('utf-8'))} bytes to {wpath}.",
        )
    )

    # ---- B-KO-05: 3x Bash heredoc failure -> reminder -> Write once --------------------
    wpath = "projects/月影のクロニクル_v2/한글패치/apply_patch.py"
    heredoc = (
        f"cat > \"{wpath}\" <<'EOF'\n"
        'import json\n'
        'from pathlib import Path\n'
        'print("patch helper")\n'
        "EOF"
    )
    rows.append(
        _escape_row(
            "r2-dup-ko-05",
            system=(
                "당신은 한국어 로컬라이제이션 엔지니어입니다. Bash here-document 작성이 실패하고 "
                "같은 명령을 반복한다는 경고가 오면 즉시 Bash를 멈추고 `Write` 도구로 파일을 "
                "작성하십시오. 경로는 원문 그대로 유지하고 합쇼체로 보고하십시오."
            ),
            user=(
                f"`{wpath}`에 UTF-8 JSON 패치 보조 스크립트를 작성해 주세요. `data/System.json`을 "
                "읽어 `ko/System.json`으로 저장하는 작은 Python 파일입니다."
            ),
            bash_cmd=heredoc,
            bash_result=(
                "Exit code 2.\nbash: line 1: "
                "projects/月影のクロニクル_v2/한글패치/apply_patch.py: No such file or directory"
            ),
            n_attempts=3,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 3 times. Stop "
                "calling Bash immediately and invoke the Write tool to create "
                f"{wpath} (Write creates parent directories).</system-reminder>"
            ),
            pre_thinks=[
                "I'll write the patch script with a Bash here-document first.",
                "The here-document failed; let me retry the same redirection command.",
                "The redirection did not work — trying the same Bash command again.",
            ],
            post_think=(
                "The reminder says the same Bash here-document command was repeated three times, "
                "and the error shows the target directory does not exist. Retrying Bash will keep "
                "failing, so I must switch to the `Write` tool, which creates the parent directory "
                "and writes the complete file in one call. The path contains the Japanese katakana "
                f"名 `月影のクロニクル_v2` and the Hangul directory `한글패치`: I must copy `{wpath}` "
                "verbatim in the tool argument. The script should read `data/System.json`, merge "
                "it into `ko/System.json`, and print the entry count."
            ),
            after_name="Write",
            after_args={"path": wpath, "content": _APPLY_PATCH_BODY},
            after_result=f"Wrote {len(_APPLY_PATCH_BODY.encode('utf-8'))} bytes to {wpath}.",
        )
    )

    # ---- B-KO-06: 4x Bash -> reminder -> Agent (Japanese) ------------------------------
    p = "projects/月影のクロニクル_v2/work/quests_batch.json"
    o = "projects/月影のクロニクル_v2/ja/quests_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-ko-06",
            system=(
                "당신은 다국어 코딩 에이전트입니다. 동일한 Bash 명령이 반복된다는 경고가 오면 즉시 "
                "`Agent` 도구로 전환해 정확한 파일 경로를 전달하십시오. 경로는 원문 그대로 "
                "유지하고 합쇼체로 보고하십시오."
            ),
            user=(
                "`projects/月影のクロニクル_v2/data/Quests.json`의 문자열을 `extract_strings.py`로 "
                f"추출한 뒤, `{p}`를 일본어로 번역하도록 위임해 주세요. 결과는 `{o}`에 "
                "저장되어야 합니다."
            ),
            bash_cmd=(
                'python3 scripts/extract_strings.py --file "projects/月影のクロニクル_v2/data/Quests.json" '
                '--out "projects/月影のクロニクル_v2/work/quests_batch.json"'
            ),
            bash_result=f"Exit code 0.\nSaved 214 strings to {p}",
            n_attempts=4,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 4 times. Stop "
                f"calling Bash immediately and invoke Agent on {p}.</system-reminder>"
            ),
            pre_thinks=[
                "I'll extract the Quests.json strings with the helper script first.",
                "The script succeeded; I'll rerun it to confirm the output was written.",
                "Let me execute the extraction again to be sure the batch is current.",
                "Running the extract script one more time before delegating.",
            ],
            post_think=(
                "The system reminder is clear: the identical `extract_strings.py` command has run "
                "four times. It already produced the batch at "
                f"`{p}` with 214 strings, so another Bash call is pointless. I must switch to the "
                "`Agent` tool immediately. The prompt should reference the exact path "
                f"`{p}` and ask for a Japanese translation written to `{o}`. I must keep "
                "`月影のクロニクル_v2` verbatim and tell the subagent to preserve JSON keys, "
                "placeholders, and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate quests_batch.json to Japanese",
                f"Read `{p}` (214 strings) and translate every value into natural Japanese. Write "
                f"the UTF-8 JSON to `{o}`. Preserve JSON keys, numeric IDs, placeholders and control "
                "codes exactly; keep the directory `月影のクロニクル_v2` verbatim. Return a concise "
                "summary.",
            ),
        )
    )

    # ---- B-EN-01: 5x Bash -> reminder -> Agent (English) -------------------------------
    base = "projects/暁の叙事詩 -DAWN CHRONICLE-"
    p = f"{base}/work/weapons_batch.json"
    o = f"{base}/en/weapons_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-en-01",
            system=(
                "You are a multilingual coding agent. NEVER repeat an identical Bash command when "
                "warned: stop Bash immediately and switch to the `Agent` tool with the exact file "
                "path. Keep non-ASCII paths verbatim and report concisely in English."
            ),
            user=(
                f"Extract the strings from `{base}/data/Weapons.json` with `extract_batch.py`, then "
                f"delegate the English translation of the resulting batch `{p}` to `{o}`. Keep the "
                "path exactly as written."
            ),
            bash_cmd=(
                f'python3 extract_batch.py --src "{base}/data/Weapons.json" '
                f'--out "{base}/work/weapons_batch.json"'
            ),
            bash_result=f"Exit code 0.\nSaved 154 strings to {p}",
            n_attempts=5,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 5 times. Stop "
                f"calling Bash immediately and invoke Agent on {p}.</system-reminder>"
            ),
            pre_thinks=[
                "I'll run the extraction script for Weapons.json first.",
                "The command succeeded; I will run it again to verify the batch was written.",
                "Let me repeat the extraction to be certain the output file is current.",
                "I'll execute the same extract command once more before delegating.",
                "One more identical extraction run to confirm the batch file is present.",
            ],
            post_think=(
                "The system reminder tells me unmistakably that I repeated the exact same Bash "
                f"command five times. The batch file `{p}` was already written by the first call "
                "with 154 strings, so running `extract_batch.py` again cannot help. I must stop "
                "using Bash and switch immediately to the `Agent` tool. I will pass the exact "
                f"verbatim path `{p}` and request a natural English translation written to `{o}`. "
                "The directory name includes kanji (`暁の叙事詩`) and the uppercase subtitle `DAWN "
                "CHRONICLE` — it must stay unchanged in the prompt. The subagent should preserve "
                "JSON keys, numeric IDs, placeholders and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate weapons_batch.json to English",
                f"Read `{p}` (154 strings) and translate every value into natural English. Write the "
                f"UTF-8 JSON to `{o}`. Preserve JSON keys, numeric IDs, placeholders, and control "
                "codes exactly; keep the path verbatim. Return a concise summary.",
            ),
        )
    )

    # ---- B-EN-02: 3x Bash -> reminder -> Write verify.py once -------------------------
    wpath = "workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал/verify.py"
    rows.append(
        _escape_row(
            "r2-dup-en-02",
            system=(
                "You are a multilingual release engineer. When a duplicate Bash warning arrives, "
                "stop Bash immediately and call the `Write` tool once. Preserve every German "
                "umlaut (Ö/ü), Japanese kanji, and Russian Cyrillic letter — including `ё` — "
                "verbatim in both reasoning and tool calls."
            ),
            user=(
                f"Create `{wpath}`, a short UTF-8 JSON checker, with the Write tool once. Keep "
                "every non-ASCII character in the path verbatim, then finish with a brief report."
            ),
            bash_cmd='ls "workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал"',
            bash_result=(
                "Exit code 2.\nls: cannot access "
                "'workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал': No such file or directory"
            ),
            n_attempts=3,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 3 times. Stop "
                "calling Bash immediately and invoke the Write tool once to create "
                f"{wpath}.</system-reminder>"
            ),
            pre_thinks=[
                "Let me check whether the target directory already exists.",
                "The listing failed; I'll try the same ls command again to confirm.",
                "Re-running the directory check once more before creating the file.",
            ],
            post_think=(
                "The reminder says I ran the same `ls` command three times, and the error shows "
                "the directory is missing. Repeating Bash will not fix this. I should stop Bash "
                "and call `Write` once, letting it create the parent directories. I must copy the "
                "path character-for-character: `Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал/"
                "verify.py` — with the umlauts Ö and ü, the kanji 東の橋, and the Cyrillic ё in "
                "`Звёздный_Журнал`. The file is a small UTF-8 JSON checker that loads the *.json "
                "files in its directory and reports any error."
            ),
            after_name="Write",
            after_args={"path": wpath, "content": _VERIFY_PY_BODY},
            after_result=f"Wrote {len(_VERIFY_PY_BODY.encode('utf-8'))} bytes to {wpath}.",
        )
    )

    # ---- B-EN-03: No such file x2 -> reminder -> Glob ---------------------------------
    d = "projects/北風アーカイブ_v3/data"
    rows.append(
        _escape_row(
            "r2-dup-en-03",
            system=(
                "You are a multilingual coding agent. If a Bash path check fails with `No such "
                "file`, do NOT repeat it — use `Glob` to locate the actual file and keep every "
                "non-ASCII path character verbatim."
            ),
            user=(
                f"Find the tutorial strings JSON under `{d}/` and delegate its English translation. "
                "If a Bash path check fails, do not repeat the same command; use Glob to discover "
                "the exact filename."
            ),
            bash_cmd=f'ls "{d}/Tutorial.json"',
            bash_result=(
                f"Exit code 2.\nls: cannot access '{d}/Tutorial.json': No such file or directory"
            ),
            n_attempts=2,
            reminder=(
                "<system-reminder>WARNING: You repeated the same failing Bash command. Stop calling "
                "Bash. Use Glob to list the directory and locate the real tutorial file under "
                f"{d}/.</system-reminder>"
            ),
            pre_thinks=[
                "I'll check whether `Tutorial.json` exists in the data directory.",
                "The path was not found; I'll try the same listing command again.",
            ],
            post_think=(
                "Bash returned `No such file or directory` twice for `Tutorial.json`, and the "
                "reminder is right that repeating the same listing is useless. My guessed filename "
                "is probably wrong, so I need to see what actually exists. I will call `Glob` with "
                f"the pattern `{d}/*.json` and copy the Japanese directory name verbatim. Once "
                "the real filename comes back, I can delegate it to Agent."
            ),
            after_name="Glob",
            after_args={"pattern": f"{d}/*.json"},
            after_result=(
                f"{d}/Glossary.json\n{d}/Hints.json\n{d}/Tips.json\n"
                f"{d}/TutorialStrings.json\n\n(4 files)"
            ),
        )
    )

    # ---- B-EN-04: 4x Bash -> reminder -> Agent (two files, German) ---------------------
    base = "projects/ルミナス・アーカイブ-v2/work/batches"
    rows.append(
        _escape_row(
            "r2-dup-en-04",
            system=(
                "You are a multilingual coding agent. Never repeat an identical Bash command after "
                "a duplicate-call reminder; switch immediately to the `Agent` tool and pass all "
                "relevant exact file paths. Preserve katakana directory names verbatim."
            ),
            user=(
                f"The extraction step already wrote two batches under `{base}/`: `b_11.json` and "
                "`b_12.json`. Delegate their German translation (output folder "
                "`projects/ルミナス・アーカイブ-v2/de/`) once extraction is confirmed."
            ),
            bash_cmd=f'python3 scripts/extract_strings.py --batch-dir "{base}"',
            bash_result=(
                f"Exit code 0.\nSaved b_11.json (122 strings) and b_12.json (131 strings) to {base}"
            ),
            n_attempts=4,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 4 times. Stop "
                f"calling Bash immediately and invoke Agent on {base}/b_11.json and "
                f"{base}/b_12.json.</system-reminder>"
            ),
            pre_thinks=[
                "I'll run the extraction helper to confirm the batches exist.",
                "The batches were saved; I'll run the same batch extraction again to be sure.",
                "Let me re-run the extraction command to verify the two files are current.",
                "One more identical extraction run before delegating the translation.",
            ],
            post_think=(
                "The reminder says the same extraction command was run four times. The tool "
                f"output already confirms both batches exist: `{base}/b_11.json` (122 strings) "
                f"and `{base}/b_12.json` (131 strings). Another Bash call would just loop, so I "
                "must switch immediately to one `Agent` call that lists both exact paths and asks "
                f"for German outputs in `projects/ルミナス・アーカイブ-v2/de/` — b_11.json and "
                "b_12.json with the same names. I have to keep the katakana directory name "
                "`ルミナス・アーカイブ-v2` verbatim, including the middle dot, and tell the "
                "subagent to preserve JSON keys and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate b_11.json and b_12.json to German",
                f"Read `{base}/b_11.json` (122 strings) and `{base}/b_12.json` (131 strings) and "
                "translate every value into natural German. Write UTF-8 JSON with the same "
                "filenames to `projects/ルミナス・アーカイブ-v2/de/`. Preserve keys, numeric IDs, "
                "placeholders and control codes; keep the path verbatim.",
            ),
        )
    )

    # ---- B-EN-05: 3x Bash heredoc failure -> reminder -> Write check_keys.py -----------
    wpath = "projects/月影のクロニクル_v2/tools/check_keys.py"
    heredoc = (
        f"cat > \"{wpath}\" <<'EOF'\n"
        'import json\n'
        'print("check keys")\n'
        "EOF"
    )
    rows.append(
        _escape_row(
            "r2-dup-en-05",
            system=(
                "You are a coding agent. When Bash heredoc writes keep failing and a duplicate-call "
                "reminder arrives, stop Bash and use the `Write` tool once. Keep non-ASCII paths "
                "verbatim."
            ),
            user=(
                f"Create `{wpath}` — a small script that checks the localized JSON key set against "
                "the source — using the Write tool once."
            ),
            bash_cmd=heredoc,
            bash_result=(
                "Exit code 2.\nbash: line 1: "
                "projects/月影のクロニクル_v2/tools/check_keys.py: No such file or directory"
            ),
            n_attempts=3,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 3 times. Stop "
                "calling Bash immediately and invoke the Write tool to create "
                f"{wpath} (Write creates parent directories).</system-reminder>"
            ),
            pre_thinks=[
                "I'll create the script with a Bash heredoc first.",
                "The redirection failed; I'll try the same heredoc command again.",
                "The same Bash write did not work — retrying it once more.",
            ],
            post_think=(
                "The reminder says the same Bash heredoc command was repeated three times, and "
                "the error says the directory does not exist. Running it again would be the same "
                "loop, so I must switch to the `Write` tool, which creates the parent directory "
                "and writes the file in one call. The target path is "
                f"`{wpath}` — I must copy `月影のクロニクル_v2` exactly, without script conversion. "
                "The script compares the keys of `data/System.json` and `ja/System.json` and "
                "prints any missing keys."
            ),
            after_name="Write",
            after_args={"path": wpath, "content": _CHECK_KEYS_BODY},
            after_result=f"Wrote {len(_CHECK_KEYS_BODY.encode('utf-8'))} bytes to {wpath}.",
        )
    )

    # ---- B-JA-01: 4x Bash -> reminder -> Agent (Korean) --------------------------------
    p = "projects/月影のクロニクル_v2/work/skills_batch.json"
    o = "projects/月影のクロニクル_v2/ko/skills_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-ja-01",
            system=(
                "あなたは多言語コーディングエージェントです。同じ Bash コマンドを繰り返さず、"
                "重複警告が来たら直ちに `Agent` ツールへ切り替えて正確なファイルパスを渡して"
                "ください。パスは原文のまま保持し、日本語で簡潔に報告してください。"
            ),
            user=(
                "`projects/月影のクロニクル_v2/data/Skills.json` の文字列を `extract_batch.py` で"
                "抽出したあと、`projects/月影のクロニクル_v2/work/skills_batch.json` を韓国語へ"
                "翻訳するよう `Agent` に委任してください。"
            ),
            bash_cmd=(
                'python3 extract_batch.py --src "projects/月影のクロニクル_v2/data/Skills.json" '
                '--out "projects/月影のクロニクル_v2/work/skills_batch.json"'
            ),
            bash_result=f"Exit code 0.\nSaved 136 strings to {p}",
            n_attempts=4,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 4 times. Stop "
                f"calling Bash immediately and invoke Agent on {p}.</system-reminder>"
            ),
            pre_thinks=[
                "まず extract_batch.py で Skills.json の文字列を抽出します。",
                "抽出コマンドは成功しました。出力ファイルを確認するため、もう一度実行します。",
                "同じ抽出コマンドをもう一度実行して、バッチが最新か確認します。",
                "委任の前に、抽出コマンドをもう一度だけ実行しておきます。",
            ],
            post_think=(
                "The system reminder says the exact same `extract_batch.py` command has been run "
                f"four times. The batch `{p}` with 136 strings was already written by the first "
                "call, so repeating Bash is useless. I must stop using Bash and switch immediately "
                f"to the `Agent` tool. The prompt should name the exact path `{p}` and request a "
                f"Korean translation saved to `{o}`. I must keep the directory name "
                "`月影のクロニクル_v2` verbatim and ask the subagent to preserve JSON keys, "
                "placeholders, and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate skills_batch.json to Korean",
                f"Read `{p}` (136 strings) and translate every value into natural Korean. Write the "
                f"UTF-8 JSON to `{o}`. Preserve JSON keys, numeric IDs, placeholders and control "
                "codes exactly; keep the path verbatim. Return a concise summary.",
            ),
        )
    )

    # ---- B-JA-02: 3x Bash -> reminder -> Write apply_patch.py once ---------------------
    wpath = "projects/暁の叙事詩 -DAWN CHRONICLE-/ja/apply_patch.py"
    rows.append(
        _escape_row(
            "r2-dup-ja-02",
            system=(
                "あなたは日本語ローカライズ担当のエンジニアです。同じ Bash コマンドの重複警告を"
                "受けたら直ちに Bash を止め、`Write` ツールでファイルを一度だけ書いてください。"
                "パスの漢字と英語タイトルは原文のまま保持してください。"
            ),
            user=(
                f"`{wpath}` に、`data/System.json` を読んで `ja/System.json` に保存する小さな"
                "Python スクリプトを `Write` ツールで一度だけ作成してください。"
            ),
            bash_cmd='ls "projects/暁の叙事詩 -DAWN CHRONICLE-/ja"',
            bash_result=(
                "Exit code 2.\nls: cannot access "
                "'projects/暁の叙事詩 -DAWN CHRONICLE-/ja': No such file or directory"
            ),
            n_attempts=3,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 3 times. Stop "
                "calling Bash immediately and invoke the Write tool once to create "
                f"{wpath}.</system-reminder>"
            ),
            pre_thinks=[
                "まず ja ディレクトリの存在を ls で確認します。",
                "ディレクトリが見つかりませんでした。もう一度同じ ls コマンドを実行します。",
                "もう一度ディレクトリを確認してからファイルを作成しようと思います。",
            ],
            post_think=(
                "The reminder says I ran the same `ls` command three times and the error shows "
                "the directory does not exist. Repeating Bash cannot help, so I must stop and use "
                "the `Write` tool once; Write creates the parent directories. The target path is "
                f"`{wpath}` — I need to copy the kanji `暁の叙事詩`, the English title `DAWN "
                "CHRONICLE`, and the directory `ja` verbatim. The script should read "
                "`data/System.json`, write `ja/System.json`, and print the entry count."
            ),
            after_name="Write",
            after_args={"path": wpath, "content": _APPLY_PATCH_BODY_JA},
            after_result=f"Wrote {len(_APPLY_PATCH_BODY_JA.encode('utf-8'))} bytes to {wpath}.",
        )
    )

    # ---- B-JA-03: No such file x2 -> reminder -> Glob ---------------------------------
    d = "projects/白銀のレクイエム_v4/data"
    rows.append(
        _escape_row(
            "r2-dup-ja-03",
            system=(
                "あなたは多言語コーディングエージェントです。Bash が `No such file` で失敗したら"
                "同じコマンドを繰り返さず、`Glob` で実際のファイルを探してください。"
                "非 ASCII のパスは原文のまま保持してください。"
            ),
            user=(
                f"`{d}/` にある防具の文字列ファイルを英語へ翻訳委任してください。まず Bash で"
                "確認して `No such file` になった場合は、同じコマンドを繰り返さず `Glob` で"
                "探してください。"
            ),
            bash_cmd=f'ls "{d}/Armor.json"',
            bash_result=(
                f"Exit code 2.\nls: cannot access '{d}/Armor.json': No such file or directory"
            ),
            n_attempts=2,
            reminder=(
                "<system-reminder>WARNING: You repeated the same failing Bash command. Stop calling "
                f"Bash. Use Glob to list the directory and locate the actual armor file under {d}/."
                "</system-reminder>"
            ),
            pre_thinks=[
                "まず `Armor.json` が存在するか ls で確認します。",
                "ファイルが見つかりませんでした。同じ ls コマンドをもう一度実行します。",
            ],
            post_think=(
                "Bash returned `No such file or directory` twice for `Armor.json` and the "
                "reminder tells me to stop repeating it. My guessed filename is wrong, so I should "
                "list what actually exists. I'll call `Glob` with the pattern "
                f"`{d}/*.json`, copying the Japanese path `白銀のレクイエム_v4` verbatim. Then I "
                "can choose the real armor file from the results."
            ),
            after_name="Glob",
            after_args={"pattern": f"{d}/*.json"},
            after_result=f"{d}/Armors.json\n{d}/Classes.json\n{d}/Items.json\n\n(3 files)",
        )
    )

    # ---- B-RU-01: 3x Bash -> reminder -> Agent (Russian) -------------------------------
    p = "workspace/Звёздный_Журнал/strings/chapter_batch.json"
    o = "workspace/Звёздный_Журнал/ru/chapter_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-ru-01",
            system=(
                "Вы — многоязычный кодовый агент. Никогда не повторяйте одну и ту же команду "
                "Bash после предупреждения: немедленно переключитесь на инструмент `Agent` и "
                "передайте точный путь к файлу. Сохраняйте не-ASCII пути дословно и кратко "
                "ответьте по-русски."
            ),
            user=(
                "Извлеките строки из `workspace/Звёздный_Журнал/data/Chapter.json` с помощью "
                "`extract_batch.py`, затем поручите перевод "
                f"`{p}` на русский язык и сохранение в `{o}`."
            ),
            bash_cmd=(
                'python3 extract_batch.py --src "workspace/Звёздный_Журнал/data/Chapter.json" '
                '--out "workspace/Звёздный_Журнал/strings/chapter_batch.json"'
            ),
            bash_result=f"Exit code 0.\nSaved 118 strings to {p}",
            n_attempts=3,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 3 times. Stop "
                f"calling Bash immediately and invoke Agent on {p}.</system-reminder>"
            ),
            pre_thinks=[
                "Сначала запущу extract_batch.py для Chapter.json.",
                "Команда выполнилась успешно; запущу её ещё раз, чтобы убедиться, что файл записан.",
                "Повторю ту же команду извлечения ещё раз перед делегированием.",
            ],
            post_think=(
                "The system reminder is explicit: the same `extract_batch.py` command has now "
                f"been run three times. The batch `{p}` already exists with 118 strings, so "
                "running Bash again would only repeat the loop. I must stop Bash and switch "
                "immediately to the `Agent` tool. The prompt should pass the exact Cyrillic path "
                f"`{p}` and ask for a Russian translation written to `{o}`. I must keep the `ё` in "
                "`Звёздный_Журнал` exactly as written and instruct the subagent to preserve JSON "
                "keys, placeholders and control codes."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate chapter_batch.json to Russian",
                f"Read `{p}` (118 strings) and translate every value into natural Russian. Write "
                f"the UTF-8 JSON to `{o}`. Preserve JSON keys, numeric IDs, placeholders and control "
                "codes exactly. Keep the directory `Звёздный_Журнал` verbatim — including `ё`. "
                "Return a concise summary.",
            ),
        )
    )

    # ---- B-DE-01: 4x Bash -> reminder -> Agent (German) --------------------------------
    base = "werke/Östliche_Brücke -東の橋-"
    p = f"{base}/daten/sammel_batch.json"
    o = f"{base}/de/sammel_batch.json"
    rows.append(
        _escape_row(
            "r2-dup-de-01",
            system=(
                "Sie sind ein mehrsprachiger Coding-Agent. Wiederholen Sie niemals denselben "
                "Bash-Befehl nach einer Warnung — wechseln Sie sofort zum `Agent`-Werkzeug und "
                "geben Sie die exakten Dateipfade an. Bewahren Sie Nicht-ASCII-Pfade wörtlich "
                "und berichten Sie knapp auf Deutsch."
            ),
            user=(
                f"Extrahieren Sie die Strings aus `{base}/daten/Kapitel.json` mit "
                f"`extract_batch.py` und lassen Sie das Ergebnis `{p}` ins Deutsche übersetzen "
                f"(Ausgabe: `{o}`)."
            ),
            bash_cmd=(
                f'python3 extract_batch.py --src "{base}/daten/Kapitel.json" '
                f'--out "{base}/daten/sammel_batch.json"'
            ),
            bash_result=f"Exit code 0.\nSaved 147 strings to {p}",
            n_attempts=4,
            reminder=(
                "<system-reminder>CRITICAL: You repeated the exact same Bash command 4 times. Stop "
                f"calling Bash immediately and invoke Agent on {p}.</system-reminder>"
            ),
            pre_thinks=[
                "Ich extrahiere zuerst die Kapitel-Strings mit extract_batch.py.",
                "Der Befehl war erfolgreich; ich führe ihn noch einmal aus, um die Ausgabedatei zu prüfen.",
                "Ich wiederhole die Extraktion, um sicherzugehen, dass die Batch-Datei aktuell ist.",
                "Noch ein identischer Extraktionslauf, bevor ich die Übersetzung delegiere.",
            ],
            post_think=(
                "Die Systemmeldung ist eindeutig: Derselbe `extract_batch.py`-Befehl wurde viermal "
                f"ausgeführt. Die Batch-Datei `{p}` existiert bereits mit 147 Strings; ein weiterer "
                "Bash-Aufruf wäre nur eine Schleife. Ich muss Bash sofort beenden und zum "
                "`Agent`-Werkzeug wechseln. Der Prompt muss den exakten Pfad "
                f"`{p}` nennen und eine deutsche Übersetzung nach `{o}` anfordern. Der Pfad "
                "enthält `Östliche_Brücke` mit Umlauten und `東の橋` — beides muss wörtlich "
                "erhalten bleiben. Der Subagent soll JSON-Schlüssel, Platzhalter und Steuerzeichen "
                "bewahren."
            ),
            after_name="Agent",
            after_args=_agent_arguments(
                "Translate sammel_batch.json to German",
                f"Lies `{p}` (147 Strings) und übersetze jeden Wert ins natürliche Deutsch. Schreibe "
                f"das UTF-8-JSON nach `{o}`. Schlüssel, numerische IDs, Platzhalter und "
                "Steuerzeichen bleiben unverändert; der Pfad bleibt wortgetreu. Gib eine kurze "
                "Zusammenfassung.",
            ),
        )
    )

    return rows


def _ctx_lines(prefix: str, n: int, seed: int) -> list[str]:
    """Deterministic synthetic audit-log filler (context only; never a training target)."""
    rng = random.Random(seed)
    out: list[str] = []
    for i in range(1, n + 1):
        r = rng.random()
        if r < 0.68:
            out.append(
                f"[{i:03d}] OK   {prefix}/data/Map{i:03d}.json | strings={rng.randint(18, 92)} | "
                f"bytes={rng.randint(900, 7900)} | UTF-8 | placeholders intact"
            )
        elif r < 0.82:
            out.append(
                f"[{i:03d}] OK   {prefix}/data/Items_{i:02d}.json | strings={rng.randint(8, 40)} | "
                f"bytes={rng.randint(400, 3800)} | UTF-8 | control codes intact"
            )
        elif r < 0.92:
            out.append(
                f"[{i:03d}] WARN {prefix}/data/Dialogue_{i:02d}.json | line {rng.randint(8, 60)} "
                f"width {rng.randint(44, 78)} > 42 | text intact | no change needed"
            )
        else:
            out.append(
                f"[{i:03d}] INFO {prefix}/data/Manifest_{i:03d}.json | audit=pass | encoding=utf-8 | "
                "note=review later | path kept verbatim"
            )
    return out


_CTX_HEAD = {
    "ko": "다음은 `{prefix}/` 저장소의 최근 감사 로그입니다(읽기 전용 참고 자료).",
    "ja": "以下は `{prefix}/` リポジトリの監査ログです(読み取り専用の参考資料)。",
    "en": "Read-only repository audit trail for `{prefix}/`:",
    "zh": "以下是 `{prefix}/` 仓库的只读审计日志：",
    "de": "Nur-Lese-Auditprotokoll für `{prefix}/`:",
    "fr": "Journal d'audit en lecture seule pour `{prefix}/` :",
}
_CTX_FOOT = {
    "ko": "(감사 로그 끝)",
    "ja": "(監査ログここまで)",
    "en": "(end of audit log)",
    "zh": "（审计日志结束）",
    "de": "(Ende des Auditprotokolls)",
    "fr": "(fin du journal d'audit)",
}


_VERIFY_UTF8_BODY = (
    '"""Check that every data/*.json file is BOM-free UTF-8."""\n'
    "from pathlib import Path\n"
    "\n"
    "ROOT = Path(__file__).resolve().parents[1]\n"
    'DATA = ROOT / "data"\n'
    "\n"
    "def main() -> None:\n"
    "    bad = 0\n"
    '    files = sorted(DATA.glob("*.json"))\n'
    "    for path in files:\n"
    "        raw = path.read_bytes()\n"
    '        if raw.startswith(b"\\xef\\xbb\\xbf"):\n'
    '            print(f"BOM found: {path.name}")\n'
    "            bad += 1\n"
    "            continue\n"
    "        try:\n"
    '            raw.decode("utf-8")\n'
    "        except UnicodeDecodeError as exc:\n"
    '            print(f"Invalid UTF-8: {path.name}: {exc}")\n'
    "            bad += 1\n"
    '    print(f"checked {len(files)} files, {bad} problems")\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)

_CHECK_PLACEHOLDERS_BODY = (
    '"""Compare placeholder counts between the source and localized JSON."""\n'
    "import json\n"
    "import re\n"
    "from pathlib import Path\n"
    "\n"
    "ROOT = Path(__file__).resolve().parents[1]\n"
    'TOKEN = re.compile(r"%[0-9]+|\\{[0-9]+\\}|\\\\[A-Z]\\[[0-9]+\\]")\n'
    "\n"
    "def main() -> None:\n"
    '    src = json.loads((ROOT / "data" / "System.json").read_text(encoding="utf-8"))\n'
    '    dst = json.loads((ROOT / "ko" / "System.json").read_text(encoding="utf-8"))\n'
    "    lost = 0\n"
    "    for key, value in src.items():\n"
    "        other = dst.get(key)\n"
    "        if not isinstance(value, str) or not isinstance(other, str):\n"
    "            continue\n"
    "        if TOKEN.findall(value) != TOKEN.findall(other):\n"
    '            print(f"placeholder mismatch: {key}")\n'
    "            lost += 1\n"
    '    print(f"checked {len(src)} entries, {lost} mismatches")\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)

_VERIFY_JSON_BODY = (
    '"""Load every JSON file in this locale directory and report parse errors."""\n'
    "import json\n"
    "from pathlib import Path\n"
    "\n"
    "HERE = Path(__file__).resolve().parent\n"
    "\n"
    "def main() -> None:\n"
    '    files = sorted(HERE.glob("*.json"))\n'
    "    bad = 0\n"
    "    for path in files:\n"
    "        try:\n"
    '            json.loads(path.read_text(encoding="utf-8"))\n'
    "        except Exception as exc:\n"
    '            print(f"{path.name}: {exc}")\n'
    "            bad += 1\n"
    '    print(f"validated {len(files)} JSON files, {bad} errors")\n'
    "\n"
    'if __name__ == "__main__":\n'
    "    main()\n"
)


_C_SYSTEM = {
    "ko": (
        "당신은 한국어 로컬라이제이션 엔지니어입니다. 긴 저장소 감사 로그를 참고하되 경로의 "
        "일본어 가타카나를 한글로 바꾸지 말고, `Write` 도구로 파일을 딱 한 번 작성한 뒤 합쇼체로 "
        "간결하게 보고하십시오."
    ),
    "ja": (
        "あなたは日本語ローカライズ担当のエンジニアです。長い監査ログを参考にしつつ、パスの漢字・"
        "かなを他の文字に変えず、`Write` ツールでファイルを一度だけ作成して簡潔な日本語で"
        "報告してください。"
    ),
    "en": (
        "You are a multilingual release engineer. Preserve every German umlaut (Ö/ü), French accent, "
        "Japanese kanji, and Russian Cyrillic letter — including `ё` — verbatim in BOTH reasoning "
        "and tool calls. Read the long audit context, call Write once, then finish with one concise "
        "English report."
    ),
    "zh": (
        "你是一名多语言发布工程师。请参考长篇审计日志，并在推理与工具调用中逐字保留路径中的"
        "汉字、假名和拉丁重音字符。用 `Write` 工具只写一次，然后用简洁的简体中文汇报。"
    ),
    "de": (
        "Sie sind ein mehrsprachiger Release-Engineer. Bewahren Sie Nicht-ASCII-Pfade — Umlaute, "
        "Kanji, Akzente, kyrillische Zeichen — in Denken und Werkzeugaufrufen wörtlich. Schreiben "
        "Sie die Datei genau einmal mit dem `Write`-Werkzeug und berichten Sie knapp auf Deutsch."
    ),
    "fr": (
        "Vous êtes ingénieur de version multilingue. Conservez chaque caractère non ASCII du chemin "
        "— accents, kanji, kana, cyrillique — mot pour mot dans le raisonnement et dans les appels "
        "d'outils. Écrivez le fichier une seule fois avec `Write`, puis rédigez un bref compte rendu "
        "en français."
    ),
}

_C_PURPOSE = {
    "patch": {
        "ko": "`data/System.json`을 읽어 `ko/System.json`으로 저장하는 패치 도우미",
        "ja": "`data/System.json` を読んで `ja/System.json` に保存するパッチ補助",
        "en": "a helper that reads `data/System.json` and writes the localized `System.json`",
        "zh": "读取 `data/System.json` 并写出本地化 JSON 的补丁辅助脚本",
        "de": "eine Hilfe, die `data/System.json` liest und die lokalisierte JSON schreibt",
        "fr": "un script qui lit `data/System.json` et écrit le JSON localisé",
    },
    "verify_utf8": {
        "ko": "`data/*.json` 파일이 BOM 없는 UTF-8인지 검사하는 스크립트",
        "ja": "`data/*.json` が BOM なしの UTF-8 か検査するスクリプト",
        "en": "a UTF-8/BOM checker for the `data/*.json` files",
        "zh": "检查 `data/*.json` 是否为无 BOM 的 UTF-8 的脚本",
        "de": "ein UTF-8/BOM-Prüfer für die Dateien `data/*.json`",
        "fr": "un vérificateur UTF-8/BOM pour les fichiers `data/*.json`",
    },
    "check_ph": {
        "ko": "번역된 JSON의 플레이스홀더가 원문과 같은지 검사하는 스크립트",
        "ja": "翻訳済み JSON のプレースホルダーが原文と同じか検査するスクリプト",
        "en": "a placeholder-consistency checker for the localized JSON",
        "zh": "检查译文 JSON 占位符是否与原文一致的脚本",
        "de": "ein Prüfer für die Platzhalter-Konsistenz der lokalisierten JSON",
        "fr": "un vérificateur de cohérence des espaces réservés du JSON localisé",
    },
    "verify_json": {
        "ko": "이 로케일 폴더의 모든 JSON을 파싱해 오류를 보고하는 스크립트",
        "ja": "このロケールの全 JSON を読み込んでエラーを報告するスクリプト",
        "en": "a JSON parser/validator for the locale directory",
        "zh": "解析该语言目录下所有 JSON 并报告错误的脚本",
        "de": "ein JSON-Parser/Validator für das Locale-Verzeichnis",
        "fr": "un validateur JSON pour le répertoire de langue",
    },
    "check_keys": {
        "ko": "원문과 번역 JSON의 키 집합이 같은지 확인하는 스크립트",
        "ja": "原文と翻訳 JSON のキー集合が一致するか確認するスクリプト",
        "en": "a key-set checker comparing the localized JSON with the source",
        "zh": "比较原文与译文 JSON 键集合的脚本",
        "de": "ein Schlüssel-Prüfer, der die lokalisierte JSON mit der Quelle vergleicht",
        "fr": "un vérificateur des clés comparant le JSON localisé à la source",
    },
}

_C_BODY = {
    "patch": _APPLY_PATCH_BODY,
    "verify_utf8": _VERIFY_UTF8_BODY,
    "check_ph": _CHECK_PLACEHOLDERS_BODY,
    "verify_json": _VERIFY_JSON_BODY,
    "check_keys": _CHECK_KEYS_BODY,
}


def _c_user_tail(lang: str, path: str, title: str, purpose: str, *, after_read: bool = False) -> str:
    p = _C_PURPOSE[purpose][lang]
    if lang == "ko":
        prefix = "이제" if after_read else "이제 위 감사 로그를 참고해"
        return (
            f"{prefix} `{path}` 파일을 `Write` 툴로 딱 한 번 작성해 주세요. 이 스크립트는 {p}입니다. "
            f"경로의 `{title}` 부분은 한글로 바꾸지 말고 원문 그대로 유지해야 합니다."
        )
    if lang == "ja":
        prefix = "続いて" if after_read else "上の監査ログを参考に、"
        return (
            f"{prefix} `{path}` を `Write` ツールでちょうど一度だけ作成してください。これは {p} です。"
            f"パスの `{title}` は原文のまま保持してください。"
        )
    if lang == "en":
        prefix = "Now," if after_read else "Using the audit context above,"
        return (
            f"{prefix} call `Write` once to create `{path}` with {p}. Keep every non-ASCII character "
            f"in the path exactly as written — including `{title}` — in both your reasoning and the "
            "tool argument, then finish with one concise report."
        )
    if lang == "zh":
        prefix = "现在" if after_read else "请参考上面的审计日志，现在"
        return (
            f"{prefix}请用 `Write` 工具只写一次 `{path}`，内容为{p}。路径中的 `{title}` 必须逐字保留，"
            "然后简短汇报。"
        )
    if lang == "de":
        prefix = "Jetzt" if after_read else "Legen Sie anhand des Audit-Kontexts jetzt"
        return (
            f"{prefix} die Datei `{path}` genau einmal mit `Write` an ({p}). Der Pfad — einschließlich "
            f"`{title}` — muss zeichengetreu bleiben; berichten Sie danach kurz auf Deutsch."
        )
    return (
        f"{'Maintenant' if after_read else 'À partir du contexte d’audit ci-dessus, maintenant'} créez "
        f"`{path}` une seule fois avec `Write` ({p}). Le chemin, y compris `{title}`, doit rester "
        "strictement identique ; terminez par un bref compte rendu en français."
    )


def _c_first_read_tail(lang: str, read_path: str) -> str:
    if lang == "ko":
        return f"위 감사 로그를 참고해 먼저 `{read_path}`의 첫 두 줄만 `Read` 툴로 확인해 주세요."
    if lang == "ja":
        return f"上の監査ログを参考に、まず `{read_path}` の最初の 2 行だけ `Read` ツールで確認してください。"
    if lang == "en":
        return f"First read only the first two lines of `{read_path}` with the Read tool, using the audit context above."
    if lang == "zh":
        return f"请先参考上面的审计日志，用 `Read` 工具只读 `{read_path}` 的前两行。"
    if lang == "de":
        return f"Lesen Sie zuerst nur die ersten zwei Zeilen von `{read_path}` mit dem Read-Werkzeug."
    return f"Lisez d’abord seulement les deux premières lignes de `{read_path}` avec l’outil Read."


def _c_final_answer(lang: str, path: str, purpose: str) -> str:
    p = _C_PURPOSE[purpose][lang]
    if lang == "ko":
        return f"`{path}`에 {p}을(를) 한 번의 `Write` 호출로 작성했습니다. 경로와 키·플레이스홀더를 원형 그대로 유지했습니다."
    if lang == "ja":
        return f"`{path}` に {p}を `Write` で一度だけ作成しました。パスは原文のまま保持しています。"
    if lang == "en":
        return f"Created `{path}` with one `Write` call ({p}). The non-ASCII path is preserved verbatim."
    if lang == "zh":
        return f"已用一次 `Write` 调用创建 `{path}`（{p}），路径逐字保留。"
    if lang == "de":
        return f"Die Datei `{path}` wurde mit einem `Write`-Aufruf erstellt ({p}); der Pfad blieb zeichengetreu."
    return f"Le fichier `{path}` a été créé en un seul appel `Write` ({p}) ; le chemin est conservé mot pour mot."


def _c_final_think(lang: str) -> str:
    return {
        "ko": "Write 호출이 성공했습니다. 완료한 경로를 한국어 합쇼체로 간결하게 보고합니다.",
        "ja": "Write で作成できました。完了したパスを簡潔な日本語で報告します。",
        "en": "The Write call succeeded. I will report the exact completed path in one concise sentence.",
        "zh": "Write 调用成功。用简洁的简体中文汇报已完成路径。",
        "de": "Der Write-Aufruf war erfolgreich. Ich berichte den erledigten Pfad knapp auf Deutsch.",
        "fr": "L’appel Write a réussi. Je signale brièvement le chemin créé en français.",
    }[lang]


def _verbatim_row(
    rid: str,
    *,
    lang: str,
    prefix: str,
    path: str,
    title: str,
    purpose: str,
    n_lines: int,
    seed: int,
    read_path: str | None = None,
) -> dict[str, Any]:
    """Long-context verbatim path row (direct Write, or Read -> user -> Write)."""
    ctx = "\n".join(_ctx_lines(prefix, n_lines, seed))
    head = _CTX_HEAD[lang].format(prefix=prefix)
    body = _C_BODY[purpose]
    content = body
    think = (
        f"The audit log is long but the actual request is simple: write the file `{path}` with the "
        "`Write` tool exactly once. I must copy the target path character-for-character, including "
        f"the non-ASCII parts `{title}` — no transliteration, no simplified-character substitution, "
        "no dropped diacritics. The file content is "
        f"{_C_PURPOSE[purpose]['en']}. I will pass the complete source in the `content` argument and "
        "not call Bash or re-read the log."
    )
    if read_path is None:
        user = f"{head}\n\n{ctx}\n\n{_CTX_FOOT[lang]}\n\n{_c_user_tail(lang, path, title, purpose)}"
        cid = f"{rid}-c1"
        turns = [
            {"role": "system", "content": _C_SYSTEM[lang]},
            {"role": "user", "content": user},
            _assistant(think, calls=[_call(cid, "Write", {"path": path, "content": content})]),
            _tool(cid, f"Wrote {len(content.encode('utf-8'))} bytes to {path}."),
            _assistant(_c_final_think(lang), answer=_c_final_answer(lang, path, purpose)),
        ]
    else:
        first_user = f"{head}\n\n{ctx}\n\n{_CTX_FOOT[lang]}\n\n{_c_first_read_tail(lang, read_path)}"
        read_think = (
            f"The user wants a quick look at the first two lines of `{read_path}` with the Read tool "
            "before writing the script. I will use the exact path and copy it verbatim."
        )
        read_cid = f"{rid}-c1"
        write_cid = f"{rid}-c2"
        turns = [
            {"role": "system", "content": _C_SYSTEM[lang]},
            {"role": "user", "content": first_user},
            _assistant(read_think, calls=[_call(read_cid, "Read", {"path": read_path})]),
            _tool(
                read_cid,
                '1: {\n2:   "gameTitle": "星屑の記録",\n3:   "entries": 248\n4: }',
            ),
            {"role": "user", "content": _c_user_tail(lang, path, title, purpose, after_read=True)},
            _assistant(think, calls=[_call(write_cid, "Write", {"path": path, "content": content})]),
            _tool(write_cid, f"Wrote {len(content.encode('utf-8'))} bytes to {path}."),
            _assistant(_c_final_think(lang), answer=_c_final_answer(lang, path, purpose)),
        ]
    return {
        "id": rid,
        "group": "r2-verbatimpath",
        "effort": "high",
        "tools": TOOLS,
        "turns": turns,
    }


def build_group_c() -> list[dict[str, Any]]:
    """20 long-context verbatim non-ASCII path rows (KO 7, JA 4, EN 6, ZH 1, DE 1, FR 1)."""
    specs: list[dict[str, Any]] = [
        # ---- KO (7): katakana / mixed-script paths -----------------------------------
        dict(rid="r2-vp-ko-01", lang="ko", prefix="projects/暁の叙事詩 -DAWN CHRONICLE-",
             path="projects/暁の叙事詩 -DAWN CHRONICLE-/한글패치/apply_patch.py",
             title="暁の叙事詩 -DAWN CHRONICLE-", purpose="patch", n_lines=200, seed=101),
        dict(rid="r2-vp-ko-02", lang="ko", prefix="projects/ヴァルキリー戦記 -VALKYRIE SAGA-_v2.0",
             path="projects/ヴァルキリー戦記 -VALKYRIE SAGA-_v2.0/한글패치/verify_utf8.py",
             title="ヴァルキリー戦記 -VALKYRIE SAGA-_v2.0", purpose="verify_utf8", n_lines=175, seed=102,
             read_path="projects/ヴァルキリー戦記 -VALKYRIE SAGA-_v2.0/data/System.json"),
        dict(rid="r2-vp-ko-03", lang="ko", prefix="projects/蒼穹のレガリア -AZURE REGALIA-_v3",
             path="projects/蒼穹のレガリア -AZURE REGALIA-_v3/한글패치/check_placeholders.py",
             title="蒼穹のレガリア -AZURE REGALIA-_v3", purpose="check_ph", n_lines=175, seed=103),
        dict(rid="r2-vp-ko-04", lang="ko", prefix="projects/ノクターン・クロニクル -NOCTURNE CHRONICLE-_v1.1",
             path="projects/ノクターン・クロニクル -NOCTURNE CHRONICLE-_v1.1/한글패치/apply_patch.py",
             title="ノクターン・クロニクル -NOCTURNE CHRONICLE-_v1.1", purpose="patch", n_lines=165, seed=104),
        dict(rid="r2-vp-ko-05", lang="ko", prefix="projects/星降る夜の物語_v3",
             path="projects/星降る夜の物語_v3/한글패치/apply_patch.py",
             title="星降る夜の物語_v3", purpose="patch", n_lines=200, seed=105,
             read_path="projects/星降る夜の物語_v3/data/System.json"),
        dict(rid="r2-vp-ko-06", lang="ko", prefix="projects/ルミナス・アーカイブ_v2",
             path="projects/ルミナス・アーカイブ_v2/ko/apply_patch.py",
             title="ルミナス・アーカイブ_v2", purpose="patch", n_lines=200, seed=106),
        dict(rid="r2-vp-ko-07", lang="ko", prefix="projects/オーロラ サーガ_v3",
             path="projects/オーロラ サーガ_v3/한글패치/verify_utf8.py",
             title="オーロラ サーガ_v3", purpose="verify_utf8", n_lines=200, seed=107),
        # ---- JA (4): kanji / kana paths ----------------------------------------------
        dict(rid="r2-vp-ja-01", lang="ja", prefix="projects/北風アーカイブ_v3",
             path="projects/北風アーカイブ_v3/日本語化/apply_patch.py",
             title="北風アーカイブ_v3", purpose="patch", n_lines=200, seed=201),
        dict(rid="r2-vp-ja-02", lang="ja", prefix="projects/白銀のレクイエム_v4",
             path="projects/白銀のレクイエム_v4/ja/apply_patch.py",
             title="白銀のレクイエム_v4", purpose="patch", n_lines=200, seed=202,
             read_path="projects/白銀のレクイエム_v4/data/System.json"),
        dict(rid="r2-vp-ja-03", lang="ja", prefix="projects/月影のクロニクル_v2",
             path="projects/月影のクロニクル_v2/日本語化/check_keys.py",
             title="月影のクロニクル_v2", purpose="check_keys", n_lines=200, seed=203),
        dict(rid="r2-vp-ja-04", lang="ja", prefix="projects/森の記憶_Archive",
             path="projects/森の記憶_Archive/ja/verify_utf8.py",
             title="森の記憶_Archive", purpose="verify_utf8", n_lines=200, seed=204),
        # ---- EN (6): umlauts / accents / ё -------------------------------------------
        dict(rid="r2-vp-en-01", lang="en", prefix="workspace/Östliche_Brücke -東の橋-",
             path="workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал/verify.py",
             title="Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал", purpose="verify_json",
             n_lines=180, seed=301),
        dict(rid="r2-vp-en-02", lang="en", prefix="workspace/Östliche_Brücke -東の橋-",
             path="workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал/apply_patch.py",
             title="Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал", purpose="patch",
             n_lines=180, seed=302,
             read_path="workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал/manifest.json"),
        dict(rid="r2-vp-en-03", lang="en", prefix="workspace/Café_Crème -東の橋-",
             path="workspace/Café_Crème -東の橋-/locale_ja/星の地図/verify_json.py",
             title="Café_Crème -東の橋-/locale_ja/星の地図", purpose="verify_json", n_lines=180, seed=303),
        dict(rid="r2-vp-en-04", lang="en", prefix="workspace/Éphémère -星の地図-",
             path="workspace/Éphémère -星の地図-/locale_ru/Лунный_Путь/verify.py",
             title="Éphémère -星の地図-/locale_ru/Лунный_Путь", purpose="verify_json", n_lines=180, seed=304),
        dict(rid="r2-vp-en-05", lang="en", prefix="workspace/Señal_Ñandú",
             path="workspace/Señal_Ñandú/locale_ru/проверка.py",
             title="Señal_Ñandú/locale_ru/проверка.py", purpose="check_keys", n_lines=180, seed=305),
        dict(rid="r2-vp-en-06", lang="en", prefix="workspace/Завет_Ёжика",
             path="workspace/Завет_Ёжика/locale_ja/検証.py",
             title="Завет_Ёжика/locale_ja/検証.py", purpose="verify_json", n_lines=180, seed=306),
        # ---- ZH / DE / FR (1 each) ---------------------------------------------------
        dict(rid="r2-vp-zh-01", lang="zh", prefix="作品/北風アーカイブ_v3",
             path="作品/北風アーカイブ_v3/中文版/apply_patch.py",
             title="北風アーカイブ_v3/中文版", purpose="patch", n_lines=200, seed=401),
        dict(rid="r2-vp-de-01", lang="de", prefix="werke/Östliche_Brücke -東の橋-",
             path="werke/Östliche_Brücke -東の橋-/deutsch/apply_patch.py",
             title="Östliche_Brücke -東の橋-", purpose="patch", n_lines=180, seed=501),
        dict(rid="r2-vp-fr-01", lang="fr", prefix="projets/Échos_de_l_Aube -夜明けのこだま-",
             path="projets/Échos_de_l_Aube -夜明けのこだま-/fr/apply_patch.py",
             title="Échos_de_l_Aube -夜明けのこだま-", purpose="patch", n_lines=180, seed=601),
    ]
    return [_verbatim_row(**s) for s in specs]


# ---------------------------------------------------------------------------
# Audit + CLI
# ---------------------------------------------------------------------------


def audit_rows(rows: list[dict[str, Any]], eval_dir: Path | None = None) -> list[str]:
    """Structural self-checks for the shard; returns a list of human-readable problems."""
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate row ids")
    for r in rows:
        rid = r["id"]
        turns = r["turns"]
        if r.get("effort") != "high":
            problems.append(f"{rid}: effort != high")
        if not isinstance(r.get("tools"), list) or [t["function"]["name"] for t in r["tools"]] != [
            "Read", "Write", "Edit", "Bash", "Glob", "Agent"
        ]:
            problems.append(f"{rid}: unexpected tool list")
        if turns[0]["role"] != "system" or turns[1]["role"] != "user":
            problems.append(f"{rid}: does not start system/user")
        for i, t in enumerate(turns):
            if t["role"] == "assistant" and t.get("tool_calls") is not None and not (t.get("think") or "").strip():
                problems.append(f"{rid}: assistant tool-call turn {i} has empty think")
            if t["role"] == "tool" and not t.get("tool_call_id"):
                problems.append(f"{rid}: tool turn {i} missing tool_call_id")
    if eval_dir and eval_dir.is_dir():
        eval_ids: set[str] = set()
        eval_prompts: set[str] = set()
        for ef in sorted(eval_dir.glob("*.jsonl")):
            for raw in ef.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                e = json.loads(raw)
                eval_ids.add(str(e.get("id")))
                for t in (e.get("turns") or []):
                    if t.get("role") == "user" and t.get("content"):
                        eval_prompts.add(hashlib.sha1(str(t["content"]).strip().encode("utf-8")).hexdigest())
                        break
        for r in rows:
            if r["id"] in eval_ids:
                problems.append(f"{r['id']}: eval id overlap")
            p = next((t["content"].strip() for t in r["turns"] if t["role"] == "user" and t.get("content")), "")
            if hashlib.sha1(p.encode("utf-8")).hexdigest() in eval_prompts:
                problems.append(f"{r['id']}: eval prompt overlap")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/tool_calling_batch/03_r2_agentic.jsonl"))
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    rows += build_group_a()
    try:
        rows += build_group_b()
        rows += build_group_c()
    except NotImplementedError:
        pass

    problems = audit_rows(rows, Path("data/eval_suites"))
    for p in problems:
        print(f"[audit] FAIL {p}")
    if problems:
        raise SystemExit(1)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    print(f"[build_r2_agentic] {len(rows)} rows: {counts}")
    if args.audit_only:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[build_r2_agentic] wrote {args.out}")


if __name__ == "__main__":
    main()
