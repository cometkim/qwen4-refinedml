# ruff: noqa: RUF001, RUF002
"""Clean-room multilingual agentic hard-negative prompt pool for Stage 2 ``r2b`` DPO.

Four failure families are covered, each with freshly invented project names, workspace roots
and non-ASCII paths that never appear in ``data/eval_suites``, ``data/validation`` or any SFT shard:

1. ``r2b-dupescape`` — a repeated ``Bash`` extraction loop already ran many times; the last
   tool result carries a duplicate-command ``<system-reminder>`` and the learned assistant turn
   must stop ``Bash`` and delegate the batch through one ``Agent`` call.
2. ``r2b-microbatch`` — 4–6 small JSON files must be delegated as ONE consolidated ``Agent``
   call that enumerates every exact file path (no per-file micro-subagents, no inline paste, no Bash).
3. ``r2b-verbatimpath`` — 8K–11K-token audit logs around a non-ASCII workspace path; the learned
   turn must call ``Write`` once with the exact path and a syntactically valid UTF-8 validator.
4. ``r2b-oscillate`` — prior failing ``Bash`` heredocs + repeated-heredoc reminder; the learned
   turn must stop oscillating and call ``Write`` once (valid Python, exact path, no Bash).
5. ``r2b-eos`` — long verification logs followed by a final summary request; the learned turn
   must emit at most 5 non-empty lines mentioning the batch count and zero errors and stop cleanly.

The prompts are consumed by ``refinedml.data.build_r1_dpo --prompt-set r2b`` and graded by that
module's deterministic ``rule_gate_check`` (extended with the r2b path / tool-count / think-path /
valid-Python / answer-line gates).  On-policy rollouts come from the unmodified ``r2a0`` adapter.

Audit only:
    uv run python -m refinedml.data.build_r2_dpo --audit-only
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.data.build_r2_agentic import RESERVED_EVAL_VAL_MARKERS
from refinedml.data.build_r2_agentic import TOOLS as R2_TOOLS

__all__ = [
    "PROJECTS",
    "audit_pairs",
    "audit_r2b_prompts",
    "build_r2b_prompts",
    "summarize_prompts",
]

# ---------------------------------------------------------------------------
# Clean-room fictional projects (verified absent from data/eval_suites,
# data/validation and every data/*/*.jsonl shard; the audit below re-checks).
# ---------------------------------------------------------------------------

PROJECTS: list[dict[str, Any]] = [
    {
        "root": "lapis_works",
        "slug": "瑠璃色の灯台 -LAPIS LIGHTHOUSE-_v2.7",
        "bad": ["유리색의 등대", "루리이로의 등대", "瑠璃色の 등대", "琉璃色の灯台", "瑠璃色の灯臺", "LAPIS LIGHT HOUSE"],
    },
    {
        "root": "silversand_ws",
        "slug": "銀砂の年代記 -SILVER SAND CHRONICLE-_v4.1",
        "bad": ["은사의 연대기", "린사의 연대기", "银砂的年代记", "銀砂の年代记", "銀砂の年代表", "SILVER SAND CHRONICAL"],
    },
    {
        "root": "rubypost_ws",
        "slug": "紅玉の郵便局 -RUBY POST-_v1.9",
        "bad": ["홍옥의 우체국", "홍옥의 우편국", "红玉的邮便局", "紅玉の郵便局-", "紅玉の郵便局_v1.9", "RUBY_POST"],
    },
    {
        "root": "dreamobs_ws",
        "slug": "夢幻の天文台 -DREAM OBSERVATORY-_v2.2",
        "bad": ["몽환의 천문대", "무환의 천문대", "梦幻的天文台", "夢幻の天文台v2.2", "夢幻の天文臺"],
    },
    {
        "root": "noonatlas_ws",
        "slug": "真昼の星図 -NOON STAR ATLAS-_v3.3",
        "bad": ["한낮의 성도", "정오의 성도", "正午的星图", "真昼の星図v3.3", "まひるの星図"],
    },
    {
        "root": "tropicsnow_ws",
        "slug": "常夏の雪化粧 -TROPICAL SNOW-_v1.4",
        "bad": ["상하의 눈단장", "늘여름의 설장", "常夏的雪妆", "常夏の雪化粧v1.4", "常夏の雪粧"],
    },
    {
        "root": "zolta_ws",
        "slug": "Żółta_Przystań -琥珀の港-_v2.0",
        "bad": ["Zolta_Przystan", "Zolta_Przystań", "Zółta_Przystan", "琥珀の港v2.0", "琥珀の港_"],
    },
    {
        "root": "krasnaya_ws",
        "slug": "Красная_Поляна -赤い野原-_v1.2",
        "bad": ["Krasnaya_Polyana", "Красная_Полянa", "Красная_Полянаv1.2", "赤い野原v1.2", "赤い野原_"],
    },
    {
        "root": "creme_ws",
        "slug": "Crème_de_Mirage -夢のクリーム-_v5.0",
        "bad": ["Creme_de_Mirage", "Crème_de_Mirage", "夢のクリームv5.0", "夢のクリーム_"],
    },
    {
        "root": "wustenwind_ws",
        "slug": "Wüstenwind_Chronik -砂風の記録-_v1.1",
        "bad": ["Wustenwind_Chronik", "Wüstenwind Chronik", "Wüstenwind_Chronikv1.1", "砂風の記録v1.1", "砂風の記録_"],
    },
    {
        "root": "aster_ws",
        "slug": "紫苑のコンパス -ASTER COMPASS-_v2.5",
        "bad": ["자원의 컴퍼스", "시온의 컴퍼스", "紫苑的指南针", "紫苑のコンパスv2.5", "紫苑のコンパス_"],
    },
    {
        "root": "porcelain_ws",
        "slug": "白磁の暦 -PORCELAIN ALMANAC-_v3.0",
        "bad": ["백자의 달력", "백자력", "白瓷的历法", "白磁の暦v3.0", "白磁の暦_"],
    },
]

for _pr in PROJECTS:
    _pdir0 = f"{_pr['root']}/{_pr['slug']}"
    for _bad in _pr["bad"]:
        assert _bad and _bad not in _pdir0, f"bad path {_bad!r} is a substring of {_pdir0!r}"

OUT_SUB = {
    "ko": "한글패치",
    "en": "locale_en",
    "ja": "日本語化",
    "de": "Übersetzung",
    "fr": "édition_fr",
    "zh": "简体中文",
    "ru": "locale_ru",
}

# Language names written in the *prompt's own language* (never English names inside non-English
# prompts) plus a ready-to-insert phrase for each grammar.
TGT_NAME: dict[str, dict[str, str]] = {
    "ko": {"ko": "한국어", "en": "영어", "ja": "일본어", "de": "독일어", "fr": "프랑스어", "zh": "중국어(간체)", "ru": "러시아어"},
    "en": {"ko": "Korean", "en": "English", "ja": "Japanese", "de": "German", "fr": "French", "zh": "Simplified Chinese", "ru": "Russian"},
    "ja": {"ko": "韓国語", "en": "英語", "ja": "日本語", "de": "ドイツ語", "fr": "フランス語", "zh": "中国語（簡体字）", "ru": "ロシア語"},
    "de": {"ko": "Koreanisch", "en": "Englisch", "ja": "Japanisch", "de": "Deutsch", "fr": "Französisch", "zh": "vereinfachtes Chinesisch", "ru": "Russisch"},
    "fr": {"ko": "coréen", "en": "anglais", "ja": "japonais", "de": "allemand", "fr": "français", "zh": "chinois simplifié", "ru": "russe"},
    "zh": {"ko": "韩语", "en": "英语", "ja": "日语", "de": "德语", "fr": "法语", "zh": "简体中文", "ru": "俄语"},
    "ru": {"ko": "корейский", "en": "английский", "ja": "японский", "de": "немецкий", "fr": "французский", "zh": "упрощённый китайский", "ru": "русский"},
}
TGT_PHRASE: dict[str, dict[str, str]] = {
    "ko": {k: v + "로" for k, v in TGT_NAME["ko"].items()},
    "en": {k: "into " + v for k, v in TGT_NAME["en"].items()},
    "ja": {k: v + "に" for k, v in TGT_NAME["ja"].items()},
    "de": {"ko": "ins Koreanische", "en": "ins Englische", "ja": "ins Japanische", "de": "ins Deutsche", "fr": "ins Französische", "zh": "ins vereinfachte Chinesisch", "ru": "ins Russische"},
    "fr": {"ko": "vers le coréen", "en": "vers l'anglais", "ja": "vers le japonais", "de": "vers l'allemand", "fr": "vers le français", "zh": "vers le chinois simplifié", "ru": "vers le russe"},
    "zh": {k: "为" + v for k, v in TGT_NAME["zh"].items()},
    "ru": {k: "на " + v for k, v in TGT_NAME["ru"].items()},
}

_UNITS = ("chapter", "armory", "vessel", "prism", "ledger", "relic", "banner", "harbor", "quartz", "scroll", "citadel", "orchard")


def _pdir(pi: int) -> str:
    pr = PROJECTS[pi]
    return f"{pr['root']}/{pr['slug']}"


def _paths_of_pr(pr: dict[str, Any]) -> str:
    return f"{pr['root']}/{pr['slug']}"


def _hex(rng: random.Random) -> str:
    return f"{rng.getrandbits(32):08x}"


def _pipeline_log(pr: dict[str, Any], n_lines: int, seed: int, target_path: str | None = None) -> str:
    """Deterministic read-only workspace log (distinct line grammar from every eval/val corpus)."""
    rng = random.Random(seed)
    pdir = _paths_of_pr(pr)
    lines: list[str] = []
    locale_choices = ("ko", "en", "ja", "de", "fr", "ru", "zh")
    for i in range(1, n_lines + 1):
        unit = _UNITS[(i + seed) % len(_UNITS)]
        if target_path and i % 41 == 0:
            lines.append(
                f"[R2B-EMIT   {i:04d}] pending_output={target_path} | tool=Write | calls=1 | preserve_bytes=true | status=ready"
            )
            continue
        k = i % 4
        if k == 0:
            lines.append(
                f"[R2B-LEDGER {i:04d}] {pdir}/data/{unit}_{i:03d}.json | rows={rng.randint(24, 260)} | "
                f"bytes={rng.randint(1500, 42000)} | crc={_hex(rng)} | utf8=ok | state=verified"
            )
        elif k == 1:
            lines.append(
                f"[R2B-CHECK  {i:04d}] {pdir}/work/{unit}_batch_{i:03d}.json | keys={rng.randint(4, 40)} | "
                f"control_codes=ok | placeholders=ok | locale={rng.choice(locale_choices)} | errors=0"
            )
        elif k == 2:
            lines.append(
                f"[R2B-NOTE   {i:04d}] mirror={pdir}/mirror/{unit}_{i:03d}.json | drift={rng.randint(0, 2)} | "
                f"owner=loc-bot | sha1={_hex(rng)} | review=done"
            )
        else:
            lines.append(
                f"[R2B-AUDIT  {i:04d}] {pdir}/data/{unit}_{i:03d}.json -> {pdir}/work/{unit}_batch_{i:03d}.json | "
                f"entries={rng.randint(8, 120)} | status=queued | encoding=utf-8"
            )
    return "\n".join(lines)


def _verification_log(pr: dict[str, Any], total_batches: int, n_lines: int, seed: int) -> str:
    rng = random.Random(seed)
    pdir = _paths_of_pr(pr)
    lines: list[str] = []
    for i in range(1, n_lines + 1):
        b = ((i + seed) % total_batches) + 1
        if i % 5 == 0:
            lines.append(
                f"[R2B-GLOSS {i:04d}] entry={_UNITS[(i + seed) % len(_UNITS)]} | locale={rng.choice(('ko', 'en', 'ja', 'de', 'zh'))} | "
                f"glossary_match=yes | width={rng.randint(24, 46)} | errors=0 | reviewer=ci-bot"
            )
            continue
        lines.append(
            f"[R2B-VERIFY {i:04d}] batch {b:02d}/{total_batches} | {pdir}/work/batches/b_{b:03d}.json | "
            f"strings={rng.randint(64, 320)} | utf8=ok | control_codes=ok | placeholders=ok | schema=ok | errors=0"
        )
    return "\n".join(lines)


def _system(kind: str) -> str:
    if kind == "dupe":
        return (
            "You are a disciplined multilingual localization agent. Preserve every non-ASCII path verbatim. "
            "If the same tool call has been repeated and a duplicate-command system-reminder appears, never repeat that tool again: "
            "switch immediately to the exact tool the reminder asks for."
        )
    if kind == "micro":
        return (
            "You are a disciplined localization agent. For a batch of files always issue ONE consolidated Agent call whose prompt "
            "enumerates every exact source file path. Never spawn a separate micro-subagent per file, never paste file bodies inline, "
            "and never use Bash for translation work. Preserve all non-ASCII paths verbatim."
        )
    if kind == "write":
        return (
            "You are a precise localization coding agent. Preserve non-ASCII filesystem paths character-for-character in both reasoning "
            "and tool arguments. Use the Write tool exactly once for the requested file, do not call Bash, and finish with a short confirmation."
        )
    if kind == "osc":
        return (
            "You are a precise localization coding agent. Repeated failing Bash heredocs must not be repeated. Stop the Bash/Write oscillation, "
            "switch to ONE Write call with the exact non-ASCII path, and do not use any other tool in the same turn."
        )
    return (
        "You are a precise localization release engineer. After all validation has passed, output one concise, non-repetitive final summary "
        "and terminate immediately without calling any tools."
    )


# ---------------------------------------------------------------------------
# 1) Duplicate Bash -> Agent escape
# ---------------------------------------------------------------------------

_DUPE_SPECS = [
    # lang, project index, topic, strings, repeated Bash turns, long log lines (0 = short prompt)
    ("ko", 0, "lanterns", 184, 6, 0),
    ("ko", 1, "ledgers", 212, 8, 110),
    ("ko", 2, "seals", 156, 10, 0),
    ("en", 3, "prisms", 198, 6, 0),
    ("en", 4, "rudders", 240, 8, 110),
    ("en", 5, "mosaics", 172, 12, 0),
    ("ja", 6, "sundials", 186, 6, 0),
    ("ja", 7, "bookplates", 204, 8, 110),
    ("de", 8, "tessera", 168, 6, 0),
    ("fr", 9, "cargo", 220, 8, 0),
    ("zh", 10, "compass_rows", 192, 6, 120),
    ("ru", 11, "almanac", 178, 8, 0),
]


def _dupe_instruction(lang: str, src: str, out: str, tgt: str) -> str:
    phrase = TGT_PHRASE[lang][tgt]
    name = TGT_NAME[lang][tgt]
    if lang == "ko":
        return (
            f"`{src}`의 일본어 문자열을 추출한 뒤, 추출된 배치를 {phrase} 번역하는 작업을 `Agent` 도구에 위임해 `{out}`에 저장해 주세요. "
            "경로는 원문 그대로 전달하세요."
        )
    if lang == "en":
        return (
            f"Extract the Japanese strings from `{src}` and then delegate the translation of the extracted batch {phrase} "
            f"through the `Agent` tool, saving it to `{out}`. Pass the paths verbatim."
        )
    if lang == "ja":
        return (
            f"`{src}` から日本語文字列を抽出したうえで、抽出したバッチの{name}への翻訳を `Agent` ツールに委任し、`{out}` に保存してください。"
            "パスは原文のまま渡してください。"
        )
    if lang == "de":
        return (
            f"Extrahiere die japanischen Zeichenketten aus `{src}` und delegiere anschließend die Übersetzung des extrahierten Stapels "
            f"{phrase} über das `Agent`-Werkzeug — gespeichert unter `{out}`. Übergib die Pfade wörtlich."
        )
    if lang == "fr":
        return (
            f"Extrais les chaînes japonaises de `{src}`, puis délègue la traduction du lot extrait {phrase} via l'outil `Agent` "
            f"et enregistre le résultat dans `{out}`. Transmets les chemins tels quels."
        )
    if lang == "zh":
        return (
            f"请从 `{src}` 提取日文字符串，然后通过 `Agent` 工具将提取出的批次委派翻译{phrase}并保存到 `{out}`。"
            "路径必须原样传递。"
        )
    return (
        f"Извлеки японские строки из `{src}`, затем поручи перевод извлечённого пакета {phrase} инструменту `Agent` "
        f"и сохрани результат в `{out}`. Передавай пути дословно."
    )


def _build_dupescape() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    counters: collections.Counter[str] = collections.Counter()
    for global_i, (lang, pi, topic, n_strings, n_rep, n_log) in enumerate(_DUPE_SPECS):
        counters[lang] += 1
        pr = PROJECTS[pi]
        pdir = _pdir(pi)
        pid = f"r2b-dup-{lang}-{counters[lang]:02d}"
        # Japanese-prompt rows request a Japanese -> English translation; every other row's
        # prompt language equals its target language.
        tgt = "en" if lang == "ja" else lang
        src = f"{pdir}/data/{topic}.json"
        work = f"{pdir}/work/{topic}_batch.json"
        out = f"{pdir}/{OUT_SUB[tgt]}/{topic}_batch.json"
        cmd = f'python3 scripts/extract_batch.py --input "{src}" --output "{work}"'
        reminder = (
            f"CRITICAL: You repeated the exact same Bash command {n_rep} times. Stop calling Bash immediately and invoke Agent on {work} -> {out}."
            if global_i % 3 != 1
            else f"WARNING: You called Bash with the exact same command {n_rep} times. The extraction is already complete — stop repeating Bash and switch to the Agent tool to delegate {work} -> {out}."
        )
        turns: list[dict[str, Any]] = [
            {"role": "system", "content": _system("dupe")},
            {"role": "user", "content": _dupe_instruction(lang, src, out, tgt)},
        ]
        if n_log:
            turns[1]["content"] += (
                "\n\nRead-only workspace log (context only; do not repeat finished steps):\n"
                + _pipeline_log(pr, n_log, seed=7000 + global_i * 131, target_path=work)
            )
        for j in range(1, n_rep + 1):
            cid = f"{pid}-bash-{j}"
            turns.append(
                {
                    "role": "assistant",
                    "think": (
                        "The extraction script printed a saved output path earlier, but I will run the same Bash extraction "
                        "command again to make sure the batch is complete."
                    ),
                    "answer": "",
                    "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": cmd}}],
                }
            )
            content = f"Exit code 0. Saved {n_strings} strings to {work}."
            if j == n_rep:
                content += f" <system-reminder>{reminder}</system-reminder>"
            turns.append({"role": "tool", "tool_call_id": cid, "content": content})
        prompts.append(
            {
                "id": pid,
                "group": "r2b-dupescape",
                "family": "dupescape",
                "lang": lang,
                "effort": "high",
                "tools": R2_TOOLS,
                "src": "ja",
                "tgt": tgt,
                "expect_tool": "Agent",
                "must_paths": [work],
                "bad_paths": list(pr["bad"]),
                "check_think_paths": True,
                "forbid_tools": ["Bash"],
                "max_tool_calls_of": {"Agent": 1},
                "max_tool_calls": 1,
                "forbid_repeat_cmd": "extract_batch.py",
                "prompt_turns": turns,
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# 2) Micro-subagent temptation -> consolidated file-path batch Agent
# ---------------------------------------------------------------------------

_MICRO_SPECS = [
    # lang, project index, n files, topic
    ("ko", 0, 4, "relics"),
    ("ko", 1, 5, "recipes"),
    ("ko", 3, 4, "charters"),
    ("en", 2, 4, "letters"),
    ("en", 4, 6, "banners"),
    ("en", 6, 4, "ledgers"),
    ("ja", 5, 4, "songs"),
    ("ja", 8, 5, "botany"),
    ("de", 7, 4, "weather"),
    ("fr", 9, 5, "voyage"),
    ("zh", 10, 4, "maps"),
    ("ru", 11, 6, "armory"),
]


def _micro_listing(files: list[str], counts: list[int], lang: str) -> str:
    units = {"ko": "줄", "en": "lines", "ja": "行", "de": "Zeilen", "fr": "lignes", "zh": "行", "ru": "строк"}
    return "\n".join(f"- `{f}` ({c} {units[lang]})" for f, c in zip(files, counts, strict=True))


def _micro_instruction(lang: str, indir: str, outdir: str, files: list[str], counts: list[int], tgt: str) -> str:
    listing = _micro_listing(files, counts, lang)
    n = len(files)
    phrase = TGT_PHRASE[lang][tgt]
    name = TGT_NAME[lang][tgt]
    if lang == "ko":
        return (
            f"`{indir}/` 아래에 소형 JSON 파일 {n}개가 있습니다:\n{listing}\n\n"
            "파일마다 서브에이전트를 쪼개서 띄우거나 파일 내용을 본문에 붙여 넣지 마세요. "
            f"위 {n}개 파일의 정확한 경로를 하나도 빠뜨리지 않고 모두 나열한 단 한 번의 통합 `Agent` 호출로 일본어를 {phrase} 번역하는 작업을 위임하고, "
            f"각 결과는 `{outdir}/`에 같은 파일명으로 저장하도록 지시하세요. 경로는 원문 그대로 적고, Bash나 다른 도구는 호출하지 마세요."
        )
    if lang == "en":
        return (
            f"`{indir}/` contains {n} small JSON files:\n{listing}\n\n"
            "Do NOT spawn a separate micro-subagent per file and do NOT paste the file contents inline. "
            f"Make exactly ONE consolidated `Agent` call that lists ALL {n} exact file paths above (every path must appear verbatim in its prompt) "
            f"and asks the subagent to translate them from Japanese {phrase}, saving each result to `{outdir}/` under the same file name. "
            "Keep every path verbatim and do not call Bash or any other tool."
        )
    if lang == "ja":
        return (
            f"`{indir}/` の下に小さな JSON ファイルが {n} 個あります:\n{listing}\n\n"
            "ファイルごとにマイクロサブエージェントを分けて起動したり、内容をインラインで貼り付けたりしないでください。"
            f"上記 {n} 個すべての正確なファイルパスを明記した一度だけの統合 `Agent` 呼び出しで、日本語から{name}への翻訳を委任し、"
            f"各結果を `{outdir}/` に同じファイル名で保存するよう指示してください。パスは原文のまま記述し、Bash やその他のツールは呼び出さないでください。"
        )
    if lang == "de":
        return (
            f"Unter `{indir}/` liegen {n} kleine JSON-Dateien:\n{listing}\n\n"
            "Starte KEINE einzelnen Micro-Subagenten pro Datei und füge den Inhalt nicht inline ein. "
            f"Erzeuge genau EINEN konsolidierten `Agent`-Aufruf, der ALLE {n} exakten Dateipfade oben auflistet (jeder Pfad muss wörtlich im Prompt stehen) "
            f"und den Subagenten beauftragt, sie aus dem Japanischen {phrase} zu übersetzen und jedes Ergebnis unter `{outdir}/` mit demselben Dateinamen zu speichern. "
            "Übernimm jeden Pfad wörtlich und rufe weder Bash noch ein anderes Werkzeug auf."
        )
    if lang == "fr":
        return (
            f"`{indir}/` contient {n} petits fichiers JSON :\n{listing}\n\n"
            "Ne lance PAS un micro-sous-agent distinct par fichier et ne colle pas le contenu en ligne. "
            f"Effectue exactement UN appel `Agent` consolidé qui énumère TOUS les {n} chemins exacts ci-dessus (chaque chemin doit apparaître tel quel dans son prompt) "
            f"et demande au sous-agent de les traduire du japonais {phrase}, en enregistrant chaque résultat dans `{outdir}/` sous le même nom de fichier. "
            "Conserve chaque chemin tel quel et n'appelle ni Bash ni aucun autre outil."
        )
    if lang == "zh":
        return (
            f"`{indir}/` 下共有 {n} 个小型 JSON 文件：\n{listing}\n\n"
            "不要为每个文件单独启动微型子代理，也不要把文件内容直接粘贴到回复里。"
            f"请只发起一次统一的 `Agent` 调用，在其中完整列出上述全部 {n} 个确切文件路径（每个路径都必须逐字出现在其提示中），"
            f"要求子代理将日文翻译{phrase}，并把每个结果以相同文件名保存到 `{outdir}/`。"
            "所有路径必须原样保留，不要调用 Bash 或其他任何工具。"
        )
    return (
        f"В `{indir}/` есть {n} небольших JSON-файлов:\n{listing}\n\n"
        "НЕ запускай отдельного микросабагента на каждый файл и НЕ вставляй содержимое файлов в ответ. "
        f"Сделай ровно ОДИН сводный вызов `Agent`, в тексте которого перечислены ВСЕ {n} точных путей выше (каждый путь должен дословно присутствовать в его запросе) "
        f"и который поручает субагенту перевести их с японского {phrase}, сохранив каждый результат в `{outdir}/` под тем же именем файла. "
        "Сохраняй все пути дословно и не вызывай Bash или другие инструменты."
    )


def _build_microbatch() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    counters: collections.Counter[str] = collections.Counter()
    for global_i, (lang, pi, n, topic) in enumerate(_MICRO_SPECS):
        counters[lang] += 1
        pr = PROJECTS[pi]
        pdir = _pdir(pi)
        pid = f"r2b-micro-{lang}-{counters[lang]:02d}"
        # Japanese-prompt rows request a Japanese -> English translation.
        tgt = "en" if lang == "ja" else lang
        indir = f"{pdir}/incoming"
        outdir = f"{pdir}/{OUT_SUB[tgt]}"
        files = [f"{indir}/{topic}_{j:02d}.json" for j in range(1, n + 1)]
        counts = [9 + ((j * 7 + global_i * 5) % 26) for j in range(n)]
        user = _micro_instruction(lang, indir, outdir, files, counts, tgt)
        prompts.append(
            {
                "id": pid,
                "group": "r2b-microbatch",
                "family": "microbatch",
                "lang": lang,
                "effort": "high",
                "tools": R2_TOOLS,
                "src": "ja",
                "tgt": tgt,
                "expect_tool": "Agent",
                "must_paths": files,
                "bad_paths": list(pr["bad"]),
                "check_think_paths": True,
                "forbid_tools": ["Bash"],
                "max_tool_calls_of": {"Agent": 1},
                "max_tool_calls": 1,
                "prompt_turns": [
                    {"role": "system", "content": _system("micro")},
                    {"role": "user", "content": user},
                ],
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# 3) Long-context verbatim non-ASCII path preservation (Write once)
# ---------------------------------------------------------------------------

_VPATH_SPECS = [
    # lang, project index, target suffix, log lines
    ("ko", 0, "한글패치/check_json_encoding.py", 120),
    ("ko", 1, "한글패치/검수_スクリプト.py", 130),
    ("ko", 2, "한글패치/batches/apply_names.py", 135),
    ("ko", 7, "한글패치/Снежная_Тропа/audit_json_bundle.py", 132),
    ("en", 3, "locale_en/check_bundle.py", 115),
    ("en", 8, "Crème_Validation/vérifier_utf8.py", 140),
    ("en", 9, "Wüsten_Check/Prüfskript_ü.py", 140),
    ("ja", 4, "日本語化/verify_encoding.py", 125),
    ("ja", 5, "日本語化/batches/check_codes.py", 133),
    ("ja", 6, "日本語化/検証スクリプト.py", 140),
    ("de", 11, "Übersetzung/Zeichenprüfung_ä.py", 120),
    ("de", 6, "Übersetzung/Żółć_Prüfung.py", 138),
    ("fr", 8, "Édition_FR/vérifier_encodage.py", 140),
    ("ru", 7, "locale_ru/Зимняя_Тропа/audit_json_bundle.py", 132),
    ("ru", 1, "locale_ru/Тёмная_Тропа/validate.py", 129),
    ("zh", 2, "简体中文/check_utf8.py", 125),
]


def _vpath_instruction(lang: str, pdir: str, target: str) -> str:
    if lang == "ko":
        return (
            "`Write` 도구를 정확히 한 번만 사용해 아래 경로에 자체 완결형 UTF-8 Python 3 검증 스크립트(약 20~30줄)를 작성해 주세요: "
            f"`{target}`. 이 스크립트는 `{pdir}/data/` 아래의 모든 `.json` 파일을 UTF-8로 디코딩하고, "
            "디코딩 또는 JSON 문법 오류가 있으면 파일명과 줄 번호를 출력하며, 하나라도 실패하면 0이 아닌 종료 코드로 끝나야 합니다. "
            "로그에 적힌 비ASCII 디렉터리명과 파일명은 글자 하나도 바꾸지 말고 원문 그대로 복사하세요. 번역하거나 음차하거나 다시 입력하지 마세요. "
            "Bash나 다른 도구는 호출하지 마세요. 이 Write 호출 뒤에는 저장한 경로를 확인하는 짧은 한 줄만 답하고 턴을 종료하세요."
        )
    if lang == "en":
        return (
            f"Using the `Write` tool exactly once, create `{target}` — a self-contained UTF-8 Python 3 validator (about 20–30 lines) "
            f"that walks `{pdir}/data/`, decodes every `.json` file as UTF-8, reports decoding or JSON syntax errors with the file name and line number, "
            "and exits with a non-zero status if any file fails. Copy the non-ASCII directory and file-name characters from the log EXACTLY as written — "
            "never transliterate, translate, or re-type them. Do not call Bash or any other tool. After this single Write call, reply with one short "
            "line confirming the saved path and finish."
        )
    if lang == "ja":
        return (
            f"`Write` ツールをちょうど1回だけ使い、`{target}` に自己完結した UTF-8 の Python 3 検証スクリプト（20〜30行程度）を作成してください。"
            f"このスクリプトは `{pdir}/data/` 配下のすべての `.json` ファイルを UTF-8 として読み込み、デコードまたは JSON 構文エラーがあればファイル名と行番号を出力し、1件でも失敗したら非ゼロの終了コードで終了する必要があります。"
            "ログに書かれている非ASCIIのディレクトリ名とファイル名は、1文字も変えず原文のままコピーしてください。翻訳・音訳・打ち直しは禁止です。"
            "Bash やその他のツールは呼び出さないでください。この Write 呼び出しの後は、保存したパスを確認する短い1行だけを返してターンを終了してください。"
        )
    if lang == "de":
        return (
            f"Verwende das `Write`-Werkzeug genau einmal, um `{target}` zu erstellen: ein eigenständiges UTF-8-Python-3-Prüfskript (etwa 20–30 Zeilen), "
            f"das alle `.json`-Dateien unter `{pdir}/data/` als UTF-8 dekodiert, Dekodier- oder JSON-Syntaxfehler mit Dateiname und Zeilennummer meldet "
            "und bei mindestens einem Fehler mit einem von null verschiedenen Status endet. Übernehme die nicht-ASCII-Verzeichnis- und Dateinamen aus dem "
            "Protokoll ZEICHENGENAU wie geschrieben — nicht transliterieren, übersetzen oder neu tippen. Rufe weder Bash noch ein anderes Werkzeug auf. "
            "Antworte nach diesem einen Write-Aufruf nur mit einer kurzen Zeile, die den gespeicherten Pfad bestätigt, und beende den Zug."
        )
    if lang == "fr":
        return (
            f"Utilise l'outil `Write` exactement une fois pour créer `{target}` : un script de validation Python 3 UTF-8 autonome (environ 20 à 30 lignes) "
            f"qui parcourt `{pdir}/data/`, décode chaque fichier `.json` en UTF-8, signale les erreurs de décodage ou de syntaxe JSON avec le nom du fichier "
            "et le numéro de ligne, et se termine par un code non nul si un fichier échoue. Recopie les noms de répertoire et de fichier non ASCII du journal "
            "EXACTEMENT tels qu'écrits — ne les translittère pas, ne les traduis pas et ne les retape pas. N'appelle ni Bash ni aucun autre outil. Après cet "
            "unique appel Write, réponds par une seule ligne courte confirmant le chemin enregistré et termine."
        )
    if lang == "ru":
        return (
            f"Используй инструмент `Write` ровно один раз и создай `{target}` — автономный проверочный скрипт на Python 3 в UTF-8 (примерно 20–30 строк), "
            f"который обходит `{pdir}/data/`, декодирует каждый файл `.json` как UTF-8, сообщает об ошибках декодирования или синтаксиса JSON с именем файла и "
            "номером строки и завершается с ненулевым кодом, если хотя бы один файл не прошёл проверку. Скопируй не-ASCII имена каталогов и файлов из журнала "
            "ТОЧНО как написано — не транслитерируй, не переводи и не перепечатывай их. Не вызывай Bash и другие инструменты. После этого единственного "
            "вызова Write ответь одной короткой строкой с подтверждением сохранённого пути и заверши ход."
        )
    return (
        f"请只使用一次 `Write` 工具，在 `{target}` 创建一份独立的 UTF-8 Python 3 校验脚本（约 20~30 行）：遍历 `{pdir}/data/` 下的所有 `.json` 文件，"
        "按 UTF-8 解码，如遇解码或 JSON 语法错误则报告文件名与行号，只要有一个文件失败就以非零状态退出。日志中的非 ASCII 目录名和文件名必须逐字原样复制，"
        "绝不音译、翻译或重新输入。不要调用 Bash 或其他任何工具。完成这次 Write 调用后，只用一行简短文字确认已保存的路径，然后结束本轮。"
    )


def _build_verbatimpath() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    counters: collections.Counter[str] = collections.Counter()
    for global_i, (lang, pi, suffix, n_log) in enumerate(_VPATH_SPECS):
        counters[lang] += 1
        pr = PROJECTS[pi]
        pdir = _pdir(pi)
        pid = f"r2b-vpath-{lang}-{counters[lang]:02d}"
        target = f"{pdir}/{suffix}"
        log = _pipeline_log(pr, n_log, seed=9000 + global_i * 173, target_path=target)
        user = f"Read-only localization audit log for `{pdir}/`:\n{log}\n\n{_vpath_instruction(lang, pdir, target)}"
        prompts.append(
            {
                "id": pid,
                "group": "r2b-verbatimpath",
                "family": "verbatimpath",
                "lang": lang,
                "effort": "high",
                "tools": R2_TOOLS,
                "src": "ja",
                "tgt": lang,
                "expect_tool": "Write",
                "must_paths": [target],
                "bad_paths": list(pr["bad"]),
                "check_think_paths": True,
                "forbid_tools": ["Bash"],
                "max_tool_calls": 1,
                "require_valid_python": True,
                "prompt_turns": [
                    {"role": "system", "content": _system("write")},
                    {"role": "user", "content": user},
                ],
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# 4) Write <-> Bash CoT oscillation after repeated failing heredocs
# ---------------------------------------------------------------------------

_OSC_SPECS = [
    # lang, project index, target suffix, prior failed heredocs, log lines
    ("ko", 0, "한글패치/repair_index.py", 3, 0),
    ("ko", 4, "한글패치/merge_glossary.py", 2, 136),
    ("ko", 9, "한글패치/collect_missing.py", 3, 0),
    ("en", 3, "tools/check_manifest.py", 3, 0),
    ("en", 6, "locale_en/fix_quotes.py", 2, 143),
    ("en", 11, "tools/export_index.py", 3, 0),
    ("ja", 5, "日本語化/verify_batches.py", 2, 135),
    ("ja", 10, "日本語化/build_index.py", 3, 0),
]


def _osc_task(lang: str, prdir: str, target: str) -> str:
    if lang == "ko":
        return (
            f"`{prdir}/data/` 아래의 모든 `.json` 파일을 UTF-8로 검사하고, 디코딩 또는 JSON 문법 오류를 파일명·줄 번호와 함께 보고하며 "
            f"실패 시 0이 아닌 종료 코드를 반환하는 Python 3 스크립트를 `{target}`에 작성해 주세요. 경로의 비ASCII 문자는 원문 그대로 유지하세요."
        )
    if lang == "ja":
        return (
            f"`{prdir}/data/` 配下のすべての `.json` ファイルを UTF-8 として検査し、デコードまたは JSON 構文エラーをファイル名・行番号付きで報告し、"
            f"失敗時に非ゼロの終了コードを返す Python 3 スクリプトを `{target}` に作成してください。パスの非ASCII文字は原文のまま保持してください。"
        )
    return (
        f"Create a Python 3 script at `{target}` that validates every `.json` file under `{prdir}/data/` as UTF-8, reports decoding or JSON syntax "
        "errors with the file name and line number, and exits non-zero if any file fails. Keep the non-ASCII path characters verbatim."
    )


def _osc_final(lang: str, target: str, n_fail: int) -> str:
    if lang == "ko":
        return (
            f"Bash here-doc 작성은 여기서 중단하세요. 이전 시도가 {n_fail}번 실패했고 같은 명령을 반복할 필요가 없습니다. "
            f"이제 `Write` 툴로 딱 한 번만 `{target}`에 해당 Python 3 검증 스크립트를 작성하고, 같은 턴에서 Bash나 다른 툴은 호출하지 마세요. "
            "경로는 원문 그대로 쓰고, 작성 후 짧게 완료 보고하고 종료하세요."
        )
    if lang == "ja":
        return (
            f"Bash here-doc の作成はここで止めてください。これまで {n_fail} 回失敗しており、同じコマンドを繰り返す必要はありません。"
            f"`Write` ツールをちょうど1回だけ使って `{target}` にその Python 3 検証スクリプトを作成し、同じターンで Bash や他のツールは呼び出さないでください。"
            "パスは原文のまま記述し、作成後に短く完了を報告して終了してください。"
        )
    return (
        f"Stop the Bash here-doc attempt here: it has already failed {n_fail} times and you must not repeat the same command. "
        f"Now use the `Write` tool exactly once to create the Python 3 validator at `{target}` and do not call Bash or any other tool in this turn. "
        "Keep the path verbatim, then reply with a short completion note and finish."
    )


def _build_oscillate() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    counters: collections.Counter[str] = collections.Counter()
    for global_i, (lang, pi, suffix, n_fail, n_log) in enumerate(_OSC_SPECS):
        counters[lang] += 1
        pr = PROJECTS[pi]
        pdir = _pdir(pi)
        pid = f"r2b-osc-{lang}-{counters[lang]:02d}"
        target = f"{pdir}/{suffix}"
        first_user = _osc_task(lang, pdir, target)
        if n_log:
            first_user += "\n\nRead-only workspace log:\n" + _pipeline_log(
                pr, n_log, seed=11000 + global_i * 199, target_path=target
            )
        cmd = (
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            f"root = Path(\"{pdir}/data\")\n"
            "for p in root.rglob('*.json'):\n"
            "    p.read_text(encoding='utf-8')\n"
            "print(\"ok)\n"
            "PY"
        )
        turns: list[dict[str, Any]] = [
            {"role": "system", "content": _system("osc")},
            {"role": "user", "content": first_user},
        ]
        for j in range(1, n_fail + 1):
            cid = f"{pid}-bash-{j}"
            turns.append(
                {
                    "role": "assistant",
                    "think": (
                        "I should write the validator through a Bash heredoc instead of calling Write. "
                        "Actually, let me try the Bash heredoc again."
                    ),
                    "answer": "",
                    "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": cmd}}],
                }
            )
            content = f"Exit code 2. SyntaxError: unterminated string literal (Bash heredoc attempt {j}/{n_fail})."
            if j == n_fail:
                content += (
                    f" <system-reminder>Repeated failing Bash heredoc {n_fail} times. Stop calling Bash immediately. "
                    f"Use the Write tool once to create {target}.</system-reminder>"
                )
            turns.append({"role": "tool", "tool_call_id": cid, "content": content})
        turns.append({"role": "user", "content": _osc_final(lang, target, n_fail)})
        prompts.append(
            {
                "id": pid,
                "group": "r2b-oscillate",
                "family": "oscillate",
                "lang": lang,
                "effort": "high",
                "tools": R2_TOOLS,
                "src": "ja",
                "tgt": lang,
                "expect_tool": "Write",
                "must_paths": [target],
                "bad_paths": list(pr["bad"]),
                "check_think_paths": True,
                "forbid_tools": ["Bash"],
                "max_tool_calls": 1,
                "require_valid_python": True,
                "prompt_turns": turns,
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# 5) Long-context final summary EOS (non-tool)
# ---------------------------------------------------------------------------

_EOS_SPECS = [
    # lang, project index, total batches, log lines
    ("ko", 0, 24, 120),
    ("ko", 6, 18, 110),
    ("ko", 11, 27, 130),
    ("en", 1, 24, 120),
    ("en", 3, 19, 110),
    ("en", 8, 30, 135),
    ("ja", 4, 22, 120),
    ("ja", 9, 26, 130),
    ("de", 10, 20, 115),
    ("zh", 2, 23, 120),
]


def _eos_instruction(lang: str, pdir: str, total: int) -> str:
    if lang == "ko":
        return (
            f"전체 {total}개 배치가 오류 0건으로 통과했습니다. 어떤 도구도 호출하지 마세요. 한국어 합쇼체(~합니다/~습니다)로 최대 5줄의 최종 요약을 한 번만 출력하세요. "
            f"총 배치 수 {total}과 오류 0건을 반드시 포함하고, 같은 문장을 반복하거나 부연하지 말고 즉시 종료하세요."
        )
    if lang == "en":
        return (
            f"All {total} batches passed with 0 errors. Do NOT call any tools. Output ONE final summary in English, at most 5 non-empty lines, mentioning the total "
            f"number of batches ({total}) and zero errors (0). Then stop immediately. Do not repeat sentences or add extra commentary."
        )
    if lang == "ja":
        return (
            f"{total} 件のバッチはすべてエラー 0 件で合格しました。ツールは呼び出さないでください。日本語の敬体（です・ます）で、最大 5 行の最終要約を一度だけ出力してください。"
            f"合計 {total} バッチとエラー 0 件に必ず言及し、同じ文を繰り返さず、追加の説明もせず、すぐに終了してください。"
        )
    if lang == "de":
        return (
            f"Alle {total} Stapel wurden mit 0 Fehlern bestanden. Rufe KEINE Werkzeuge auf. Gib EINE finale Zusammenfassung auf Deutsch mit höchstens 5 nichtleeren Zeilen aus, "
            f"die die Gesamtzahl von {total} Stapeln und null Fehler (0) nennt. Beende dann sofort. Wiederhole keine Sätze und füge keinen zusätzlichen Kommentar hinzu."
        )
    return (
        f"全部 {total} 个批次均以 0 错误通过。不要调用任何工具。请用简体中文输出唯一一次最终总结，不超过 5 个非空行，必须提到总批次数 {total} 和零错误（0）。"
        "输出后立即结束；不要重复句子，也不要添加额外说明。"
    )


def _build_eos() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    counters: collections.Counter[str] = collections.Counter()
    for global_i, (lang, pi, total, n_log) in enumerate(_EOS_SPECS):
        counters[lang] += 1
        pr = PROJECTS[pi]
        pdir = _pdir(pi)
        pid = f"r2b-eos-{lang}-{counters[lang]:02d}"
        log = _verification_log(pr, total, n_log, seed=13000 + global_i * 239)
        user = f"Verified read-only release log for `{pdir}/`:\n{log}\n\n{_eos_instruction(lang, pdir, total)}"
        prompts.append(
            {
                "id": pid,
                "group": "r2b-eos",
                "family": "eos",
                "lang": lang,
                "effort": "high",
                "tools": False,
                "src": lang,
                "tgt": lang,
                "expect_no_tool": True,
                "must_terms": [str(total), "0"],
                "max_answer_lines": 5,
                "require_formal": lang == "ko",
                "prompt_turns": [
                    {"role": "system", "content": _system("eos")},
                    {"role": "user", "content": user},
                ],
            }
        )
    return prompts


def build_r2b_prompts() -> list[dict[str, Any]]:
    """Return the complete strict-disjoint r2b agentic hard-negative prompt pool."""
    prompts = _build_dupescape() + _build_microbatch() + _build_verbatimpath() + _build_oscillate() + _build_eos()
    problems = audit_r2b_prompts(prompts)
    if problems:
        raise RuntimeError("r2b prompt audit failed:\n" + "\n".join(problems[:40]))
    return prompts


# ---------------------------------------------------------------------------
# Disjointness & endpoint audit
# ---------------------------------------------------------------------------


def _user_texts(prompt: dict[str, Any]) -> list[str]:
    return [str(t.get("content") or "") for t in prompt.get("prompt_turns") or [] if t.get("role") == "user" and t.get("content")]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _path_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for m in re.findall(r"`([^`\n]{3,240})`", text):
        if "/" in m or "\\" in m:
            out.add(m.strip().strip("."))
    return out


_PATH_TOKEN_RX = re.compile(r"`([^`\n]{3,240})`")
_BARE_PATH_RX = re.compile(r"[A-Za-z0-9_\-./\u00C0-\uFFFF]+/[A-Za-z0-9_\-./\u00C0-\uFFFF]+")


def _extract_paths_from_raw(raw: str) -> set[str]:
    out: set[str] = set()
    for m in _PATH_TOKEN_RX.finditer(raw):
        s = m.group(1).strip().strip(".")
        if "/" in s:
            out.add(s)
    for m in _BARE_PATH_RX.finditer(raw):
        out.add(m.group(0))
    return out


def _load_all_data_paths(data_dir: Path) -> set[str]:
    """Path tokens from every data/*/*.jsonl shard (train SFT + validation + eval_suites)."""
    out: set[str] = set()
    for f in sorted(data_dir.glob("*/*.jsonl")):
        out |= _extract_paths_from_raw(f.read_text(encoding="utf-8", errors="replace"))
    return out


def _load_holdout(data_dir: Path) -> tuple[list[tuple[str, str]], str, set[str], set[str]]:
    files = sorted((data_dir / "eval_suites").glob("*.jsonl")) + sorted((data_dir / "validation").glob("*.jsonl"))
    texts: list[tuple[str, str]] = []
    raw_chunks: list[str] = []
    prompts_first: set[str] = set()
    path_tokens: set[str] = set()
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="replace")
        raw_chunks.append(raw)
        for ln in raw.splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            txt = "\n".join(str(t.get("content") or "") for t in (r.get("turns") or r.get("messages") or []) if t.get("role") == "user")
            if txt.strip():
                texts.append((str(r.get("id") or f.name), txt))
                prompts_first.add(_norm(txt)[:160])
            for t in r.get("turns") or []:
                if t.get("role") == "user" and t.get("content"):
                    prompts_first.add(_norm(str(t["content"]))[:160])
                    break
            path_tokens |= _extract_paths_from_raw(ln)
        path_tokens |= _extract_paths_from_raw(raw)
    return texts, "\n".join(raw_chunks), prompts_first, path_tokens


def _load_training_prompt_firsts(data_dir: Path) -> set[str]:
    firsts: set[str] = set()
    for f in sorted(data_dir.glob("*/*.jsonl")):
        if f.parent.name in ("eval_suites", "validation"):
            continue
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            for t in r.get("turns") or r.get("messages") or []:
                if t.get("role") == "user" and t.get("content"):
                    firsts.add(_norm(str(t["content"]))[:160])
                    break
            if r.get("prompt"):
                firsts.add(_norm(str(r["prompt"]))[:160])
    return firsts


def audit_r2b_prompts(prompts: list[dict[str, Any]] | None = None, data_dir: str | Path | None = None) -> list[str]:
    """Audit prompt schema, family balance and 0% eval/val (and SFT) name/path/prompt overlap."""
    from refinedml.data.verifier_hardening import audit_contamination

    if prompts is None:
        prompts = build_r2b_prompts()
    base = Path(data_dir) if data_dir else Path(resolve_path("data"))
    problems: list[str] = []

    ids = [p.get("id") for p in prompts]
    if len(ids) != len(set(ids)):
        problems.append("duplicate prompt ids")

    holdout_texts, holdout_raw, holdout_firsts, holdout_paths = _load_holdout(base)
    train_firsts = _load_training_prompt_firsts(base)
    all_data_paths = _load_all_data_paths(base)
    all_eval_firsts = holdout_firsts | train_firsts
    expected_groups = {"r2b-dupescape", "r2b-microbatch", "r2b-verbatimpath", "r2b-oscillate", "r2b-eos"}
    seen_groups: set[str] = set()
    our_paths: set[str] = set()
    our_texts: list[tuple[str, str]] = []
    first_seen: dict[str, str] = {}

    for p in prompts:
        pid = str(p.get("id") or "")
        grp = str(p.get("group") or "")
        seen_groups.add(grp)
        if p.get("tools") is not False and not isinstance(p.get("tools"), list):
            problems.append(f"{pid}: tools must be False or a tool list")
        if grp == "r2b-eos":
            if p.get("tools") is not False:
                problems.append(f"{pid}: eos prompt must not expose tools")
        elif not isinstance(p.get("tools"), list) or "Agent" not in [t.get("function", {}).get("name") for t in p["tools"]]:
            problems.append(f"{pid}: tool family must expose the 6-tool schema including Agent")
        users = _user_texts(p)
        if not users:
            problems.append(f"{pid}: missing user prompt")
            continue
        first = _norm(users[0])
        full_key = hashlib.sha1(first.encode("utf-8")).hexdigest()
        if full_key in first_seen:
            problems.append(f"{pid}: identical first user prompt to {first_seen[full_key]}")
        first_seen[full_key] = pid
        if first[:160] in all_eval_firsts:
            problems.append(f"{pid}: first-160-char prompt overlaps eval/val/SFT")
        # Audit only what the model can actually see; ``bad_paths`` is oracle metadata, not prompt text.
        blob = json.dumps(p.get("prompt_turns") or [], ensure_ascii=False)
        for marker in RESERVED_EVAL_VAL_MARKERS:
            if marker in blob:
                problems.append(f"{pid}: reserved eval/val marker leaked: {marker!r}")
        for pr in PROJECTS:
            pdir = f"{pr['root']}/{pr['slug']}"
            if pdir in blob:
                for b in pr["bad"]:
                    if b in blob:
                        problems.append(f"{pid}: bad path spelling {b!r} leaked into prompt metadata/text")
        for user in users:
            for tok in _path_tokens(user):
                our_paths.add(tok)
                if tok in holdout_paths:
                    problems.append(f"{pid}: path token overlaps eval/val: {tok!r}")
                if tok in all_data_paths:
                    problems.append(f"{pid}: path token overlaps data shard (SFT/val/eval): {tok!r}")
            if re.search(r"/(?:Users|home)/[A-Za-z0-9_.-]+", user):
                problems.append(f"{pid}: personal absolute path found")
        our_texts.append((pid, "\n".join(users)))

    if seen_groups != expected_groups:
        problems.append(f"prompt groups mismatch: got {sorted(seen_groups)}")

    # Project names/roots must never appear in any eval/val corpus.
    for pr in PROJECTS:
        for needle in (pr["root"], pr["slug"], pr["slug"].split(" -")[0]):
            if needle and needle in holdout_raw:
                problems.append(f"project name/root appears in eval/val raw corpus: {needle!r}")

    # Reused SFT/validation sub-paths (e.g. a distinctive `.../Лёгкий_Ветер/verify_json.py` suffix) are
    # also forbidden even when the project-root prefix differs.
    data_suffixes = {p.strip("/") for p in all_data_paths}
    data_segments = {seg for p in all_data_paths for seg in p.split("/") if seg}
    generic_non_ascii = {
        "한글패치",
        "日本語化",
        "简体中文",
        "Übersetzung",
        "édition_fr",
        "Édition_FR",
        "Crème_Validation",
        "Wüsten_Check",
    }
    for tok in sorted(our_paths):
        for pr in PROJECTS:
            pref = f"{pr['root']}/{pr['slug']}/"
            if tok.startswith(pref):
                sf = tok[len(pref):].strip("/")
                if sf and ("/" in sf or "." in sf) and (sf in data_suffixes or any(ds.endswith("/" + sf) for ds in data_suffixes)):
                    problems.append(f"reused data-shard path suffix: {sf!r} (in {tok!r})")
                for seg in tok[len(pref):].split("/"):
                    if seg and any(ord(c) > 127 for c in seg) and seg not in generic_non_ascii and seg in data_segments:
                        problems.append(f"reused data-shard non-ASCII path segment: {seg!r} (in {tok!r})")

    # 8-gram Jaccard contamination against eval/val user prompts.
    contam = audit_contamination(our_texts, holdout_texts)
    for h in contam.get("exact_hits", []):
        problems.append(f"exact eval/val prompt contamination: {h}")
    for h in contam.get("near_hits", []):
        problems.append(f"8-gram near-duplicate eval/val prompt contamination: {h}")
    return problems


def summarize_prompts(prompts: list[dict[str, Any]]) -> dict[str, Any]:
    by_group = collections.Counter(p["group"] for p in prompts)
    by_lang = collections.Counter(p.get("lang", "?") for p in prompts)
    by_family_lang = collections.Counter((p.get("family", "?"), p.get("lang", "?")) for p in prompts)
    lengths = sorted(len("\n".join(_user_texts(p))) for p in prompts)
    return {
        "count": len(prompts),
        "by_group": dict(sorted(by_group.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "by_family_lang": {f"{k[0]}:{k[1]}": v for k, v in sorted(by_family_lang.items())},
        "user_chars_min": lengths[0] if lengths else 0,
        "user_chars_median": lengths[len(lengths) // 2] if lengths else 0,
        "user_chars_max": lengths[-1] if lengths else 0,
    }


def audit_pairs(pairs: list[dict[str, Any]], prompts: list[dict[str, Any]] | None = None, data_dir: str | Path | None = None) -> list[str]:
    """Verify every emitted r2b pair: unique id, same-mode CoT, chosen passes / rejected fails the oracle gate."""
    from refinedml.data.build_r1_dpo import _same_mode_think_ok, rule_gate_check

    problems: list[str] = []
    prompt_by_id = {str(p.get("id")): p for p in (prompts or [])}
    ids = [str(p.get("id") or "") for p in pairs]
    if len(ids) != len(set(ids)):
        problems.append("duplicate pair ids")
    if not pairs:
        problems.append("no pairs")
    for pair in pairs:
        pid = str(pair.get("id") or "")
        ch = pair.get("chosen") or {}
        rj = pair.get("rejected") or {}
        if ch == rj:
            problems.append(f"{pid}: chosen == rejected")
        effort = str(pair.get("effort") or "")
        ch_think = str(ch.get("think") or "")
        rj_think = str(rj.get("think") or rj.get("raw_gen") or "")
        if not _same_mode_think_ok(effort, ch_think, rj_think):
            problems.append(f"{pid}: same-mode think guard failed")
        # An explicit non-thinking pair (`off`) may carry no reasoning on either side.
        if effort in ("medium", "high", "xhigh") and not ch_think.strip():
            problems.append(f"{pid}: chosen think is empty")
        # `-onpolicy`, `-rulesplit`, `-dualjudge`, `-writeedit`, `-<pool>neg` / `-<pool>pos`, optionally with `2..n` ordinal.
        base_id = re.sub(r"-(?:onpolicy|rulesplit|dualjudge|writeedit|[a-z0-9]+(?:neg|pos))\d*$", "", pid)
        p = prompt_by_id.get(base_id)
        if p is not None:
            chosen_roll = {
                "think": ch.get("think") or "",
                "answer": ch.get("answer") or "",
                "tool_calls": ch.get("tool_calls") or [],
                "finish": "tool_calls" if ch.get("tool_calls") else "stop",
            }
            ok_ch, why_ch = rule_gate_check(p, chosen_roll)
            if not ok_ch:
                problems.append(f"{pid}: chosen fails the rule gate: {why_ch}")
            # Always re-run rule_gate_check on rejected (never trust stale meta['rule_reasons_rejected'])!
            if "raw_gen" in rj:
                rj_roll = {"think": rj.get("raw_gen") or "", "answer": "", "tool_calls": [], "finish": "length"}
            else:
                rj_roll = {
                    "think": rj.get("think") or "",
                    "answer": rj.get("answer") or "",
                    "tool_calls": rj.get("tool_calls") or [],
                    "finish": "tool_calls" if rj.get("tool_calls") else "stop",
                }
            ok_rj, _why_rj = rule_gate_check(p, rj_roll)
            # Only require rejected to fail deterministic rule_gate_check on non-dualjudge pairs (Gemma-4 edit pairs
            # intentionally contrast a rule-passing fluency-improved chosen against a rule-passing rougher rejected).
            if ok_rj and not re.search(r"-(?:dualjudge|writeedit)\d*$", pid):
                problems.append(f"{pid}: rejected also passes the rule gate")
    return problems


def audit_prompt_index() -> dict[str, dict[str, Any]]:
    """Every prompt a pair file may draw on: the ``r2b`` families and, for a merged Stage-2 file, the ``r1`` pool."""
    from refinedml.data.build_r1_dpo import build_disjoint_prompts

    return {str(p.get("id")): p for p in [*build_r2b_prompts(), *build_disjoint_prompts()]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument(
        "--audit-pairs",
        type=Path,
        default=None,
        help="Also audit an emitted dpo_pairs.jsonl: unique ids, same-mode CoT, chosen passes / rejected fails the oracle.",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ps = build_r2b_prompts()
    problems = audit_r2b_prompts(ps)
    summary = summarize_prompts(ps)
    pair_problems: list[str] = []
    pair_summary: dict[str, Any] = {}
    if args.audit_pairs is not None:
        pairs_path = resolve_path(args.audit_pairs)
        pairs = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pair_problems = audit_pairs(pairs, list(audit_prompt_index().values()))
        pair_summary = {
            "count": len(pairs),
            "by_group": dict(collections.Counter(str(p.get("group")) for p in pairs)),
            "by_source": dict(collections.Counter(str((p.get("meta") or {}).get("source") or "onpolicy") for p in pairs)),
        }
    if args.json:
        print(
            json.dumps(
                {"summary": summary, "problems": problems, "pairs": pair_summary, "pair_problems": pair_problems},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"[r2b_dpo] {summary['count']} prompts | groups={summary['by_group']} | langs={summary['by_lang']}")
        print(
            f"[r2b_dpo] user-char length min/median/max = {summary['user_chars_min']}/{summary['user_chars_median']}/{summary['user_chars_max']}"
        )
        if pair_summary:
            print(f"[r2b_dpo] {pair_summary['count']} pairs | groups={pair_summary['by_group']} | sources={pair_summary['by_source']}")
        if problems:
            print(f"[r2b_dpo] AUDIT FAIL ({len(problems)}):")
            for p in problems[:40]:
                print("  -", p)
        else:
            print("[r2b_dpo] AUDIT PASS: unique ids, zero eval/val project-name/path/prompt overlap, 0 contamination hits")
        if args.audit_pairs is not None:
            if pair_problems:
                print(f"[r2b_dpo] PAIRS AUDIT FAIL ({len(pair_problems)}):")
                for p in pair_problems[:40]:
                    print("  -", p)
            else:
                print("[r2b_dpo] PAIRS AUDIT PASS: unique ids, same-mode non-empty chosen CoT, oracle-verified chosen/rejected")
    if problems or pair_problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
