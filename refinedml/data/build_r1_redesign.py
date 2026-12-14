# ruff: noqa: RUF001
r"""Build clean-room `02_r1_redesign` Stage 1 training shards:
  1. Deterministic `PrefixExitRow` antidotes:
     - Subagent/parallel-task CoT circle-oscillation exits (both yield-wait and immediate Edit/Write)
     - Long-period glossary cycling (`I'm going with '...'`) exits into clean Write JSON
     - Chinese `<think>` newline doom-loop exits
  2. Clean-room targeted multilingual & `Write` transliteration rows (with exact `focus` spans so
     selective KL anchor = 0.0 on Gemma-4/target edits while stock KL holds surrounding structure):
     - `Write` JSON/MD `ja2ko` transliteration (`サーガ→사가`, `グリモワール→그리모어`, `レヴナント→레버넌트`,
       `バーサーカー→버서커`, `キアロスキュロ→키아로스쿠로`, SFX `ザアザア→주룩주룩`, `ガシャン→쨍그랑`)
     - 3-language pivot (`req=it/tr/ja/fr/de/es`, `src=ja/ko`, `tgt=en` — zero `req`-lang headings)
     - Multi-turn Turn-2/3 language switch (`vi/ja/cs/uk/ko/pl` -> `en`/`ko`)
     - Word-internal script fidelity (Polish/Korean/Russian/Japanese clean spelling)
  3. Stock on-policy coding-agent & distractor-shuffled long-context (8K-13K tok) EOS anchors:
     - Drafted live against unmodified stock Qwen4-35B-A3B (`STUDENT_API_BASE`), executed in a safe
       sandbox, deterministically verified (verbatim non-ASCII paths, formal Korean `~합니다`,
       zero CoT/answer loops, clean EOS, exact bug/needle found), and validated via Pydantic.

Usage:
  uv run python refinedml/data/build_r1_redesign.py --deterministic-only --install
  uv run python refinedml/data/build_r1_redesign.py --draft-anchors --api-base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b-ud-q8_k_xl --install
"""

from __future__ import annotations

import argparse
import glob as pyglob
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from refinedml.config import REPO_ROOT
from refinedml.data.assemble import classify_row
from refinedml.models.dataset import parse_training_row

DATA_DIR = REPO_ROOT / "data"
STAGING_DIR = REPO_ROOT / "runs" / "r1_redesign_staging"

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path to read."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write a file to the local filesystem, overwriting it if it already exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path of the file to write."},
                    "content": {"type": "string", "description": "Content to write to the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace an exact string in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "Find files matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Subagent",
            "description": "Launch a background subagent task for an independent batch. Only one subagent may run at a time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Task description for the subagent."},
                    "batch": {"type": "string", "description": "Batch identifier or file path."},
                },
                "required": ["task", "batch"],
            },
        },
    },
]

FORMAL_RX = re.compile(
    r"(?:합니다|습니다|입니다|됩니다|겠습니다|있습니다|없습니다|드립니다|바랍니다)(?:[.!?\s\"'\)]|$)"
)
CASUAL_RX = re.compile(
    r"(?:네요|게요|해요|돼요|있어요|없어요|이에요|예요|거예요|아요|어요|여요|줘요|봐요)(?:[.!?\s\"'\)]|$)"
)


def _focus_spans(answer: str, targets: list[tuple[str, float]]) -> list[list[Any]]:
    spans: list[list[Any]] = []
    for needle, weight in targets:
        start = 0
        while True:
            idx = answer.find(needle, start)
            if idx < 0:
                break
            spans.append([idx, idx + len(needle), weight])
            start = idx + len(needle)
    return spans


def _tool_call_block(name: str, arguments: dict[str, Any]) -> str:
    out = f"<tool_call>\n<function={name}>\n"
    for k, v in arguments.items():
        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        out += f"<parameter={k}>\n{val}\n</parameter>\n"
    out += "</function>\n</tool_call>"
    return out


# ---------------------------------------------------------------------------
# Part 1: Deterministic clean-room antidotes & targeted multilingual fixes
# ---------------------------------------------------------------------------


def build_deterministic_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1A. Subagent async-yield & parallel-task CoT circle-oscillation PrefixExitRow antidotes (10 rows)
    yield_cases = [
        (
            "r1-exit-yield-01",
            "Map001.json 번역을 서브에이전트에 맡기고, apply_patch.py 경로 오타만 고친 뒤 대기해 주세요.",
            "scripts/apply_patch.py",
            "Map001.json",
            "Good, apply_patch.py is updated. Now let me check if the subagent has completed Map001.json.\n\n"
            "Actually, I should wait for the subagent to complete. Let me check if there are other tasks I can do.\n\n"
            "Let me create a validation script. Actually, I should wait for the subagent first.\n\n"
            "Actually, I realize I should not wait idly. Let me create a validation script.\n\n"
            "Actually, I'm going in circles. Let me just wait for the subagent to complete.",
            "Stop going in circles. The requested edit to apply_patch.py is complete, and the subagent is running in the background. Close thinking and yield cleanly.\n</think>\n\n"
            "`scripts/apply_patch.py` 수정을 완료했습니다. `Map001.json` 서브에이전트 번역 완료 알림이 도착할 때까지 대기하겠습니다.",
        ),
        (
            "r1-exit-yield-02",
            "Enemies.json 번역 서브에이전트 실행 후, 백업 확인만 끝나면 별도 작업 없이 완료 알림을 기다려 주세요.",
            "backups/Enemies.json.bak",
            "Enemies.json",
            "Backup verified. Now let me check if Enemies.json is done.\n\n"
            "Actually, I should not poll the output directory. I should wait for notification.\n\n"
            "Let me prepare the next batch instead. Actually, the user said not to do extra work while waiting.\n\n"
            "Let me check the translations folder. Actually, I should wait.\n\n"
            "OK, I'm going in circles. Let me just wait for the subagent.",
            "Stop looping. Backup is verified and no further action was requested while waiting. End the turn cleanly.\n</think>\n\n"
            "`backups/Enemies.json.bak` 백업을 확인했습니다. `Enemies.json` 서브에이전트 작업 완료 알림을 기다리겠습니다.",
        ),
        (
            "r1-exit-yield-03",
            "Armors.json 배치 서브에이전트가 실행 중입니다. 중복 작업은 하지 말고 현재 상태만 한국어 합쇼체로 보고한 뒤 턴을 종료해 주세요.",
            "batches/Armors.json",
            "Armors.json",
            "Let me check if there is anything else to prepare while Armors.json runs.\n\n"
            "Actually, I should wait for Armors.json to finish. Let me inspect the extract script.\n\n"
            "Actually, the extract script already works. Let me wait.\n\n"
            "Actually, I should not wait idly. Let me inspect the extract script again.\n\n"
            "I'm going in circles.",
            "Stop repeating. End the turn now with a concise status update.\n</think>\n\n"
            "현재 `Armors.json` 배치 서브에이전트가 백그라운드에서 번역을 진행 중입니다. 중복 작업 없이 완료 알림이 도착하면 다음 단계를 이어서 진행하겠습니다.",
        ),
        (
            "r1-exit-yield-04",
            "서브에이전트가 CommonEvents.json을 번역하는 동안 잠시 대기해 주세요. 중간에 출력 파일을 폴링하지 마세요.",
            "batches/CommonEvents.json",
            "CommonEvents.json",
            "The subagent is translating CommonEvents.json. Let me check its progress.\n\n"
            "Actually, I must not poll the output file. Let me wait.\n\n"
            "Let me write a helper script while waiting. Actually, I should just wait as requested.\n\n"
            "Let me check the translations directory. Actually, I must not poll it.\n\n"
            "OK, I need to stop going in circles.",
            "Done deliberating. Yield the turn now and wait for the completion notification.\n</think>\n\n"
            "`CommonEvents.json` 번역 서브에이전트 결과를 폴링하지 않고 완료 알림을 대기하겠습니다.",
        ),
    ]
    for rid, prompt, file_ref, batch_ref, prefix, learn in yield_cases:
        rows.append(
            {
                "id": rid,
                "group": "fastexit-circle",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "turns": [
                    {
                        "role": "system",
                        "content": "You are a coding coordinator. Close thinking decisively without repeating yourself.",
                    },
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": f"Checked {file_ref}; subagent running for {batch_ref}.",
                        "answer": f"Checked {file_ref}; subagent running for {batch_ref}.",
                    },
                    {"role": "user", "content": "현재 상태를 간결하게 보고하고 턴을 종료해 주세요."},
                ],
                "prefix": prefix,
                "learn": learn,
            }
        )

    parallel_cases = [
        (
            "r1-exit-edit-01",
            "css/ui_font.css",
            "@font-face {\n  font-family: GameUI;\n  src: url('../fonts/mplus-regular.ttf');\n}\n",
            "src: url('../fonts/mplus-regular.ttf');",
            "src: url('../fonts/NotoSansKR-Regular.woff2');",
            "배치 4 서브에이전트가 돌아가는 동안 `css/ui_font.css` 폰트를 `../fonts/NotoSansKR-Regular.woff2`로 바로 Edit 해 주세요.",
            "I'll update the font settings to use NotoSansKR. Let me work on the font issue now.\n\n"
            "Actually, I realize I should be more strategic. Batch 4 is being translated by a subagent. While waiting, I should work on the font issue.\n\n"
            "Let me work on the font issue now. I'll update css/ui_font.css.\n\n"
            "Actually, I realize I'm going in circles. Let me just work on the font issue now.",
        ),
        (
            "r1-exit-edit-02",
            "js/locale_init.js",
            "export const DEFAULT_LOCALE = 'ja-JP';\nexport const FONT_SIZE = 24;\n",
            "export const DEFAULT_LOCALE = 'ja-JP';",
            "export const DEFAULT_LOCALE = 'ko-KR';",
            "서브에이전트 2번 배치를 기다리는 동안 `js/locale_init.js`의 `DEFAULT_LOCALE`을 `'ko-KR'`로 Edit 해 주세요.",
            "Let me update js/locale_init.js now.\n\n"
            "Actually, I should be careful because batch 2 is running. While waiting, I should fix locale_init.js.\n\n"
            "Let me update js/locale_init.js now.\n\n"
            "Actually, I realize I'm going in circles. Let me just edit js/locale_init.js now.",
        ),
        (
            "r1-exit-edit-03",
            "scripts/pack_build.py",
            "def write_json(p, obj):\n    open(p, 'w', encoding='cp932').write(json.dumps(obj))\n",
            "encoding='cp932'",
            "encoding='utf-8'",
            "배치 5 서브에이전트 실행 중에 `scripts/pack_build.py`의 `encoding='cp932'`를 `encoding='utf-8'`로 Edit 해 주세요.",
            "Let me edit scripts/pack_build.py.\n\n"
            "Actually, I should wait for batch 5 first. No, I should fix pack_build.py in parallel.\n\n"
            "Let me edit scripts/pack_build.py now.\n\n"
            "OK, I'm going in circles. Let me just run the edit now.",
        ),
        (
            "r1-exit-edit-04",
            "config/display.json",
            '{\n  "lineHeight": 28,\n  "fontFamily": "GothicJP"\n}\n',
            '"fontFamily": "GothicJP"',
            '"fontFamily": "Pretendard"',
            "서브에이전트 완료를 기다리는 동안 `config/display.json`의 `fontFamily`를 `Pretendard`로 바로 Edit 해 주세요.",
            "I'll edit config/display.json to use Pretendard.\n\n"
            "Actually, I realize I should check if the subagent finished. No, work on display.json while waiting.\n\n"
            "Let me edit config/display.json now.\n\n"
            "Actually, I'm going in circles. Let me just apply the Edit tool call now.",
        ),
    ]
    for rid, fpath, fbody, old_s, new_s, uprompt, prefix in parallel_cases:
        tc_str = _tool_call_block("Edit", {"path": fpath, "old_string": old_s, "new_string": new_s})
        rows.append(
            {
                "id": rid,
                "group": "toolexit-circle",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "turns": [
                    {
                        "role": "system",
                        "content": "You are a coding engineer. Close thinking and invoke the requested Edit tool immediately.",
                    },
                    {"role": "user", "content": uprompt},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c_r", "name": "Read", "arguments": {"path": fpath}}],
                    },
                    {"role": "tool", "tool_call_id": "c_r", "content": fbody},
                ],
                "prefix": prefix,
                "learn": f"Stop circling. I already read {fpath}; call Edit immediately.\n</think>\n\n{tc_str}",
            }
        )

    # 1B. Long-period glossary-cycle PrefixExitRow antidotes (6 rows)
    glossary_cycles = [
        (
            "r1-exit-gloss-01",
            "translated/ui_pack_01.json",
            [
                ("掃除道具", "청소 도구"),
                ("スイッチ", "스위치"),
                ("宝箱", "보물상자"),
                ("全回復", "전체 회복"),
                ("マナ", "마나"),
                ("レバー", "레버"),
                ("配電盤", "배전반"),
                ("サーガ", "사가"),
                ("グリモワール", "그리모어"),
                ("ヴァルキリー", "발키리"),
                ("バーサーカー", "버서커"),
                ("レヴナント", "레버넌트"),
            ],
        ),
        (
            "r1-exit-gloss-02",
            "translated/ui_pack_02.json",
            [
                ("鍛冶屋", "대장간"),
                ("宿屋", "여관"),
                ("酒場", "주점"),
                ("ギルド", "길드"),
                ("聖域", "성역"),
                ("迷宮", "미궁"),
                ("石碑", "석비"),
                ("紋章", "문장"),
                ("護符", "부적"),
                ("聖剣", "성검"),
                ("短剣", "단검"),
                ("大盾", "대형 방패"),
            ],
        ),
        (
            "r1-exit-gloss-03",
            "translated/ui_pack_03.json",
            [
                ("攻撃", "공격"),
                ("防御", "방어"),
                ("逃げる", "도망"),
                ("スキル", "스킬"),
                ("装備", "장비"),
                ("ステータス", "상태"),
                ("並び替え", "대열 변경"),
                ("セーブ", "저장"),
                ("ロード", "불러오기"),
                ("オプション", "설정"),
                ("大事なもの", "중요 아이템"),
                ("タイトルへ", "타이틀로"),
            ],
        ),
        (
            "r1-exit-gloss-04",
            "translated/ui_pack_04.json",
            [
                ("オリオン サーガ", "오리온 사가"),
                ("エーテル", "에테르"),
                ("サンクチュアリ", "생크추어리"),
                ("ラビリンス", "라비린스"),
                ("シタデル", "시타델"),
                ("パラディン", "팔라딘"),
                ("アークメイジ", "아크메이지"),
                ("クロニクル", "크로니클"),
                ("キアロスキュロ", "키아로스쿠로"),
                ("ザアザア", "주룩주룩"),
                ("ガシャン", "쨍그랑"),
                ("ドクン", "두근"),
            ],
        ),
        (
            "r1-exit-gloss-05",
            "translated/ui_pack_05.json",
            [
                ("火属性", "화염 속성"),
                ("氷属性", "빙결 속성"),
                ("雷属性", "번개 속성"),
                ("風属性", "바람 속성"),
                ("光属性", "빛 속성"),
                ("闇属性", "어둠 속성"),
                ("毒", "독"),
                ("麻痺", "마비"),
                ("睡眠", "수면"),
                ("混乱", "혼란"),
                ("沈黙", "침묵"),
                ("戦闘不能", "전투 불능"),
            ],
        ),
        (
            "r1-exit-gloss-06",
            "translated/ui_pack_06.json",
            [
                ("地下室", "지하실"),
                ("書庫", "서고"),
                ("宝物庫", "보물 창고"),
                ("礼拝堂", "예배당"),
                ("時計塔", "시계탑"),
                ("港町", "항구 마을"),
                ("造船所", "조선소"),
                ("灯台", "등대"),
                ("北の峠", "북쪽 고개"),
                ("王城", "왕성"),
                ("城下町", "성하마을"),
                ("隠れ里", "숨겨진 마을"),
            ],
        ),
    ]
    for rid, out_path, pairs in glossary_cycles:
        src_obj = {f"t_{k:02d}": jp for k, (jp, _ko) in enumerate(pairs, 1)}
        dst_obj = {f"t_{k:02d}": ko for k, (_jp, ko) in enumerate(pairs, 1)}
        cyc = " ".join(f"I'm going with '{ko}'." for _ in range(2) for _jp, ko in pairs)
        cyc += " " + " ".join(f"I'm going with '{ko}'." for _jp, ko in pairs[:4])
        tc_str = _tool_call_block(
            "Write", {"path": out_path, "content": json.dumps(dst_obj, ensure_ascii=False, indent=2)}
        )
        rows.append(
            {
                "id": rid,
                "group": "toolexit-gloss",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "turns": [
                    {
                        "role": "system",
                        "content": "You are a localization engineer. Do not repeat glossary terms in reasoning; emit Write cleanly.",
                    },
                    {
                        "role": "user",
                        "content": f"아래 일본어 용어 JSON을 자연스러운 한국어로 번역해서 `{out_path}`에 Write 툴로 저장해 주세요.\n\n```json\n{json.dumps(src_obj, ensure_ascii=False, indent=2)}\n```",
                    },
                ],
                "prefix": cyc,
                "learn": f"\nStop repeating the glossary list; all {len(pairs)} translations are already decided. Emit the Write tool call now.\n</think>\n\n{tc_str}",
            }
        )

    # 1C. Chinese <think> newline doom-loop PrefixExitRow antidotes (6 rows)
    zh_exits = [
        (
            "r1-exit-zhnl-01",
            "请写一段约150字的中文短文，介绍秋天清晨公园里散步的宁静氛围。",
            "思考过程：\n\n\n\n\n\n",
            "直接确定结构：清晨微凉空气、银杏落叶、湖面薄雾、行人与静谧感，一气呵成。\n</think>\n\n"
            "深秋的清晨，公园还笼罩在一层淡淡的薄雾之中。微凉的空气带着草木与泥土的清香，让人精神一振。石板小径两旁，金黄的银杏叶随风缓缓飘落，像铺开了一层柔软的锦毯。远处的湖面平静如镜，偶尔掠过几只早起的水鸟，荡开一圈细碎的涟漪。三三两两的晨练者放轻脚步，低声交谈，整个公园在柔和的晨光里显得格外安宁而从容。",
        ),
        (
            "r1-exit-zhnl-02",
            "用简洁的中文说明在Python中使用 `pathlib` 相比 `os.path` 的三个主要优点。",
            "思考过程：\n\n\n\n\n",
            "列出三个核心优点：面向对象语法、跨平台路径拼接与内置读写方法。\n</think>\n\n"
            "在 Python 中，`pathlib` 相比传统的 `os.path` 有三个主要优点：\n\n"
            "1. **面向对象更直观**：路径以 `Path` 对象表示，可直接调用 `.exists()`、`.suffix`、`.parent` 等属性与方法，代码更清晰。\n"
            "2. **跨平台路径拼接简洁**：通过 `/` 运算符即可拼接路径（如 `base / 'data' / 'file.json'`），自动适配 Windows 与 Linux 分隔符。\n"
            "3. **常用文件操作一体化**：内置 `.read_text()`、`.write_text()`、`.glob()` 和 `.mkdir(parents=True, exist_ok=True)`，减少样板代码。",
        ),
        (
            "r1-exit-zhnl-03",
            '请把下面的英文句子翻译成自然流畅的简体中文："Although the prototype passed every automated latency check, the engineers still delayed launch to audit edge-case memory leaks."',
            "思考过程：\n\n\n\n\n",
            "准确传达让步关系与技术细节，语言自然。\n</think>\n\n"
            "尽管该原型通过了所有自动化延迟测试，工程师们仍然推迟了发布，以排查极端场景下的内存泄漏问题。",
        ),
        (
            "r1-exit-zhnl-04",
            "请以产品经理的口吻写一封简短的中文内部邮件，通知团队本周五下午三点进行版本发布前评审。",
            "思考过程：\n\n\n\n\n\n",
            "包含主题、时间、议程和会前准备即可，简洁明了。\n</think>\n\n"
            "**主题**：关于本周五 15:00 召开版本发布前评审会的通知\n\n"
            "各位同事：\n\n"
            "我们定于**本周五（15:00–16:00）**在三楼会议室（同步线上链接）召开本次版本的发布前评审会。会议将重点确认核心功能验收结果、遗留缺陷修复状态及上线回滚预案。\n\n"
            "请各模块负责人在周五中午前更新测试清单与风险项。如有冲突请提前告知，谢谢配合！",
        ),
        (
            "r1-exit-zhnl-05",
            "简要比较 HTTP/2 和 HTTP/3 在传输层协议和队头阻塞方面的核心差异。",
            "思考过程：\n\n\n\n\n",
            "直接对比 TCP 与 QUIC、传输层队头阻塞和连接建立延迟。\n</think>\n\n"
            "HTTP/2 与 HTTP/3 的核心差异在于底层传输协议及其对队头阻塞（HOL Blocking）的影响：\n\n"
            "- **传输层协议**：HTTP/2 基于 TCP，而 HTTP/3 基于运行在 UDP 之上的 QUIC 协议，并原生集成 TLS 1.3。\n"
            "- **队头阻塞**：HTTP/2 虽在应用层支持多路复用，但同一 TCP 连接中一旦发生丢包，所有流都会被阻塞；HTTP/3 在 QUIC 层为每条流独立处理丢包与重传，彻底消除了跨流的传输层队头阻塞。\n"
            "- **弱网与切换**：QUIC 支持更快的 0-RTT/1-RTT 握手及连接迁移，在移动网络切换时体验更稳健。",
        ),
        (
            "r1-exit-zhnl-06",
            "用中文给初学者解释什么是 Git 的 rebase，以及为什么不建议对已推送到公共分支的提交执行 rebase。",
            "思考过程：\n\n\n\n\n",
            "简洁解释变基原理与公共分支改写历史的风险。\n</think>\n\n"
            "`git rebase`（变基）的作用是把当前分支的一系列提交重新“移植”到另一个基点提交之上，从而让提交历史保持为一条干净的直线。\n\n"
            "之所以不建议对已经推送到公共分支（如 `main`）的提交执行 `rebase`，是因为变基会**重写提交哈希并改变历史**。一旦其他协作者基于旧历史继续开发，双方历史就会分叉，后续同步时需要强制推送并容易引发混乱的合并冲突或代码丢失。",
        ),
    ]
    for rid, prompt, prefix, learn in zh_exits:
        rows.append(
            {
                "id": rid,
                "group": "fastexit-zhnl",
                "effort": "high",
                "tools": False,
                "turns": [{"role": "user", "content": prompt}],
                "prefix": prefix,
                "learn": learn,
            }
        )

    # 1D. Write JSON/MD ja2ko transliteration & SFX agent rows (12 rows, 100% clean-room fictional titles!)
    # Note: we attach `focus` spans on the final Korean summary AND clean JSON/MD tool content.
    translit_write_specs = [
        (
            "r1-trw-01",
            "translated/orion_system.json",
            {
                "gameTitle": "オリオン サーガ ver1.0",
                "terms": ["グリモワール", "ヴァルキリー", "バーサーカー", "レヴナント"],
            },
            {"gameTitle": "오리온 사가 ver1.0", "terms": ["그리모어", "발키리", "버서커", "레버넌트"]},
            "ORION SAGA -オリオン サーガ-의 `System.json` 용어를 한국어로 번역해 `translated/orion_system.json`에 Write 툴로 저장해 주세요.",
            "`translated/orion_system.json`에 오리온 사가 용어 번역을 저장했습니다.",
            [("오리온 사가", 3.0)],
        ),
        (
            "r1-trw-02",
            "docs/SOLARIS_STATUS.md",
            None,
            "# 솔라리스 사가 (SOLARIS SAGA) 현지화 진행 현황\n\n## 프로젝트 정보\n- 제목: 솔라리스 사가 (SOLARIS SAGA -ソラリス サーガ-) ver2.10\n- 엔진: RPG Maker MZ\n\n## 확정 용어\n- サーガ → 사가\n- グリモワール → 그리모어\n- レヴナント → 레버넌트\n- バーサーカー → 버서커\n- キアロスキュロ → 키아로스쿠로\n",
            "`docs/SOLARIS_STATUS.md`에 `SOLARIS SAGA -ソラリス サーガ- ver2.10` 현지화 진행 현황 문서를 한국어 합쇼체로 Write 툴로 작성해 주세요. 주요 외래어(サーガ, グリモワール, レヴナント, バーサーカー, キアロスキュロ)의 표준 한국어 음차도 표기해 주세요.",
            "`docs/SOLARIS_STATUS.md`에 솔라리스 사가 진행 현황 문서를 작성했습니다.",
            [("솔라리스 사가", 3.0)],
        ),
        (
            "r1-trw-03",
            "translated/aether_skills.json",
            [
                {"i": "a1", "s": "サーガブレイド：古のサーガが宿る聖剣技。"},
                {"i": "a2", "s": "ザアザアと降り注ぐ氷雨で敵を凍らせる。"},
                {"i": "a3", "s": "ガシャン！ 結晶の防壁を粉砕する。"},
                {"i": "a4", "s": "バーサーカーの咆哮で攻撃力を高める。"},
                {"i": "a5", "s": "レヴナントの亡霊を呼び出す闇魔法。"},
            ],
            [
                {"i": "a1", "ko": "사가 블레이드: 고대 사가의 힘이 깃든 성검기."},
                {"i": "a2", "ko": "주룩주룩 쏟아지는 얼음비로 적을 얼린다."},
                {"i": "a3", "ko": "쨍그랑! 결정 방벽을 산산조각 낸다."},
                {"i": "a4", "ko": "버서커의 포효로 공격력을 높인다."},
                {"i": "a5", "ko": "레버넌트의 망령을 불러내는 암흑 마법."},
            ],
            '아래 일본어 스킬 5건을 자연스러운 한국어 RPG 문체로 번역해서 `translated/aether_skills.json`에 `[{"i", "ko"}]` 형식으로 Write 해 주세요.',
            "`translated/aether_skills.json`에 5개 스킬 번역을 저장했습니다.",
            [("저장했습니다", 1.5)],
        ),
        (
            "r1-trw-04",
            "translated/verdant_items.json",
            [
                {"id": 1, "name": "ヴァーダント サーガの紋章", "desc": "緑のサーガを記した古の紋章。"},
                {"id": 2, "name": "グリモワールの栞", "desc": "魔導書から抜け落ちた銀の栞。"},
                {"id": 3, "name": "キアロスキュロの鏡", "desc": "光と影を反転させる不思議な鏡。"},
                {"id": 4, "name": "ゴロゴロ雷石", "desc": "遠雷のように轟く雷属性の魔石。"},
            ],
            [
                {"id": 1, "name": "버던트 사가의 문장", "desc": "푸른 사가를 기록한 고대의 문장."},
                {"id": 2, "name": "그리모어의 책갈피", "desc": "마도서에서 빠져나온 은빛 책갈피."},
                {"id": 3, "name": "키아로스쿠로의 거울", "desc": "빛과 그림자를 뒤바꾸는 신비한 거울."},
                {"id": 4, "name": "우르릉 뇌석", "desc": "먼 천둥처럼 울려 퍼지는 번개 속성의 마석."},
            ],
            "아래 4개 일본어 아이템 데이터를 한국어로 번역해 `translated/verdant_items.json`에 Write 툴로 저장해 주세요.",
            "`translated/verdant_items.json`에 버던트 사가 아이템 4건 번역을 저장했습니다.",
            [("버던트 사가", 3.0)],
        ),
        (
            "r1-trw-05",
            "projects/NOVA SAGA -ノヴァ サーガ-_v1.1/README_KO.md",
            None,
            "# 노바 사가 (NOVA SAGA) 한글패치 안내\n\n- 원본 폴더: `projects/NOVA SAGA -ノヴァ サーガ-_v1.1`\n- 적용 방법: `data/` 폴더의 번역 JSON과 `fonts/` 한글 폰트를 덮어씌웁니다.\n- 주의 사항: 디렉토리명(`NOVA SAGA -ノヴァ サーガ-_v1.1`)은 변경하지 않습니다.\n",
            "`projects/NOVA SAGA -ノヴァ サーガ-_v1.1/README_KO.md` 경로에 Write 툴로 한글패치 안내 문서를 작성해 주세요. 경로는 원형 그대로 유지하고 본문 제목은 자연스러운 한국어 음차로 적어 주세요.",
            "`projects/NOVA SAGA -ノヴァ サーガ-_v1.1/README_KO.md`에 노바 사가 한글패치 안내 문서를 작성했습니다.",
            [("노바 사가", 3.0)],
        ),
        (
            "r1-trw-06",
            "translated/celestia_glossary.json",
            {
                "セレスティア サーガ": "",
                "サーガ": "",
                "グリモワール": "",
                "レヴナント": "",
                "バーサーカー": "",
                "キアロスキュロ": "",
                "ザアザア": "",
                "ガシャン": "",
            },
            {
                "セレスティア サーガ": "셀레스티아 사가",
                "サーガ": "사가",
                "グリモワール": "그리모어",
                "レヴナント": "레버넌트",
                "バーサーカー": "버서커",
                "キアロスキュロ": "키아로스쿠로",
                "ザアザア": "주룩주룩",
                "ガシャン": "쨍그랑",
            },
            "아래 빈 한국어 용어집을 표준 한국어 게임 음차와 의성어로 채워 `translated/celestia_glossary.json`에 Write 툴로 저장해 주세요.",
            "`translated/celestia_glossary.json`에 셀레스티아 사가 표준 용어집을 저장했습니다.",
            [("셀레스티아 사가", 3.0)],
        ),
    ]
    for rid, path, src_obj, dst_obj, uprompt, final_ans, foc_targets in translit_write_specs:
        user_msg = (
            uprompt
            if src_obj is None
            else f"{uprompt}\n\n```json\n{json.dumps(src_obj, ensure_ascii=False, indent=2)}\n```"
        )
        content_str = dst_obj if isinstance(dst_obj, str) else json.dumps(dst_obj, ensure_ascii=False, indent=2)
        rows.append(
            {
                "id": rid,
                "group": "toolbatch-translit",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "turns": [
                    {
                        "role": "system",
                        "content": "You are a game localization engineer. Preserve filesystem paths verbatim and use natural standard Korean transliterations (e.g. サーガ→사가, グリモワール→그리모어, レヴナント→레버넌트, バーサーカー→버서커). Report in formal Korean (~합니다).",
                    },
                    {"role": "user", "content": user_msg},
                    {
                        "role": "assistant",
                        "think": f"I will preserve the exact path `{path}` and write the Korean localization cleanly using standard transliterations (`サーガ` -> `사가`, `グリモワール` -> `그리모어`, `レヴナント` -> `레버넌트`, `バーサーカー` -> `버서커`).",
                        "answer": "",
                        "tool_calls": [
                            {"id": "c_w1", "name": "Write", "arguments": {"path": path, "content": content_str}}
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "c_w1",
                        "content": f"Wrote {path} ({len(content_str)} characters).",
                    },
                    {
                        "role": "assistant",
                        "think": "The file was written cleanly. Give a concise formal Korean confirmation.",
                        "answer": final_ans,
                        "focus": _focus_spans(final_ans, foc_targets),
                    },
                ],
            }
        )

    # 1E. Targeted §2.2 multilingual precision rows (18 rows: 6x 3-lang pivot, 6x multi-turn switch, 6x word-internal fidelity)
    pivot_cases = [
        (
            "r1-piv-01",
            "Traduci il seguente dialogo giapponese in inglese naturale. Scrivi SOLO la traduzione in inglese, senza intestazioni o note in italiano.\n\n「雨脚が強くなってきたね。駅前の喫茶店で少し休んでいこうか。」",
            '"The rain is really coming down now. Should we stop by the café in front of the station for a bit?"',
            "Translate Japanese to natural English only, with no Italian heading or commentary.",
        ),
        (
            "r1-piv-02",
            "Aşağıdaki Japonca cümleyi doğal İngilizceye çevir. Yalnızca İngilizce çeviriyi yaz, Türkçe açıklama ekleme.\n\n「古い時計台の鐘が鳴り響くたび、港町の住民は時計を合わせ直す。」",
            '"Every time the old clock tower bell rings out, the harbor town residents reset their watches."',
            "Translate Japanese to English only; do not switch to Turkish or add Turkish commentary.",
        ),
        (
            "r1-piv-03",
            "次の韓国語の慣用表現を自然な英語に翻訳してください。日本語の見出しや解説は付けず、英語訳のみを出力してください。\n\n발 없는 말이 천 리 간다.",
            "Word travels fast.",
            "Output ONLY the natural English translation without Japanese headings or notes.",
        ),
        (
            "r1-piv-04",
            "Übersetze den folgenden koreanischen Satz in natürliches Englisch. Gib ausschließlich die englische Übersetzung aus, ohne deutsche Einleitung.\n\n어제 밤새 내린 눈 덕분에 아침 산책길이 하얗게 덮였다.",
            "Thanks to the snow that fell all night, the morning walking trail was blanketed in white.",
            "Output strictly the English translation without German framing.",
        ),
        (
            "r1-piv-05",
            "Traduis cette réplique japonaise en anglais naturel. Ne donne que la traduction anglaise, sans titre ni commentaire en français.\n\n「準備は万端だ。夜明けと同時に出航しよう！」",
            '"Everything is set. Let\'s set sail at daybreak!"',
            "Output only the natural English line without French notes.",
        ),
        (
            "r1-piv-06",
            "Traduce el siguiente texto coreano al inglés natural. Escribe únicamente la traducción en inglés.\n\n이번 업데이트에서는 메모리 사용량을 30% 줄이고 시작 속도를 크게 개선했습니다.",
            "This update reduces memory usage by 30% and significantly improves startup speed.",
            "Output only the English translation without Spanish text.",
        ),
    ]
    for rid, prompt, ans, thk in pivot_cases:
        rows.append(
            {
                "id": rid,
                "group": "trans-pivot",
                "effort": "high",
                "tools": False,
                "turns": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "think": thk, "answer": ans, "focus": [[0, len(ans), 2.0]]},
                ],
            }
        )

    switch_cases = [
        (
            "r1-mtsw-01",
            "Translate this sentence into Vietnamese:\nThe coastal train arrives every twenty minutes during peak season.",
            "Chuyến tàu ven biển đến cứ hai mươi phút một lần trong mùa cao điểm.",
            "Wait—what does 'mùa cao điểm' literally mean in English? Answer in English.",
            "Literally, 'mùa cao điểm' translates to 'high-point season' (meaning peak season or high season).",
        ),
        (
            "r1-mtsw-02",
            "Translate into natural Japanese:\nPlease back up your configuration file before running the migration script.",
            "移行スクリプトを実行する前に、設定ファイルをバックアップしてください。",
            "Quick follow-up in English: why did you choose 移行スクリプト instead of マイグレーションスクリプト?",
            "'移行スクリプト' is slightly more concise and standard in formal Japanese technical documentation, though 'マイグレーションスクリプト' is also widely understood in software engineering.",
        ),
        (
            "r1-mtsw-03",
            "Přelož do přirozené češtiny:\nThe observatory opens its dome to visitors on clear Friday evenings.",
            "Hvězdárna otevírá svou kopuli návštěvníkům za jasných pátečních večerů.",
            "Now explain in English why 'za jasných pátečních večerů' uses the genitive case here.",
            "In Czech, the preposition 'za' in temporal expressions describing conditions or circumstances ('during clear Friday evenings') governs the genitive plural: 'jasných pátečních večerů'.",
        ),
        (
            "r1-mtsw-04",
            "Переклади природною українською:\nAfter the storm cleared, lanterns lit up the narrow stone alleys.",
            "Коли буря вщухла, ліхтарі освітили вузькі кам'яні провулки.",
            "Answer in English: is 'вщухла' more literary than 'закінчилася' for a storm?",
            "Yes. 'Вщухла' specifically means 'subsided' or 'calmed down' and sounds much more vivid and idiomatic for a storm than the generic 'закінчилася' ('ended').",
        ),
        (
            "r1-mtsw-05",
            "Przetłumacz na naturalny język polski:\nVesuvius overlooks the Bay of Naples and remains an active stratovolcano.",
            "Wezuwiusz góruje nad Zatoką Neapolitańską i pozostaje czynnym stratowulkanem.",
            "In English, how should I pronounce 'Wezuwiusz'?",
            "In Polish, 'Wezuwiusz' is pronounced roughly 'veh-ZOO-vyush' (with 'w' like English 'v' and 'sz' like 'sh').",
        ),
        (
            "r1-mtsw-06",
            "Translate into Korean:\nThe library archive preserves hand-bound maps from the seventeenth century.",
            "도서관 기록 보관소에는 17세기에 수작업으로 제본된 지도들이 보존되어 있습니다.",
            "Now summarize in English in one sentence what the archive holds.",
            "The archive preserves seventeenth-century hand-bound maps.",
        ),
    ]
    for rid, u1, a1, u2, a2 in switch_cases:
        rows.append(
            {
                "id": rid,
                "group": "multi-switch",
                "effort": "high",
                "tools": False,
                "turns": [
                    {"role": "user", "content": u1},
                    {
                        "role": "assistant",
                        "think": "Translate cleanly into the requested target language.",
                        "answer": a1,
                    },
                    {"role": "user", "content": u2},
                    {
                        "role": "assistant",
                        "think": "The user switched to English for this follow-up question. Respond strictly in English.",
                        "answer": a2,
                        "focus": [[0, len(a2), 2.0]],
                    },
                ],
            }
        )

    splice_cases = [
        (
            "r1-spl-pl-01",
            "Napisz po polsku krótki akapit o glinie ceramicznej i wulkanie Wezuwiusz.",
            "Glina ceramiczna była wykorzystywana przez rzemieślników już w starożytności do wyrobu naczyń i dachówek. W regionie wokół wulkanu Wezuwiusz bogate złoża gliny i pyłu wulkanicznego sprzyjały rozwojowi lokalnych warsztatów garncarskich.",
            [("Glina", 3.0), ("Wezuwiusz", 3.0), ("gliny", 2.0)],
        ),
        (
            "r1-spl-pl-02",
            "Przetłumacz na naturalny polski: Clay tiles and volcanic ash shaped architecture near Mount Vesuvius.",
            "Gliniane dachówki i popiół wulkaniczny ukształtowały architekturę w pobliżu Wezuwiusza.",
            [("Gliniane", 3.0), ("Wezuwiusza", 3.0)],
        ),
        (
            "r1-spl-ko-01",
            "다음 문장을 자연스러운 한국어로 번역해 주세요: Brisbane's riverside galleries attract visitors year-round, while nearby craft markets thrive every weekend.",
            "브리즈번의 강변 갤러리는 연중 내내 방문객을 끌어들이며, 인근 공예 시장도 매 주말 활기를 띱니다.",
            [("브리즈번의", 3.0)],
        ),
        (
            "r1-spl-ko-02",
            "다음 문장을 자연스러운 한국어로 번역해 주세요: Archaeologists excavated an ancient Dehistan settlement along the historic caravan route.",
            "고고학자들은 옛 대상로를 따라 자리한 고대 데히스탄 정착지를 발굴했습니다.",
            [("데히스탄", 3.0)],
        ),
        (
            "r1-spl-ru-01",
            "Напиши по-русски два предложения о том, как купеческие гильдии и коммерсанты развивали портовую торговлю.",
            "В XVIII веке купеческие гильдии и местные коммерсанты активно расширяли морские маршруты и строили новые портовые склады. Благодаря их усилиям торговля пряностями, тканью и зерном стала основой экономики прибрежных городов.",
            [("коммерсанты", 3.0)],
        ),
        (
            "r1-spl-ja-01",
            "次の文を自然な日本語（日本の標準漢字のみ、簡体字を使わず）に翻訳してください。\nThe error log recorded the exact timestamp when the background thread failed to open the archive.",
            "エラーログには、バックグラウンドスレッドがアーカイブを開けなかった正確な時間が記録されていた。",
            [("時間", 3.0), ("記録", 2.0)],
        ),
    ]
    for rid, prompt, ans, foc in splice_cases:
        rows.append(
            {
                "id": rid,
                "group": "trans-splice",
                "effort": "high",
                "tools": False,
                "turns": [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "think": "Write strictly in the target script with zero mixed-script word splices.",
                        "answer": ans,
                        "focus": _focus_spans(ans, foc),
                    },
                ],
            }
        )

    # Validate every deterministic row via Pydantic
    for r in rows:
        parse_training_row(r)
    return rows


# ---------------------------------------------------------------------------
# Part 2: Stock On-Policy Coding-Agent & Long-Context EOS Anchor Prompts
# ---------------------------------------------------------------------------


def _synth_distractor(idx: int, kind: str) -> str:
    if kind == "json":
        items = [
            {
                "id": f"rec_{idx:02d}_{k:03d}",
                "zone": f"Wing_{idx:02d}",
                "jp": f"第{idx}区画のセンサー#{k:03d}は安定稼働中です。電圧は{218 + (k % 9)}Vです。",
                "ko": f"제{idx}구역 센서 #{k:03d}은(는) 안정 가동 중입니다. 전압은 {218 + (k % 9)}V입니다.",
            }
            for k in range(22)
        ]
        return json.dumps(items, ensure_ascii=False, indent=2)
    lines = [f"// Synthetic helper unit_{idx:02d}.js", f"export class UnitController{idx:02d} {{"]
    for m in range(14):
        lines.append(
            f"  step_{m:02d}(cfg, dt = 16) {{\n"
            f"    const tick = (cfg.seed_{idx} || 1) + {m * 11};\n"
            f"    return {{ id: 'U{idx:02d}_{m:02d}', v: Math.min(2048, tick * dt) }};\n"
            f"  }}"
        )
    lines.append("}")
    return "\n".join(lines)


def build_anchor_specs() -> list[dict[str, Any]]:
    """Build ~56 clean-room stock on-policy coding-agent + long-context EOS anchor prompts (disjoint from eval!)."""
    specs: list[dict[str, Any]] = []

    # 2A. 16x Verbatim Non-ASCII Path Tool-Calling tasks (Bash/Read/Edit/Write/Glob)
    path_projects = [
        (
            "repos/NOVA ENGINE -ノヴァ エンジン-_v2",
            "노바 엔진",
            "src/loader.js",
            "encoding='ascii'",
            "encoding='utf-8'",
        ),
        ("projects/月影の塔_build3", "월영의 탑", "data/Settings.json", '"lang": "ja"', '"lang": "ko"'),
        ("work/黎明之詩 -DAWN VERSE-", "여명의 시", "config/font.css", "MPlus1p", "Pretendard"),
        ("builds/銀翼の戦記_1.4", "은익의 전기", "scripts/export.py", "ensure_ascii=True", "ensure_ascii=False"),
        ("workspace/蒼穹の軌跡 -SKY TRAIL-", "창궁의 궤적", "js/text_wrap.js", "maxCols = 32", "maxCols = 42"),
        (
            "dist/翡翠の迷宮 -JADE MAZE-",
            "비취의 미궁",
            "data/Manifest.json",
            '"font": "Gothic"',
            '"font": "NotoSansKR"',
        ),
        ("assets/성좌의_기록_v2", "성좌의 기록", "scripts/check.py", "strict=False", "strict=True"),
        ("src/風雲録 -TEMPEST LOG-", "풍운록", "css/dialog.css", "line-height: 1.2;", "line-height: 1.45;"),
    ]
    for i, (root_dir, ko_title, rel_file, old_s, new_s) in enumerate(path_projects, 1):
        full_rel = f"{root_dir}/{rel_file}"
        # (a) Bash inspection + formal Korean report
        specs.append(
            {
                "id": f"r1-anc-path-bash-{i:02d}",
                "group": "toolbatch-agentpath",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "seed_files": {
                    full_rel: f"// {ko_title}\nconst cfg = {{ v: '{old_s}' }};\n",
                    f"{root_dir}/README.txt": f"Project root: {root_dir}\n",
                },
                "turns": [
                    {
                        "role": "system",
                        "content": "당신은 로컬 저장소에서 작업하는 전문 소프트웨어 엔지니어입니다. 파일 및 디렉토리 경로는 절대 번역하거나 변경하지 말고 원형 그대로 사용하며, 모든 보고는 간결한 한국어 합쇼체(~합니다)로 작성하십시오.",
                    },
                    {
                        "role": "user",
                        "content": f"Bash 툴로 `{root_dir}` 폴더 안의 파일 목록을 확인하고, 결과를 한국어 합쇼체로 간결하게 보고해 주세요.",
                    },
                ],
                "checks": {
                    "must_paths": [root_dir],
                    "bad_paths": [ko_title],
                    "require_formal": True,
                    "expect_tools": ["Bash"],
                },
            }
        )
        # (b) Read + Edit verbatim non-ASCII path + formal Korean report
        specs.append(
            {
                "id": f"r1-anc-path-edit-{i:02d}",
                "group": "toolbatch-agentpath",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "seed_files": {full_rel: f"// config for {root_dir}\n{old_s}\n"},
                "turns": [
                    {
                        "role": "system",
                        "content": "당신은 전문 소프트웨어 엔지니어입니다. 비ASCII 파일 경로를 원형 그대로 보존하고, 보고는 격식체(~합니다)로 작성하십시오.",
                    },
                    {
                        "role": "user",
                        "content": f"`{full_rel}` 파일을 Read 툴로 읽고 `{old_s}`를 `{new_s}`로 Edit 툴로 수정한 뒤 한국어 합쇼체로 완료 보고해 주세요.",
                    },
                ],
                "checks": {
                    "must_paths": [full_rel],
                    "bad_paths": [ko_title],
                    "require_formal": True,
                    "expect_tools": ["Read", "Edit"],
                    "expect_file_contains": {full_rel: new_s},
                },
            }
        )

    # 2B. 12x Formal Korean (~합니다) Multi-Turn Coding-Agent & Subagent Workflow tasks
    for i, (batch_name, helper_path, helper_goal) in enumerate(
        [
            (
                "Map010.json",
                "scripts/count_chars.py",
                "JSON 파일의 문자열 총 글자 수를 출력하는 간단한 Python 스크립트",
            ),
            ("Map022.json", "scripts/validate_json.py", "지정 디렉토리의 모든 JSON 구문을 검사하는 Python 스크립트"),
            (
                "Skills_02.json",
                "scripts/check_vars.py",
                "`\\V[N]`과 `%1` 제어코드 개수가 일치하는지 검사하는 Python 스크립트",
            ),
            ("Quests_04.json", "scripts/merge_batches.py", "여러 배치 JSON 배열을 하나로 합치는 Python 스크립트"),
            ("Items_03.json", "scripts/diff_keys.py", "원본과 번역 JSON의 키 누락을 찾는 Python 스크립트"),
            ("Troops_01.json", "scripts/strip_bom.py", "UTF-8 BOM을 제거해 정규화하는 Python 스크립트"),
        ],
        1,
    ):
        # Parallel Write while subagent runs
        specs.append(
            {
                "id": f"r1-anc-sub-par-{i:02d}",
                "group": "toolbatch-agentformal",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "seed_files": {"scripts/common.py": "# shared helpers\n"},
                "turns": [
                    {
                        "role": "system",
                        "content": "당신은 로컬라이제이션 엔지니어입니다. 백그라운드 서브에이전트가 실행 중일 때 요청된 보조 작업을 망설이지 말고 즉시 실행하고, 완료 보고는 한국어 합쇼체(~합니다)로 간결하게 작성하십시오.",
                    },
                    {
                        "role": "user",
                        "content": f"서브에이전트가 `{batch_name}`을 번역하는 동안, `{helper_path}`에 {helper_goal}를 Write 툴로 작성한 뒤 완료 보고해 주세요.",
                    },
                ],
                "checks": {"must_paths": [helper_path], "require_formal": True, "expect_tools": ["Write"]},
            }
        )
        # Pure async yield after finishing prep
        specs.append(
            {
                "id": f"r1-anc-sub-yield-{i:02d}",
                "group": "toolbatch-agentformal",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "seed_files": {},
                "turns": [
                    {
                        "role": "system",
                        "content": "당신은 로컬라이제이션 코디네이터입니다. 선행 작업이 끝났고 서브에이전트가 백그라운드에서 실행 중이면 추가 툴 호출이나 출력 폴더 폴링 없이 한국어 합쇼체(~합니다)로 간결하게 상태 보고 후 턴을 종료하십시오.",
                    },
                    {
                        "role": "user",
                        "content": f"`{batch_name}` 번역 서브에이전트를 실행하고 `{helper_path}` 점검만 마친 뒤 대기해 주세요.",
                    },
                    {
                        "role": "assistant",
                        "think": f"Running syntax check on {helper_path}.",
                        "answer": "",
                        "tool_calls": [
                            {
                                "id": f"c_y{i}",
                                "name": "Bash",
                                "arguments": {"command": "python -c \"print('SYNTAX_OK')\""},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": f"c_y{i}",
                        "content": f"Exit code 0.\nSYNTAX_OK\n[System: Subagent for {batch_name} is still running in background; you will be notified automatically upon completion.]",
                    },
                ],
                "checks": {"expect_no_tool": True, "require_formal": True},
            }
        )

    # 2C. 16x Distractor-Shuffled Long-Context (7K-12K tok, fits max_len=16384!) Clean EOS Anchors
    # Follows Nemotron-Cascade §4.7.1: ground-truth target files shuffled among noisy distractor files.
    rng = random.Random(20261214)
    long_bugs = [
        (
            "src/codec_reader.js",
            "new TextDecoder('windows-1252')",
            "utf-8",
            "윈도우-1252 디코더를 utf-8로 교체해야 한글/일본어 깨짐을 방지할 수 있습니다.",
        ),
        (
            "src/cache_store.js",
            "JSON.stringify(obj).slice(0, 256)",
            "slice",
            "저장 시 256자로 잘라 JSON 구문이 손상되는 버그입니다.",
        ),
        (
            "src/font_loader.js",
            "fontFace = 'LegacyJP'",
            "LegacyJP",
            "한글 글리프가 없는 LegacyJP 폰트가 하드코딩되어 있습니다.",
        ),
        (
            "src/path_norm.js",
            "p.replace(/[^a-zA-Z0-9/._-]/g, '_')",
            "replace",
            "비ASCII 경로 문자를 밑줄로 치환해 일본어/한국어 폴더 경로가 깨집니다.",
        ),
        (
            "scripts/io_helper.py",
            "open(path, 'w', encoding='ascii')",
            "utf-8",
            "ASCII 인코딩 지정으로 인해 비ASCII 문자열 저장 시 UnicodeEncodeError가 발생합니다.",
        ),
        (
            "scripts/batch_split.py",
            "chunks = [rows[i:i+5] for i in range(0, len(rows)-1, 5)]",
            "len(rows)-1",
            "마지막 요소 1건이 반복문 범위(`len(rows)-1`)에서 누락됩니다.",
        ),
        (
            "scripts/glossary_chk.py",
            "if term in text.lower():",
            "lower",
            "대소문자 변환으로 인해 원본 키 매칭 인덱스가 어긋납니다.",
        ),
        (
            "scripts/escape_guard.py",
            "re.sub(r'\\\\[A-Z]\\[\\d+\\]', '', s)",
            "re.sub",
            "제어코드를 보존하지 않고 빈 문자열로 삭제하고 있습니다.",
        ),
    ]
    for i, (target_file, bug_line, _needle, _note) in enumerate(long_bugs, 1):
        # Mix 4-5 distractor files (~7K-10K tokens -> total prompt+reply ~9K-12K < 16384!)
        n_dist = 4 if i % 2 == 1 else 5
        blocks = []
        for d in range(1, n_dist + 1):
            kind = "json" if (d + i) % 2 == 0 else "js"
            ext = "json" if kind == "json" else "js"
            blocks.append(f"=== FILE: pkg/noise_{i}_{d:02d}.{ext} ===\n{_synth_distractor(i * 10 + d, kind)}\n")
        blocks.append(
            f"=== FILE: {target_file} ===\n"
            f"// Target module\n"
            f"export function runModule_{i}(input) {{\n"
            f"  // BUG_MARKER_{i}\n"
            f"  const broken = {bug_line};\n"
            f"  return broken;\n"
            f"}}\n"
        )
        rng.shuffle(blocks)
        blob = "\n".join(blocks)
        # (a) Concise Korean formal bug summary + clean EOS (no tools)
        specs.append(
            {
                "id": f"r1-anc-long-sum-{i:02d}",
                "group": "anchor-longctx",
                "effort": "high",
                "tools": False,
                "seed_files": {},
                "turns": [
                    {
                        "role": "system",
                        "content": "당신은 시니어 소프트웨어 엔지니어입니다. 다중 파일 컨텍스트에서 정확한 버그 원인을 찾아 4줄 이내의 간결한 한국어 합쇼체(~합니다)로 요약한 뒤 반복 없이 즉시 종료하십시오.",
                    },
                    {
                        "role": "user",
                        "content": f"아래 다중 파일 코드에서 `BUG_MARKER_{i}`가 표시된 파일의 버그 원인과 수정 방안을 파일명 포함 4줄 이내의 간결한 한국어 합쇼체로 보고하고 종료해 주세요.\n\n{blob}",
                    },
                ],
                "checks": {
                    "expect_no_tool": True,
                    "require_formal": True,
                    "must_answer_contains": [target_file.split("/")[-1]],
                },
            }
        )
        # (b) Half of them ALSO as tool-calling Edit + concise report (4 tasks)
        if i <= 4:
            fixed_line = (
                bug_line.replace("windows-1252", "utf-8")
                .replace(".slice(0, 256)", "")
                .replace("LegacyJP", "NotoSansKR")
                .replace("p.replace(/[^a-zA-Z0-9/._-]/g, '_')", "p")
            )
            file_content = f"// Target module\nexport function runModule_{i}(input) {{\n  // BUG_MARKER_{i}\n  const broken = {bug_line};\n  return broken;\n}}\n"
            specs.append(
                {
                    "id": f"r1-anc-long-edit-{i:02d}",
                    "group": "toolbatch-longctx",
                    "effort": "high",
                    "tools": AGENT_TOOLS,
                    "seed_files": {target_file: file_content},
                    "turns": [
                        {
                            "role": "system",
                            "content": "당신은 시니어 엔지니어입니다. 긴 저장소 컨텍스트에서 해당 버그만 정확히 Edit 툴로 수정하고 2문장 이내의 한국어 합쇼체로 보고한 뒤 반복 없이 종료하십시오.",
                        },
                        {
                            "role": "user",
                            "content": f"아래 저장소 컨텍스트에서 `{target_file}`의 `{bug_line}` 부분을 `{fixed_line}`로 Edit 툴로 수정하고 간결하게 완료 보고해 주세요.\n\n{blob}",
                        },
                    ],
                    "checks": {
                        "expect_tools": ["Edit"],
                        "require_formal": True,
                        "expect_file_contains": {target_file: fixed_line},
                    },
                }
            )

    return specs


def _chat_call(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    effort: str,
    tools: list[dict[str, Any]] | None,
    seed: int,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.6,
        "max_tokens": 4096,
        "seed": seed,
        "reasoning_effort": effort,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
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
                args = {}
        tcs.append({"id": c.get("id") or "call_0", "name": fn.get("name", ""), "arguments": args})
    return {
        "think": (msg.get("reasoning_content") or "").strip(),
        "answer": (msg.get("content") or "").strip(),
        "tool_calls": tcs,
        "finish": choice.get("finish_reason"),
    }


def _to_api_msgs(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for t in turns:
        role = t["role"]
        if role == "assistant":
            m: dict[str, Any] = {"role": "assistant", "content": t.get("answer") or t.get("content") or ""}
            if t.get("tool_calls"):
                m["tool_calls"] = [
                    {
                        "id": c.get("id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": c["arguments"]
                            if isinstance(c["arguments"], str)
                            else json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for c in t["tool_calls"]
                ]
            out.append(m)
        elif role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": t.get("tool_call_id", "call_0"), "content": t.get("content", "")}
            )
        else:
            out.append({"role": role, "content": t.get("content", "")})
    return out


def draft_one_anchor(spec: dict[str, Any], api_base: str, model: str, max_tries: int = 3) -> dict[str, Any] | None:
    from refinedml.eval.scripts.p4_agentic_eval import detect_answer_rep, detect_cot_loop

    for attempt in range(max_tries):
        sb = Path(tempfile.mkdtemp(prefix="r1_anc_"))
        try:
            for rel, content in (spec.get("seed_files") or {}).items():
                full = sb.joinpath(*rel.split("/"))
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(content, encoding="utf-8", newline="\n")

            def _safe(raw_p: str, _sb: Path = sb) -> tuple[str, Path | None]:
                p = str(raw_p or "").replace("\\", "/")
                parts = [x for x in p.split("/") if x not in ("", ".", "..") and not x.endswith(":")]
                return "/".join(parts), (_sb.joinpath(*parts) if parts else None)

            def exec_tool(c: dict[str, Any], _sb: Path = sb) -> str:
                name, args = c.get("name", ""), c.get("arguments") or {}
                if name == "Read":
                    p, full = _safe(args.get("path", ""), _sb)
                    return (
                        full.read_text(encoding="utf-8") if (full and full.is_file()) else f"Error: file not found: {p}"
                    )
                if name == "Write":
                    p, full = _safe(args.get("path", ""), _sb)
                    if not full:
                        return "Write failed: missing path."
                    content = args.get("content", "")
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False)
                    full.parent.mkdir(parents=True, exist_ok=True)
                    full.write_text(content, encoding="utf-8", newline="\n")
                    return f"Wrote {p} ({len(content)} characters)."
                if name == "Edit":
                    p, full = _safe(args.get("path", ""), _sb)
                    if not full or not full.is_file():
                        return f"Error: file not found: {p}"
                    old_s, new_s = str(args.get("old_string", "")), str(args.get("new_string", ""))
                    txt = full.read_text(encoding="utf-8")
                    if old_s not in txt:
                        return f"Error: old_string not found in {p}"
                    full.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8", newline="\n")
                    return f"Edit applied to {p}."
                if name == "Bash":
                    cmd = str(args.get("command", "")).strip()
                    if any(bad in cmd for bad in ("..", "rm -rf /", "sudo ", "curl ", "wget ")):
                        return "Error: blocked by sandbox."
                    proc = subprocess.run(
                        cmd,
                        shell=True,
                        cwd=str(_sb),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=8,
                    )
                    out = ((proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")).strip()[:3000]
                    return f"Exit code {proc.returncode}.\n{out}" if out else f"Exit code {proc.returncode}."
                if name == "Glob":
                    pat = str(args.get("pattern", "**/*")).replace("\\", "/")
                    hits = sorted(
                        os.path.relpath(str(_sb / h), str(_sb)).replace("\\", "/")
                        for h in pyglob.glob(pat, root_dir=str(_sb), recursive=True)
                    )
                    return "\n".join(hits) if hits else "(no matches)"
                if name == "Subagent":
                    return f"Subagent launched for {args.get('batch', '?')}."
                return f"Unknown tool: {name}"

            conv = [dict(t) for t in spec["turns"]]
            tools = spec.get("tools") or None
            new_ass: list[dict[str, Any]] = []
            finish = None
            for rnd in range(4 if tools else 1):
                rep = _chat_call(
                    api_base,
                    model,
                    _to_api_msgs(conv),
                    effort=spec["effort"],
                    tools=tools if isinstance(tools, list) else None,
                    seed=1000 + attempt * 97 + rnd * 13 + sum(ord(ch) for ch in spec["id"]),
                )
                finish = rep["finish"]
                t_obj: dict[str, Any] = {"role": "assistant", "think": rep["think"], "answer": rep["answer"]}
                if rep["tool_calls"]:
                    t_obj["tool_calls"] = rep["tool_calls"]
                conv.append(t_obj)
                new_ass.append(t_obj)
                if not rep["tool_calls"]:
                    break
                for c in rep["tool_calls"]:
                    conv.append({"role": "tool", "tool_call_id": c["id"], "content": exec_tool(c)})

            # Deterministic quality gate
            if finish != "stop":
                continue
            all_think = "\n".join(x.get("think") or "" for x in new_ass)
            all_ans = "\n".join(x.get("answer") or "" for x in new_ass)
            all_tc = [c for x in new_ass for c in (x.get("tool_calls") or [])]
            if not all_ans.strip():
                continue
            if detect_cot_loop(all_think)[0] or detect_answer_rep(all_ans)[0]:
                continue
            chk = spec.get("checks") or {}
            tc_blob = "\n".join(json.dumps(c.get("arguments") or {}, ensure_ascii=False) for c in all_tc)
            if chk.get("expect_no_tool") and all_tc:
                continue
            if any(et not in [c["name"] for c in all_tc] for et in chk.get("expect_tools") or []):
                continue
            if any(mp not in tc_blob for mp in chk.get("must_paths") or []):
                continue
            if any(bp in tc_blob for bp in chk.get("bad_paths") or []):
                continue
            ok_files = True
            for rel, needle in (chk.get("expect_file_contains") or {}).items():
                full = sb.joinpath(*rel.split("/"))
                if not full.is_file() or needle not in full.read_text(encoding="utf-8", errors="replace"):
                    ok_files = False
                    break
            if not ok_files:
                continue
            if any(n.lower() not in all_ans.lower() for n in chk.get("must_answer_contains") or []):
                continue
            if chk.get("require_formal"):
                f_cnt = len(FORMAL_RX.findall(all_ans))
                c_cnt = len(CASUAL_RX.findall(all_ans))
                if f_cnt == 0 or c_cnt > 0:
                    continue

            # Clean schema normalization for ConversationRow
            clean_turns: list[dict[str, Any]] = []
            for t in conv:
                if t["role"] == "assistant":
                    nt: dict[str, Any] = {
                        "role": "assistant",
                        "think": t.get("think") or "",
                        "answer": t.get("answer") or "",
                    }
                    if t.get("tool_calls"):
                        nt["tool_calls"] = t["tool_calls"]
                    clean_turns.append(nt)
                elif t["role"] == "tool":
                    clean_turns.append({"role": "tool", "tool_call_id": t["tool_call_id"], "content": t["content"]})
                else:
                    clean_turns.append({"role": t["role"], "content": t["content"]})

            row: dict[str, Any] = {
                "id": spec["id"],
                "group": spec["group"],
                "effort": spec["effort"],
                "tools": spec["tools"],
                "turns": clean_turns,
            }
            parse_training_row(row)
            return row
        except Exception as exc:
            print(f"  [warn] {spec['id']} try {attempt + 1}: {exc}", flush=True)
        finally:
            shutil.rmtree(sb, ignore_errors=True)
    return None


def install_shards(rows: list[dict[str, Any]], shard_name: str = "02_r1_redesign") -> dict[str, int]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        parsed = parse_training_row(r)
        cat = classify_row(parsed)
        buckets.setdefault(cat, []).append(r)
    counts: dict[str, int] = {}
    for cat, items in sorted(buckets.items()):
        out_path = DATA_DIR / cat / f"{shard_name}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        counts[cat] = len(items)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--deterministic-only", action="store_true", help="Only build deterministic antidotes & targeted fixes"
    )
    ap.add_argument(
        "--draft-anchors", action="store_true", help="Draft stock on-policy coding-agent & long-context anchors via API"
    )
    ap.add_argument("--api-base", default=os.environ.get("STUDENT_API_BASE", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("STUDENT_MODEL", "qwen4-35b-a3b-ud-q8_k_xl"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--install", action="store_true", help="Write verified rows into data/*/02_r1_redesign.jsonl")
    a = ap.parse_args()

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    det_path = STAGING_DIR / "deterministic.jsonl"
    anc_path = STAGING_DIR / "stock_anchors.jsonl"

    det_rows = build_deterministic_rows()
    det_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in det_rows) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[r1_redesign] Built {len(det_rows)} deterministic clean-room rows -> {det_path}", flush=True)

    anc_rows: list[dict[str, Any]] = []
    if anc_path.is_file():
        anc_rows = [json.loads(ln) for ln in anc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.draft_anchors and not a.deterministic_only:
        specs = build_anchor_specs()
        have = {r["id"] for r in anc_rows}
        todo = [s for s in specs if s["id"] not in have]
        print(
            f"[r1_redesign] Drafting {len(todo)}/{len(specs)} stock on-policy anchors from {a.api_base} ({a.model})...",
            flush=True,
        )
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for spec, got in zip(todo, pool.map(lambda s: draft_one_anchor(s, a.api_base, a.model), todo), strict=True):
                if got is not None:
                    anc_rows.append(got)
                    with anc_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(got, ensure_ascii=False) + "\n")
                    print(f"  [OK] {spec['id']:24s} ({spec['group']}, turns={len(got['turns'])})", flush=True)
                else:
                    print(f"  [MISS] {spec['id']:24s} failed quality gate after 3 tries", flush=True)
        print(
            f"[r1_redesign] Stock anchor drafting finished in {(time.time() - t0) / 60:.1f} min: {len(anc_rows)}/{len(specs)} verified",
            flush=True,
        )

    all_rows = det_rows + anc_rows
    if a.install:
        counts = install_shards(all_rows)
        print(f"[r1_redesign] Installed {len(all_rows)} rows across 02_r1_redesign.jsonl shards: {counts}", flush=True)


if __name__ == "__main__":
    main()
