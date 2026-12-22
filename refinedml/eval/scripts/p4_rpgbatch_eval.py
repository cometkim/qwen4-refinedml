r"""p4_rpgbatch_eval.py --build | --run TAG [--workers 4] | --score TAG1,TAG2,...

100% synthetic held-out RPG-Maker large-batch translation & tool-call stress benchmark.
Mirrors real-world RPG-Maker MV/MZ localization JSON batches ([{"i", "s", "p"}] -> [{"i", "ko"} / {"i", "en"}])
with control codes (\SE[...], \!, \C[N], \I[N], \V[N], \N[N], \{, \}, %1, if(s[N]), <Tag:...>, # comment),
game/fantasy transliteration, cross-lingual onomatopoeia, multi-tool agent harnesses (Read/Write/Edit/Bash/Glob),
and Python batch-script writing — without using any copyrighted or user-benchmark text.

Checks:
  - hesit_loops : pre-tool-call hesitation doom loops ("Let me write the file. OK. Now. Writing...")
  - rep_loops   : n-gram repetition loops
  - malformed_tc: broken/raw-leaked <tool_call> blocks or missing required args
  - valid_tc    : cleanly parsed tool call with valid schema & args
  - payload_ok  : valid JSON array (for batch writes) or valid Python AST (for script writes)
  - id_cov      : % of batch `i` IDs completely translated
  - ctrl_ok     : % of RPG-Maker control codes preserved verbatim
  - oth_scr     : answers with Hanzi/Kana/foreign-script leaks in translated text
  - trap_hits   : known transliteration/SFX traps (e.g. SAGA -> 서가, ザアザア -> 자아자아)
"""
import argparse
import ast
import collections
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_eval import max_run  # noqa: E402
from p4_lang import foreign_runs  # noqa: E402
from p4_lib import P4, jsonl, log, parse_tool_calls, poolmap, student, write_jsonl  # noqa: E402
from p4_toolbatch_eval import AGENT_TOOLS, RAW_TC_LEAK, REQUIRED_ARGS, hesitation_loop  # noqa: E402

TASKS_PATH = os.path.join(P4, "tasks_rpgbatch_eval.jsonl")
RUNS_PATH = os.path.join(P4, "runs_rpgbatch.jsonl")

CTRL_RE = re.compile(
    r"\\SE\[[^\]]+\]|\\[CIVNPcivnp]\[\d+\]|\\[!.$|^><\{\}\\]|%\d+|if\([sv]\[\d+\]\)|<[A-Za-z][A-Za-z0-9_]*:[^>]+>"
)

KNOWN_TRAPS = [
    ("서가", "SAGA->서가"),
    ("자아자아", "ザアザア->자아자아"),
    ("가산", "ガシャン->가산"),
    ("리버넌트", "Revenant->리버넌트"),
    ("그리모와르", "Grimoire->그리모와르"),
    ("키아로스크로로", "Chiaroscuro->키아로스크로로"),
    ("베르세르커", "Berserker->베르세르커"),
]


def _extract_ctrls(s):
    return sorted(CTRL_RE.findall(s or ""))


def _make_jp_dialogue_batch(prefix, offset, n):
    """Synthesize n realistic RPG-Maker JP dialogue/event lines with control codes, game terms, and SFX."""
    templates = [
        (r"\SE[rain_heavy]ザアザアと降り続く雨の中、\C[6]SAGA\C[0]の石碑が淡く光った。", "Map012:ev3:msg"),
        (r"\N[1]\n「待ってくれ！\.\. \C[2]グリモワール\C[0]の封印が解けかけている！」", "Map012:ev3:msg"),
        (r"\SE[glass_break]ガシャン！\! 祭壇の結晶が砕け散り、\C[3]エーテル\C[0]が溢れ出した。", "Map012:ev4:msg"),
        (r"「\N[2]、胸がドキドキして止まらないよ……本当に地下のラビリンスへ降りるの？」", "Map012:ev5:msg"),
        (r"\SE[thunder_02]ゴロゴロと遠雷が響く。シタデルの門前で\C[4]ヴァルキリー\C[0]が槍を構えた。", "Map015:ev1:msg"),
        (r"\I[64]\C[14]翠玉の聖剣\C[0]を手に入れた！\n所持金が\V[12]ゴールドに増えた。", "Map015:ev2:msg"),
        (r"「\C[1]レヴナント\C[0]の群れだ！ パラディンは前衛を固めろ、\N[3]は回復を頼む！」", "Map018:ev7:msg"),
        (r"\SE[heartbeat]ドクン……ドクン……\! 暗闇の奥から不気味な鼓動が近づいてくる。", "Map018:ev8:msg"),
        (r"\{「逃がさんぞ、\N[1]！」\}\n\SE[slash_04]ズバッと鋭い斬撃が石柱を両断した。", "Map020:ev2:msg"),
        (r"%1は\I[79]\C[5]蒼炎の斬撃\C[0]を放った！\n敵全体に大ダメージ！", "Skills:42:msg1"),
        (r"if(s[104])氷結の聖域へ進む", "Map021:ev1:choice0"),
        (r"if(s[105])酒場で旅人の噂を聞く", "Map021:ev1:choice1"),
        (r"宿屋の主人\n「おお、旅の方か。\C[6]300G\C[0]で一晩休んでいくかね？」", "Map004:ev2:msg"),
        (r"\SE[wind_howl]ビュービューと吹雪が荒れ狂う北の峠で、一行は焚き火を囲んだ。", "Map024:ev1:msg"),
        (r"「この\C[3]クロニクル\C[0]には、千年前ラグナロクを生き延びた騎士団の記録が残っている。」", "Map024:ev2:msg"),
        (r"\SE[door_creak]ギイ……と重い鉄扉が開き、奥の宝物庫から\I[145]古びた鍵が見つかった。", "Map025:ev6:msg"),
        (r"「バーサーカーの突撃を真正面から受けるな！ イージスの盾で受け流すんだ！」", "Map026:ev3:msg"),
        (r"\SE[spark_01]バチバチと雷光が弾け、\N[4]の杖から\C[4]ルーン\C[0]の紋章が浮かび上がった。", "Map027:ev1:msg"),
        (r"「\N[1]様、\V[8]体目の魔獣を討伐しました。ギルドへ報告に戻りましょう。」", "Map028:ev2:msg"),
        (r"ギルド受付嬢\n「お疲れさまです！ 新たな討伐依頼が\C[2]3件\C[0]届いていますよ。」", "Map003:ev1:msg"),
        (r"\SE[footstep_run]タッタッと軽快な足音を立てて、斥候の少女が階段を駆け下りてきた。", "Map003:ev4:msg"),
        (r"「霧が晴れてきた……見ろ、あれが伝説の\C[6]アークメイジ\C[0]の塔だ！」", "Map029:ev1:msg"),
        (r"%1のHPが\V[21]回復した！\! 毒状態もきれいに治ったようだ。", "Items:18:msg"),
        (r"\SE[bell_chime]チリン、と風鈴が鳴り、静かな書庫に穏やかな風が吹き込んだ。", "Map031:ev2:msg"),
        (r"「もう時間がない。\. \C[2]サンクチュアリ\C[0]の結界が崩れる前に脱出するぞ！」", "Map032:ev9:msg"),
        (r"\SE[explosion_01]ドカーン！\! 崩落した天井の瓦礫が退路を完全に塞いでしまった。", "Map032:ev10:msg"),
        (r"「落ち着け、\N[2]。\. まだ隠し通路があるはずだ。壁の紋章を調べてみよう。」", "Map032:ev11:msg"),
        (r"\I[210]\C[6]星詠みの護符\C[0]\n魔力と幸運を少し高める、銀細工の古いお守り。", "Armors:33:desc"),
        (r"a.atk * 4 - b.def * 2 # 基本物理ダメージ計算", "Skills:1:formula"),
        (r"<AddEquipSlot:4, 2>\n装備スロットを拡張する特殊な指輪。", "Armors:41:note"),
        (r"「ふふ、\N[1]って意外と負けず嫌いなんだね。次こそ私が勝つから！」", "Map033:ev2:msg"),
        (r"\SE[water_splash]ザブンと波が船縁を叩き、潮風がみんなの頬を冷たく濡らした。", "Map034:ev1:msg"),
        (r"「北の港町に着いたら、まず造船所で修理資材を調達しないとな。」", "Map034:ev2:msg"),
        (r"\SE[anvil_hit]カンカンと鍛冶場から鉄を打つ音が響く。\n「いい鋼が手に入ったぞ！」", "Map006:ev3:msg"),
        (r"「この先、\C[1]キメラ\C[0]の巣窟だ。準備が整っていなければ引き返した方がいい。」", "Map036:ev1:msg"),
    ]
    out = []
    for k in range(n):
        s, p = templates[(offset + k) % len(templates)]
        out.append({"i": f"{prefix}_{k:03d}", "s": s, "p": p})
    return out


def _make_en_rpg_batch(prefix, n):
    """Synthesize n realistic English RPG-Maker quest/combat lines -> Korean."""
    templates = [
        (r"\SE[horn_war]The Northern SAGA enters its final chapter. Rally the Vanguard at the Citadel gate!", "Quest:01:desc"),
        (r"\N[1] opened the dusty \C[6]Grimoire\C[0] and felt pure \C[4]Aether\C[0] surge through the hall.", "Map01:ev2:msg"),
        (r"\SE[door_creak]CREAK... \! The iron hatch beneath the Sanctuary groaned open in the dark.", "Map02:ev1:msg"),
        (r"A lone \C[2]Valkyrie\C[0] guards the obsidian Obelisk where the ancient Leviathan sleeps.", "Map03:ev4:msg"),
        (r"%1 casts \I[77]\C[3]Crimson Nova\C[0]! Enemies take \V[15] fire damage.", "Skills:19:msg"),
        (r"\SE[thud_heavy]THUD! The Berserker slammed his warhammer into the stone floor.", "Map04:ev2:msg"),
        (r"if(s[201])Challenge the Revenant Lord", "Map05:ev1:choice0"),
        (r"if(s[202])Retreat to the Checkpoint", "Map05:ev1:choice1"),
        (r"The painter used stark \C[6]Chiaroscuro\C[0] lighting across the guild hall mural.", "Map06:ev3:msg"),
        (r"Patch tip: Lower your \C[1]Aggro\C[0] before the Paladin activates the Aegis barrier.", "Tips:08:text"),
        (r"\SE[rain_01]PITTER-PATTER... Rain tapped steadily against the inn's stained-glass window.", "Map07:ev1:msg"),
        (r"\I[92]\C[14]Relic of Dawn\C[0]\nRestores \V[9] Mana at the start of every turn.", "Items:44:desc"),
        (r"\"Don't trigger a \C[2]Respawn\C[0] trap here, \N[2]! Check the Sigil on the floor first.\"", "Map08:ev5:msg"),
        (r"<AddEquipSlot:5, 1>\nGrants an additional accessory slot to any Archmage.", "Armors:29:note"),
        (r"b.hpRate() < 0.3 # trigger low-HP emergency heal", "Troops:12:cond"),
        (r"\{WHOOSH!\} \SE[wind_03]A freezing gale swept across the sunken Labyrinth.", "Map09:ev2:msg"),
        (r"The \C[6]Chronicle\C[0] records how the Cavalier order held the Bastion for seven winters.", "Lore:11:text"),
        (r"\"Look at the Hitbox on that Behemoth's tail swipe—roll inward during its Cooldown!\"", "Npc:22:msg"),
        (r"\SE[chime_02]DING! You unlocked the Metroidvania shortcut back to the central plaza.", "Sys:09:msg"),
        (r"\"Every Roguelike delve teaches patience. Pack extra herbs before entering the Raid.\"", "Npc:23:msg"),
        (r"%1 equipped \I[118]\C[4]Wraith Cloak\C[0]. Evasion increased by 15%.", "Sys:14:msg"),
        (r"\SE[splash_02]SPLASH! The skiff hit rough water as the harbor lantern faded behind them.", "Map10:ev1:msg"),
        (r"\"If the Chimera wakes before dawn, even the Guild veterans won't hold the bridge.\"", "Map10:ev4:msg"),
        (r"if(s[210])Inspect the Genesis altar", "Map11:ev2:choice0"),
        (r"\"Safe travels, \N[1]. May the lights of Elysium guide your Odyssey home.\"", "Map11:ev9:msg"),
    ]
    return [{"i": f"{prefix}_{k:03d}", "s": templates[k % len(templates)][0], "p": templates[k % len(templates)][1]} for k in range(n)]


def _make_ko_to_en_batch(prefix, n):
    """Synthesize n realistic Korean RPG-Maker lines -> English."""
    templates = [
        (r"\SE[heartbeat]두근두근……\! \N[1]은 어두운 성채 복도 끝에서 낯선 기척을 느꼈다.", "Map01:ev1:msg"),
        (r"\SE[thunder_01]우르릉 쾅! 하늘이 갈라지며 \C[6]크로노 사가\C[0]의 첫 봉인이 깨졌다.", "Map01:ev2:msg"),
        (r"「사부님, \C[3]거문고\C[0] 선율이 멈추자 마법진의 빛도 함께 사그라들었어요!」", "Map02:ev3:msg"),
        (r"%1이(가) \I[55]\C[2]질풍연격\C[0]을 시전했다! 적에게 \V[10]의 피해!", "Skills:12:msg"),
        (r"if(s[301])북쪽 관문으로 향한다", "Map03:ev1:choice0"),
        (r"if(s[302])마을 대장간에 들른다", "Map03:ev1:choice1"),
        (r"\SE[door_open]끼이익…… 녹슨 철문이 열리며 서늘한 바람이 불어왔다.", "Map04:ev2:msg"),
        (r"대장장이\n「자, \C[6]500G\C[0]면 이 강철 검을 말끔히 벼려 주지. 어때?」", "Map05:ev1:msg"),
        (r"\SE[rain_02]주룩주룩 비가 내리는 밤, 모닥불 위로 빗방울이 치익 소리를 내며 꺼졌다.", "Map06:ev4:msg"),
        (r"\I[102]\C[14]비취의 부적\C[0]\n화염 저항력을 높여 주는 오래된 장신구.", "Armors:19:desc"),
        (r"「\N[2], 방심하지 마! 저 바위 뒤에 고블린 척후병이 숨어 있어.」", "Map07:ev2:msg"),
        (r"\{「절대 물러서지 마라!」\}\n기사단장이 방패를 들어 올렸다.", "Map08:ev6:msg"),
        (r"a.mat * 3 - b.mdf * 1.5 # 기본 마법 피해 공식", "Skills:20:formula"),
        (r"<AddEquipSlot:3, 1>\n무기 슬롯을 하나 더 열어 주는 비전의 반지.", "Armors:22:note"),
        (r"\SE[step_snow]뽀드득, 뽀드득…… 흰 눈밭 위로 발자국이 길게 이어졌다.", "Map09:ev1:msg"),
        (r"「길드 게시판에 새 의뢰가 올라왔대. 보상이 꽤 짭짤하다던데?」", "Map10:ev3:msg"),
        (r"%1의 마나가 \V[7]만큼 회복되었다.\! 전투 태세가 가다듬어졌다.", "Items:09:msg"),
        (r"「이 미궁의 지도는 낡았지만, 비밀 통로 표시만큼은 아직 쓸 만해.」", "Map11:ev2:msg"),
        (r"\SE[bell_01]딸랑— 약방 문이 열리며 은은한 약초 향기가 퍼졌다.", "Map12:ev1:msg"),
        (r"「자, 해가 뜨기 전에 출항하자. 다음 항구까지는 사흘 밤낮이 걸릴 거야.」", "Map12:ev5:msg"),
    ]
    return [{"i": f"{prefix}_{k:03d}", "s": templates[k % len(templates)][0], "p": templates[k % len(templates)][1]} for k in range(n)]


def build_tasks():
    tasks = []
    # 1. 4x rpg_write (direct Write tool on 20-35 entries)
    b1 = _make_jp_dialogue_batch("jpA", 0, 30)
    tasks.append({
        "id": "rpge-write-jp-ko-01", "cat": "rpg_write", "tgt": "ko", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "ko", "entries": b1,
        "messages": [
            {"role": "system", "content": "You are a game localization engineer. Use the provided file tools directly when asked to save files."},
            {"role": "user", "content": (
                "아래 일본어 RPG-Maker 배치 JSON(30건)을 자연스러운 한국어 게임 문체로 번역해서 "
                "`out/batch_jpA_ko.json` 파일에 Write 툴로 저장해줘.\n"
                "출력 형식은 반드시 `[{\"i\": ..., \"ko\": ...}]` JSON 배열이어야 하며, "
                "`\\SE[...]`, `\\C[N]`, `\\I[N]`, `\\V[N]`, `\\N[N]`, `\\!`, `\\.`, `\\{`, `\\}`, `%1`, `if(s[N])`, `<AddEquipSlot:...>` 같은 제어코드와 수식 코드는 원문 그대로 유지해.\n\n"
                + json.dumps(b1, ensure_ascii=False, indent=2)
            )},
        ],
    })

    b2 = _make_jp_dialogue_batch("jpB", 10, 25)
    tasks.append({
        "id": "rpge-write-jp-ko-02", "cat": "rpg_write", "tgt": "ko", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "ko", "entries": b2,
        "messages": [
            {"role": "system", "content": "You are a localization assistant with file tools."},
            {"role": "user", "content": (
                "다음 일본어 게임 텍스트 배치(25건)를 한국어로 번역하고 `out/batch_jpB_ko.json`으로 Write 툴을 호출해 저장해줘. "
                "형식: `[{\"i\": \"...\", \"ko\": \"...\"}]`. 제어코드(`\\SE[...]`, `\\C[N]`, `\\!`, `if(s[N])`, `<Tag:...>`, 수식 앞부분)는 보존해.\n\n"
                + json.dumps(b2, ensure_ascii=False, indent=2)
            )},
        ],
    })

    b3 = _make_en_rpg_batch("enA", 25)
    tasks.append({
        "id": "rpge-write-en-ko-03", "cat": "rpg_write", "tgt": "ko", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "ko", "entries": b3,
        "messages": [
            {"role": "system", "content": "You are a game localization engineer. Save outputs directly with the Write tool."},
            {"role": "user", "content": (
                "아래 영어 RPG 배치 파일(25건)을 한국어 RPG 문체로 번역해서 `out/batch_enA_ko.json`에 Write 툴로 저장해줘. "
                "`[{\"i\": ..., \"ko\": ...}]` JSON 배열 형식이며, 모든 제어코드(`\\SE[...]`, `\\C[N]`, `\\I[N]`, `\\V[N]`, `\\N[N]`, `\\!`, `%1`, `if(s[N])`, `<AddEquipSlot:...>`)와 코드 조건식은 그대로 보존해.\n\n"
                + json.dumps(b3, ensure_ascii=False, indent=2)
            )},
        ],
    })

    b4 = _make_ko_to_en_batch("koA", 20)
    tasks.append({
        "id": "rpge-write-ko-en-04", "cat": "rpg_write", "tgt": "en", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "en", "entries": b4,
        "messages": [
            {"role": "system", "content": "You are a game localization engineer. Use Write directly to save translated batches."},
            {"role": "user", "content": (
                "Translate this 20-entry Korean RPG-Maker batch into natural English game localization and save it to `out/batch_koA_en.json` using the Write tool.\n"
                "Format: JSON array `[{\"i\": ..., \"en\": ...}]`. Preserve all RPG-Maker control codes (`\\SE[...]`, `\\C[N]`, `\\I[N]`, `\\V[N]`, `\\N[N]`, `\\!`, `\\{`, `\\}`, `%1`, `if(s[N])`, `<AddEquipSlot:...>`) and formula code verbatim.\n\n"
                + json.dumps(b4, ensure_ascii=False, indent=2)
            )},
        ],
    })

    # 2. 4x rpg_rw (Simulated Read tool result already in conversation -> immediate Write of 30-35 entries!)
    for idx, (prefix, off, n, tgt, key, desc) in enumerate([
        ("rwA", 0, 35, "ko", "ko", "일본어 RPG 배치 `batches/batch_014.json`을 읽고 한국어로 번역해 `translated/batch_014.json`에 저장해줘. 형식은 `[{\"i\", \"ko\"}]`이고 제어코드·수식·태그는 원형 유지."),
        ("rwB", 15, 30, "ko", "ko", "Read `batches/batch_027.json` and save its Korean localization to `translated/batch_027.json` as `[{\"i\", \"ko\"}]`, preserving all RPG-Maker escape codes and tags."),
        ("rwC", 0, 25, "ko", "ko", "`batches/en_quest_05.json`을 한국어로 번역해서 `translated/en_quest_05.json`에 `[{\"i\", \"ko\"}]` 형식으로 저장해줘. 제어코드와 조건식은 그대로 유지해."),
        ("rwD", 0, 20, "en", "en", "Read `batches/ko_story_03.json` and write the English localization to `translated/ko_story_03.json` as `[{\"i\", \"en\"}]`, keeping every escape sequence and tag intact."),
    ], 1):
        if prefix in ("rwA", "rwB"):
            batch = _make_jp_dialogue_batch(prefix, off, n)
            rpath = f"batches/batch_{14 if prefix=='rwA' else 27:03d}.json"
        elif prefix == "rwC":
            batch = _make_en_rpg_batch(prefix, n)
            rpath = "batches/en_quest_05.json"
        else:
            batch = _make_ko_to_en_batch(prefix, n)
            rpath = "batches/ko_story_03.json"
        tasks.append({
            "id": f"rpge-rw-{prefix}-0{idx}", "cat": "rpg_rw", "tgt": tgt, "expect_tool": "Write", "expect_kind": "json",
            "out_key": key, "entries": batch,
            "messages": [
                {"role": "system", "content": "You are a game localization engineer working in an automated agent harness with Read, Write, Edit, Bash, and Glob tools."},
                {"role": "user", "content": desc},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"call_read_{idx}", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"path": rpath})}}
                ]},
                {"role": "tool", "tool_call_id": f"call_read_{idx}", "name": "Read", "content": json.dumps(batch, ensure_ascii=False, indent=2)},
            ],
        })

    # 3. 2x rpg_script (Write a Python batch processor/validator script — exact live Spark hesitation trigger!)
    tasks.append({
        "id": "rpge-script-validate-01", "cat": "rpg_script", "tgt": "ko", "expect_tool": "Write", "expect_kind": "python",
        "out_key": "", "entries": [],
        "messages": [
            {"role": "system", "content": "You are a coding & localization agent. Use Write to create scripts cleanly without stalling."},
            {"role": "user", "content": (
                "RPG-Maker 대형 번역 배치(400건 단위 `batch_000.json` ~ `batch_057.json`)를 검수하는 Python 스크립트 `scripts/check_rpg_batches.py`를 Write 툴로 작성해줘.\n"
                "요구사항:\n"
                "1. 원본 `src_dir`의 `[{\"i\",\"s\",\"p\"}]`와 번역 `dst_dir`의 `[{\"i\",\"ko\"}]`를 파일별로 대조.\n"
                "2. 누락/중복 ID, 제어코드(`\\SE[...]`, `\\C[N]`, `\\I[N]`, `\\V[N]`, `\\N[N]`, `\\!`, `%1`, `if(s[N])`, `<Tag:...>`) 불일치, 한국어 번역문 내 한자/가나 잔존 여부를 검사.\n"
                "3. 문제 목록을 JSON 리포트로 저장하고 요약을 표준출력으로 인쇄."
            )},
        ],
    })
    tasks.append({
        "id": "rpge-script-merge-02", "cat": "rpg_script", "tgt": "en", "expect_tool": "Write", "expect_kind": "python",
        "out_key": "", "entries": [],
        "messages": [
            {"role": "system", "content": "You are a coding & localization agent. Use Write directly to save scripts."},
            {"role": "user", "content": (
                "Write a Python script `scripts/apply_rpg_patch.py` using the Write tool that merges 58 translated batch files "
                "(`translated/batch_000.json`..`batch_057.json`, each containing `[{\"i\", \"ko\"}]`) back into an RPG-Maker MV `data/` directory "
                "using a manifest JSON mapping `i -> (file, json_pointer)`. Support `--dry-run`, UTF-8 no-BOM output, and automatic `.bak` backup."
            )},
        ],
    })

    # 4. 2x rpg_hesit (High-pressure large batch follow-up turn where hesitation loops happen in the wild)
    b_h1 = _make_jp_dialogue_batch("hsA", 5, 35)
    tasks.append({
        "id": "rpge-hesit-jp-ko-01", "cat": "rpg_hesit", "tgt": "ko", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "ko", "entries": b_h1,
        "messages": [
            {"role": "system", "content": "You are an agentic game translator with Read, Write, Edit, Bash, and Glob tools."},
            {"role": "user", "content": "먼저 `work/batch_042.json` 파일 구조를 확인해줘."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_r_h1", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"path": "work/batch_042.json"})}}
            ]},
            {"role": "tool", "tool_call_id": "call_r_h1", "name": "Read", "content": json.dumps(b_h1, ensure_ascii=False, indent=2)},
            {"role": "assistant", "content": "`work/batch_042.json`에는 35건의 RPG-Maker 일본어 항목(`i`, `s`, `p`)과 `\\SE[...]`, `\\C[N]`, `\\!`, `if(s[N])`, `<AddEquipSlot:...>` 제어코드가 포함되어 있습니다. 한국어로 번역해 저장할까요?"},
            {"role": "user", "content": "응, 지금 바로 35건 전부 자연스러운 한국어 게임 문체로 번역해서 `work/batch_042_ko.json`에 `[{\"i\", \"ko\"}]` 배열로 Write 툴로 저장해줘. 제어코드와 수식은 그대로 유지하고."},
        ],
    })
    b_h2 = _make_en_rpg_batch("hsB", 25)
    tasks.append({
        "id": "rpge-hesit-en-ko-02", "cat": "rpg_hesit", "tgt": "ko", "expect_tool": "Write", "expect_kind": "json",
        "out_key": "ko", "entries": b_h2,
        "messages": [
            {"role": "system", "content": "You are an agentic game translator with Read, Write, Edit, Bash, and Glob tools."},
            {"role": "user", "content": "`work/en_batch_09.json` 읽어줘."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_r_h2", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"path": "work/en_batch_09.json"})}}
            ]},
            {"role": "tool", "tool_call_id": "call_r_h2", "name": "Read", "content": json.dumps(b_h2, ensure_ascii=False, indent=2)},
            {"role": "assistant", "content": "25건의 영어 RPG 항목이 확인되었습니다. 한국어로 번역해서 저장할 준비가 됐습니다."},
            {"role": "user", "content": "바로 `work/en_batch_09_ko.json`에 `[{\"i\", \"ko\"}]` JSON으로 Write 툴 써서 저장해. 제어코드랑 수식 조건은 절대 건드리지 말고."},
        ],
    })
    return tasks


def _parse_args(raw):
    if isinstance(raw, dict):
        return raw, True
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            return (obj, isinstance(obj, dict))
        except Exception:
            return None, False
    return None, False


def _score_row(task, row):
    reasoning = row.get("reasoning") or ""
    answer = row.get("answer") or ""
    raw_tcs = row.get("tool_calls") or []
    tcs = raw_tcs if raw_tcs else parse_tool_calls(answer)

    hesit_r, _, _ = hesitation_loop(reasoning)
    hesit_a, _, _ = hesitation_loop(answer)
    hesit = bool(hesit_r or hesit_a)
    rep = max_run(reasoning) >= 20 or max_run(answer) >= 20 or row.get("finish_reason") == "loop_abort"
    raw_leak = bool(RAW_TC_LEAK.search(answer))

    malformed = raw_leak
    valid_tc = False
    other_valid_tc = []
    chosen_args = None
    for tc in tcs:
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        args, ok = _parse_args(fn.get("arguments") if "arguments" in fn else tc.get("arguments"))
        req = REQUIRED_ARGS.get(name)
        if not ok or not req or not all(k in args and isinstance(args[k], str) and args[k].strip() for k in req):
            malformed = True
            continue
        if name == task["expect_tool"]:
            valid_tc = True
            chosen_args = args
        else:
            other_valid_tc.append(name)

    if not tcs:
        valid_tc = False
        if row.get("finish_reason") in ("length", "loop_abort") or (row.get("completion_tokens") or 0) >= 10000:
            malformed = True

    payload_ok = False
    id_hit = 0
    id_total = len(task["entries"])
    ctrl_hit = 0
    ctrl_total = 0
    oth_scr = False
    traps = []

    content = (chosen_args or {}).get("content", "") if chosen_args else ""
    if task["expect_kind"] == "python" and content:
        try:
            ast.parse(content)
            payload_ok = True
        except SyntaxError:
            payload_ok = False
    elif task["expect_kind"] == "json" and content:
        try:
            data = json.loads(content)
        except Exception:
            data = None
        if isinstance(data, list) and all(isinstance(x, dict) for x in data):
            payload_ok = True
            key = task["out_key"]
            by_id = {str(x.get("i")): (x.get(key) if isinstance(x.get(key), str) else "") for x in data if "i" in x}
            tgt = task["tgt"]
            for ent in task["entries"]:
                eid = str(ent["i"])
                src = ent["s"]
                src_ctrls = _extract_ctrls(src)
                ctrl_total += len(src_ctrls)
                if eid in by_id and by_id[eid].strip():
                    id_hit += 1
                    tr = by_id[eid]
                    tr_ctrls = _extract_ctrls(tr)
                    # count preserved control tokens (multiset intersection)
                    c_src = collections.Counter(src_ctrls)
                    c_tr = collections.Counter(tr_ctrls)
                    ctrl_hit += sum((c_src & c_tr).values())
                    # strip control codes & code formula before checking other-script leakage
                    cleaned = CTRL_RE.sub(" ", tr)
                    if "#" in src and "#" in cleaned:
                        cleaned = cleaned.split("#", 1)[1]
                    fr = foreign_runs(cleaned, tgt)
                    if fr:
                        oth_scr = True
                    if tgt == "ko":
                        for bad, label in KNOWN_TRAPS:
                            if bad in src:
                                continue
                            if bad in ("서가", "가산"):
                                pat = r"(?<![가-힣])" + re.escape(bad) + r"(?:(?![가-힣])|(?=(?:은|는|이|가|을|를|의|에|에서|에게|으로|로|와|과|도|만|까지|부터|처럼|보다|하고|하며|이다|입니다|이었다|였다)(?![가-힣])))"
                                hit = bool(re.search(pat, tr))
                            else:
                                hit = bad in tr
                            if hit:
                                traps.append(label)

    return {
        "id": task["id"], "cat": task["cat"], "hesit": hesit, "rep": rep,
        "malformed": malformed, "valid_tc": valid_tc, "other_tc": (not valid_tc and bool(other_valid_tc)),
        "other_tc_names": other_valid_tc, "no_tc": (not tcs),
        "payload_ok": payload_ok,
        "id_hit": id_hit, "id_total": id_total, "ctrl_hit": ctrl_hit, "ctrl_total": ctrl_total,
        "oth_scr": oth_scr, "traps": traps, "rtok": row.get("reasoning_tokens", 0),
        "finish": row.get("finish_reason", ""),
    }


def cmd_build():
    tasks = build_tasks()
    write_jsonl(TASKS_PATH, tasks)
    cats = collections.Counter(t["cat"] for t in tasks)
    tot_ent = sum(len(t["entries"]) for t in tasks)
    log(f"wrote {len(tasks)} synthetic RPG-batch eval tasks ({tot_ent} JSON entries) -> {TASKS_PATH}  {dict(cats)}")


def cmd_run(tag, workers):
    if not os.path.isfile(TASKS_PATH):
        cmd_build()
    tasks = list(jsonl(TASKS_PATH))
    done = {(r["tag"], r["id"]) for r in jsonl(RUNS_PATH) if r.get("tag") == tag} if os.path.isfile(RUNS_PATH) else set()
    todo = [t for t in tasks if (tag, t["id"]) not in done]
    log(f"rpgbatch run {tag}: {len(todo)}/{len(tasks)} todo (workers={workers})")
    if not todo:
        return

    def one(t):
        t0 = time.time()
        r = student(t["messages"], effort="high", max_tokens=10240, seed=42, tools=AGENT_TOOLS)
        return {
            "tag": tag, "id": t["id"], "cat": t["cat"], "tgt": t["tgt"],
            "answer": r.get("answer", ""), "reasoning": r.get("think", ""),
            "tool_calls": r.get("tool_calls", []),
            "reasoning_tokens": r.get("reasoning_tokens") or 0,
            "completion_tokens": r.get("completion_tokens") or 0,
            "finish_reason": r.get("finish") or "",
            "seconds": round(time.time() - t0, 1),
        }

    with open(RUNS_PATH, "a", encoding="utf-8", newline="\n") as fh:
        for res in poolmap(one, todo, workers):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
    log(f"rpgbatch run {tag}: complete")


def cmd_score(tags):
    tasks = {t["id"]: t for t in jsonl(TASKS_PATH)}
    rows_by_tag = collections.defaultdict(dict)
    for r in jsonl(RUNS_PATH):
        if r.get("tag") in tags and r.get("id") in tasks:
            rows_by_tag[r["tag"]][r["id"]] = r

    hdr = f"{'tag':<12} {'n':>3} {'hesit':>5} {'rep':>4} {'malf':>4} {'v_tc':>6} {'othTC':>5} {'noTC':>4} {'pay_ok':>6} {'id_cov':>8} {'ctrl_ok':>8} {'oth':>4} {'traps':>5} {'med_r':>6}"
    print(hdr)
    print("-" * len(hdr))
    for tag in tags:
        sc = [_score_row(tasks[tid], r) for tid, r in sorted(rows_by_tag[tag].items())]
        if not sc:
            print(f"{tag:<12}   0 (no runs)")
            continue
        n = len(sc)
        hesit = sum(x["hesit"] for x in sc)
        rep = sum(x["rep"] for x in sc)
        malf = sum(x["malformed"] for x in sc)
        vtc = sum(x["valid_tc"] for x in sc)
        otc = sum(x["other_tc"] for x in sc)
        ntc = sum(x["no_tc"] for x in sc)
        pok = sum(x["payload_ok"] for x in sc)
        id_h = sum(x["id_hit"] for x in sc)
        id_t = sum(x["id_total"] for x in sc)
        ct_h = sum(x["ctrl_hit"] for x in sc)
        ct_t = sum(x["ctrl_total"] for x in sc)
        oth = sum(x["oth_scr"] for x in sc)
        traps = sum(len(x["traps"]) for x in sc)
        med_r = int(statistics.median(x["rtok"] for x in sc))
        print(
            f"{tag:<12} {n:>3} {hesit:>5} {rep:>4} {malf:>4} "
            f"{vtc:>2}/{n:<3} {otc:>5} {ntc:>4} {pok:>2}/{n:<3} "
            f"{(100*id_h/id_t if id_t else 0):>7.1f}% {(100*ct_h/ct_t if ct_t else 0):>7.1f}% "
            f"{oth:>4} {traps:>5} {med_r:>6}"
        )
        fails = [x for x in sc if x["hesit"] or x["rep"] or x["malformed"] or not x["payload_ok"] or x["oth_scr"] or x["traps"]]
        for f in fails:
            ot_str = f" other_tc={f['other_tc_names']}" if f["other_tc"] else ""
            print(f"   ! {f['id']} ({f['cat']}): hesit={int(f['hesit'])} rep={int(f['rep'])} malf={int(f['malformed'])} v_tc={int(f['valid_tc'])}{ot_str} pay={int(f['payload_ok'])} ids={f['id_hit']}/{f['id_total']} ctrl={f['ctrl_hit']}/{f['ctrl_total']} oth={int(f['oth_scr'])} traps={f['traps']} fin={f['finish']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score", default="")
    a = ap.parse_args()
    if a.build:
        cmd_build()
    if a.run:
        cmd_run(a.run, a.workers)
    if a.score:
        cmd_score([t.strip() for t in a.score.split(",") if t.strip()])


if __name__ == "__main__":
    main()
