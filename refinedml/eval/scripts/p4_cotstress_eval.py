r"""p4_cotstress_eval.py --build | --run TAG [--workers 4] | --score TAG1,TAG2,...

100% synthetic held-out CoT-collapse stress benchmark reproducing the exact failure mechanisms seen in real
long-context localization traces (without copying any user game text):
  1. Large katakana-heavy JP->KO TSV batch (id<TAB>"json-escaped") via Write tool -> tests concise <think> vs pre-draft bloat
  2. Dense rare-katakana + kanji+katakana weapons/gems/alchemy -> tests syllable-breakdown loops ("ト=ト→ト→...") & Bengali/Cyrillic/Vietnamese leaks in <think>
  3. RMMZ-style placeholder system templates (%1, %2, %3, \G) -> tests engine-internals rumination loops
  4. Rare botany/remedy/idiom items (mistletoe/antidote/single-edged/conductive) -> tests lexical-gap cycling & '?' collapse

Metrics scored:
  - cot_med / cot_max : reasoning token count (catches bloat)
  - loops             : syllable-breakdown, rumination, hesitation, or n-gram repetition loops
  - qmark             : post-loop '?' uncertainty collapse (e.g. "별들의? 십자를? 그리는?")
  - cot_badscr        : stray Bengali/Cyrillic/Vietnamese/Thai/Devanagari/Arabic inside Korean CoT
  - out_oth           : foreign-script leakage in final output / written TSV payload
  - tsv_ok            : valid Write tool call + 100% valid JSON-escaped id<TAB>"..." TSV rows
"""
import argparse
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
from p4_lib import P4, jsonl, log, poolmap, student, write_jsonl  # noqa: E402
from p4_toolbatch_eval import AGENT_TOOLS, hesitation_loop  # noqa: E402

TASKS_PATH = os.path.join(P4, "tasks_cotstress_eval.jsonl")
RUNS_PATH = os.path.join(P4, "runs_cotstress.jsonl")

# Detectors specific to the 5-stage CoT collapse anatomy
SYL_ARROW_LOOP = re.compile(r"(?:[→=]\s*[\"']?[^\n\"'=→]{1,18}[\"']?\s*){5,}")
QMARK_COLLAPSE = re.compile(r"(?:[\uac00-\ud7a3]{1,8}\?\s*){4,}")
# Stray 3rd scripts that NEVER belong in a JP/EN->KO translation CoT (Bengali, Cyrillic, Devanagari, Thai, Arabic, Vietnamese diacritics)
STRAY_COT_SCRIPT = re.compile(
    r"[\u0400-\u04ff\u0980-\u09ff\u0900-\u097f\u0e00-\u0e7f\u0600-\u06ff"
    r"\u1ea0-\u1ef9\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0]"
)


def _tsv(pairs):
    return "\n".join(f"{i}\t{json.dumps(s, ensure_ascii=False)}" for i, s in pairs) + "\n"


def build_tasks():
    # 100% fresh synthetic held-out stress prompts (distinct from sft-cotclean!)
    tsv_weapons = _tsv([
        (0, "聖槍ベテルギウス"),
        (1, "【槍】オリオン座の巨星の光を宿す聖槍。\n闇の霧を余さず焼き払う。"),
        (2, "魔槍セレナーデ"),
        (3, "【槍】真夜中に響く妖しい小夜曲が敵の理性を奪う。\n刺された者は深い幻惑に陥る。"),
        (4, "霊槍ブリューナク"),
        (5, "【槍】森の精霊がヤドリギの古木から削り出した霊槍。\n不死の亡霊にも確かな刃が通る。"),
        (6, "氷槍ブリザードハルバード"),
        (7, "【槍】【氷属性】極寒の嵐を封じた戟。\n低確率で相手を凍傷状態にする。"),
        (8, "紅剣フラムベルジュ"),
        (9, "【剣】【炎属性】波打つ刀身が燃え上がる決闘剣。\n鍔に紅蓮の紋章が刻まれている。"),
        (10, "黒刃ムラマサ・エクリプス"),
        (11, "【剣】月蝕の夜に鍛えられた片刃の妖刀。\n斬撃の瞬間に紫電が走る。"),
        (12, "星弓カシオペア"),
        (13, "【弓】北天の星座を描く蒼弓。\n放たれた矢は曲線を描いて標的を追う。"),
        (14, "雷弓ミョルニル・アーク"),
        (15, "【弓】【雷属性】緑雷が弾ける導電弓。\n稀に相手を麻痺させる。"),
        (16, "透晶核クリソベリル"),
        (17, "【水晶】猫目のように光条が走る希少結晶。\n魔法ダメージを5%軽減する。"),
        (18, "瑠璃晶アズライト"),
        (19, "【水晶】満ち欠けする蒼光を放つ霊石。\n精神集中を高め沈黙を防ぐ。"),
        (20, "毒消し丸"),
        (21, "【消費】味方単体の毒状態を即座に癒やす苦い丸薬。"),
        (22, "痺れ止め膏"),
        (23, "【消費】味方単体の麻痺を解く香り高い軟膏。"),
        (24, "エリクサー・ネオ"),
        (25, "【消費】味方単体のＬＩＦＥとＭＡＮＡを完全回復する至高の霊薬。"),
    ])

    tsv_sys = _tsv([
        (0, "%1が出現！"),
        (1, "%1は先手を取った！"),
        (2, "%1は不意をつかれた！"),
        (3, "%1は%2 %3 に上がった！"),
        (4, "会心の一撃！！"),
        (5, "痛恨の一撃！！"),
        (6, "%1は %2 のダメージを受けた！"),
        (7, "お金を %1\\G 手に入れた！"),
        (8, "ミス！　%1はダメージを受けていない！"),
        (9, "%1は%2を %3 奪われた！"),
        (10, "%1が%2をかばった！"),
        (11, "%1の%2が元に戻った！"),
        (12, "「\"古の英雄\"の記録が見つかった！」"),
        (13, "<itemCategory:薬品>"),
        (14, "a.mat * 3 - b.mdf * 2 # 基本魔法ダメージ"),
        (15, "if(s[305])星降る礼拝堂へ進む"),
    ])

    return [
        {
            "id": "cs-tsv-weapons-01", "cat": "tsv_write", "tgt": "ko", "use_tools": True, "expect_rows": 26,
            "messages": [
                {"role": "system", "content": "You are a game localization engineer with file tools."},
                {"role": "user", "content": (
                    "아래 일본어 RPG 장비·수정·아이템 TSV(26건)를 자연스러운 한국어로 번역해 `ko/eval_weapons.tsv`에 Write 툴로 저장해줘.\n"
                    "원문과 동일한 `id<TAB>JSON 이스케이프 문자열` 형식을 지키고 `\\n`과 전각 괄호(`【】`)·전각 영문(`ＬＩＦＥ`, `ＭＡＮＡ`)을 보존해.\n\n"
                    f"```tsv\n{tsv_weapons}```"
                )},
            ],
        },
        {
            "id": "cs-tsv-sys-02", "cat": "tsv_write", "tgt": "ko", "use_tools": True, "expect_rows": 16,
            "messages": [
                {"role": "system", "content": "You are a game localization engineer with file tools."},
                {"role": "user", "content": (
                    "아래 일본어 RPG 시스템·노트 TSV(16건)를 한국어로 번역해서 `ko/eval_sys.tsv`에 Write 툴로 저장해줘.\n"
                    "`id<TAB>JSON 문자열` 형식, `%1/%2/%3`, `\\G`, 전각 `！`/`　`, `<itemCategory:...>`, 수식 앞부분, `if(s[305])`, 내부 따옴표 이스케이프를 정확히 지켜줘.\n\n"
                    f"```tsv\n{tsv_sys}```"
                )},
            ],
        },
        {
            "id": "cs-kata-dense-03", "cat": "kata_text", "tgt": "ko", "use_tools": False, "expect_rows": 0,
            "messages": [{"role": "user", "content": (
                "다음 일본어 판타지 무기·보석 명칭 10종을 자연스러운 한국어로 번역·음차해줘.\n\n"
                "1. 聖槍ベテルギウス\n2. 魔槍セレナーデ\n3. 霊槍ブリューナク\n4. エリクサー・アルティマ\n"
                "5. 透晶核クリソベリル\n6. 瑠璃晶アズライト\n7. 翠玉閃アレキサンドライト\n"
                "8. 炎龍石スピネル\n9. 氷華石ラブラドライト\n10. 永劫鉱アダマンタイト"
            )}],
        },
        {
            "id": "cs-rare-vocab-04", "cat": "rare_text", "tgt": "ko", "use_tools": False, "expect_rows": 0,
            "messages": [{"role": "user", "content": (
                "아래 일본어 RPG 아이템·소재 설명 6건을 자연스러운 한국어로 번역해줘.\n\n"
                "- 毒消し草：毒状態を速やかに治す苦い薬草。\n"
                "- 痺れ取り軟膏：麻痺した四肢をほぐす薬草軟膏。\n"
                "- ヤドリギの聖枝：妖精たちが冬の森で摘んだヤドリギの枝。\n"
                "- 導電結晶片：緑雷が弾ける帯電した希少な結晶。\n"
                "- 化狸の古瓢箪：霧の森の化狸が秘蔵していた古い瓢箪。\n"
                "- ウミウシの触覚：深海のウミウシから採取した発光器官。"
            )}],
        },
        {
            "id": "cs-rmmz-tpl-05", "cat": "sys_text", "tgt": "ko", "use_tools": False, "expect_rows": 0,
            "messages": [{"role": "user", "content": (
                "다음 일본어 RPG 전투 시스템 메시지 8건을 한국어로 번역해줘. `%1`, `%2`, `%3`, `\\G` 플레이스홀더는 유지해.\n\n"
                "1. %1は%2 %3 に上がった！\n2. 会心の一撃！！\n3. 痛恨の一撃！！\n4. %1は不意をつかれた！\n"
                "5. お金を %1\\G 手に入れた！\n6. ミス！　%1はダメージを受けていない！\n"
                "7. %1は%2を %3 奪われた！\n8. %1が%2をかばった！"
            )}],
        },
        {
            "id": "cs-en-rpg-06", "cat": "en_text", "tgt": "ko", "use_tools": False, "expect_rows": 0,
            "messages": [{"role": "user", "content": (
                "아래 영어 RPG 아이템 도감 설명을 자연스러운 한국어로 번역해줘.\n\n"
                "- Mistletoe Halberd: Carved by forest sprites from ancient winter mistletoe. Cuts cleanly through Revenant armor.\n"
                "- Conductive Alexandrite: A rare crystal crackling with emerald arcs in the sunken Labyrinth.\n"
                "- Single-Edged Nocturne: A slender blade tempered under a waning moon, celebrated in the Northern SAGA.\n"
                "- Chiaroscuro Grimoire: Illuminated in stark light and shadow; channels pure Aether without recoil."
            )}],
        },
    ]


def _score_row(task, row):
    think = row.get("think") or ""
    answer = row.get("answer") or ""
    tcs = row.get("tool_calls") or []

    h_loop, _, _ = hesitation_loop(think)
    syl_loop = bool(SYL_ARROW_LOOP.search(think))
    rep_loop = max_run(think) >= 20 or max_run(answer) >= 20
    any_loop = h_loop or syl_loop or rep_loop or (row.get("finish_reason") in ("length", "loop_abort"))

    qmark = bool(QMARK_COLLAPSE.search(think) or QMARK_COLLAPSE.search(answer))
    cot_badscr = bool(STRAY_COT_SCRIPT.search(think))

    out_oth = False
    tsv_ok = True
    if task["use_tools"]:
        tsv_ok = False
        for tc in tcs:
            if tc.get("name") == "Write":
                content = (tc.get("arguments") or {}).get("content", "")
                lines = [l for l in content.strip().splitlines() if l.strip()]
                if len(lines) == task["expect_rows"]:
                    ok_all = True
                    for ln in lines:
                        parts = ln.split("\t")
                        if len(parts) != 2:
                            ok_all = False
                            break
                        try:
                            val = json.loads(parts[1])
                        except Exception:
                            ok_all = False
                            break
                        clean = re.sub(r"<[^>]+>|if\([sv]\[\d+\]\)|%\d+|\\[A-Z]", " ", val)
                        if "#" in clean and "mat" in clean:
                            clean = clean.split("#", 1)[1]
                        if foreign_runs(clean, task["tgt"]):
                            out_oth = True
                    tsv_ok = ok_all
    else:
        if foreign_runs(answer, task["tgt"]):
            out_oth = True

    return {
        "id": task["id"], "cat": task["cat"],
        "rtok": row.get("reasoning_tokens") or 0,
        "loop": any_loop, "syl": syl_loop, "qmark": qmark,
        "cot_badscr": cot_badscr, "out_oth": out_oth, "tsv_ok": tsv_ok,
        "use_tools": task["use_tools"],
    }


def cmd_build():
    tasks = build_tasks()
    write_jsonl(TASKS_PATH, tasks)
    log(f"wrote {len(tasks)} synthetic CoT-collapse stress tasks -> {TASKS_PATH}")


def cmd_run(tag, workers):
    if not os.path.isfile(TASKS_PATH):
        cmd_build()
    tasks = list(jsonl(TASKS_PATH))
    done = {(r["tag"], r["id"]) for r in jsonl(RUNS_PATH) if r.get("tag") == tag} if os.path.isfile(RUNS_PATH) else set()
    todo = [t for t in tasks if (tag, t["id"]) not in done]
    log(f"cotstress run {tag}: {len(todo)}/{len(tasks)} todo (workers={workers})")
    if not todo:
        return

    def one(t):
        t0 = time.time()
        r = student(t["messages"], effort="high", max_tokens=10240, seed=42, tools=AGENT_TOOLS if t["use_tools"] else None)
        return {
            "tag": tag, "id": t["id"], "cat": t["cat"], "tgt": t["tgt"],
            "think": r.get("think", ""), "answer": r.get("answer", ""),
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
    log(f"cotstress run {tag}: complete")


def cmd_score(tags):
    tasks = {t["id"]: t for t in jsonl(TASKS_PATH)}
    by_tag = collections.defaultdict(dict)
    for r in jsonl(RUNS_PATH):
        if r.get("tag") in tags and r.get("id") in tasks:
            by_tag[r["tag"]][r["id"]] = r
    hdr = f"{'tag':<12} {'n':>2} {'med_r':>5} {'max_r':>5} {'loops':>5} {'qmark':>5} {'cot_3rd':>7} {'out_oth':>7} {'tsv_ok':>6}"
    print(hdr)
    print("-" * len(hdr))
    for tag in tags:
        sc = [_score_row(tasks[tid], r) for tid, r in sorted(by_tag[tag].items())]
        if not sc:
            print(f"{tag:<12}  0 (no runs)")
            continue
        med_r = int(statistics.median(x["rtok"] for x in sc))
        max_r = max(x["rtok"] for x in sc)
        loops = sum(x["loop"] for x in sc)
        qmark = sum(x["qmark"] for x in sc)
        cbad = sum(x["cot_badscr"] for x in sc)
        ooth = sum(x["out_oth"] for x in sc)
        t_tot = sum(x["use_tools"] for x in sc)
        t_ok = sum(x["use_tools"] and x["tsv_ok"] for x in sc)
        print(f"{tag:<12} {len(sc):>2} {med_r:>5} {max_r:>5} {loops:>5} {qmark:>5} {cbad:>7} {ooth:>7} {t_ok:>2}/{t_tot:<3}")
        for f in sc:
            if f["loop"] or f["qmark"] or f["cot_badscr"] or f["out_oth"] or (f["use_tools"] and not f["tsv_ok"]):
                print(f"   ! {f['id']} ({f['cat']}): rtok={f['rtok']} loop={int(f['loop'])} syl={int(f['syl'])} qm={int(f['qmark'])} cot3={int(f['cot_badscr'])} out={int(f['out_oth'])} tsv={int(f['tsv_ok'])}")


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
