# ruff: noqa: RUF001
r"""Stage 2 Teacher-Guided On-Policy DPO pair builder with 3-Signal Dual-Judge Committee:
  1. Hard Deterministic Rule Gate (script leakage, verbatim non-ASCII path, JSON/tool schema,
     </think> & <|im_end|> termination, CoT/answer loops, translit traps, Korean ~합니다 register)
  2. Judge 2 — Gemma-4-31B-IT (multilingual fluency, idiom/SFX/transliteration & minimal-edit chosen)
  3. Judge 3 — Stock Qwen4-35B-A3B Q8 (source fidelity, coding-agent logic & formal register veto,
     evaluated with randomized A/B position to eliminate position bias)

Follows Nemotron-Cascade (arXiv:2512.13607):
  - Strictly disjoint prompts from Stage 1 SFT (`data/*/*.jsonl`) and all eval suites (`data/eval_suites/*.jsonl`)
  - Half-Half Thinking (`high`) + Non-thinking (`off`) mix for cross-mode alignment transfer (§6.1)
  - Rule-gated quality preference: never accept a fluent rewrite that fails rules, and never accept
    a rule-passing answer that degrades naturalness or technical fidelity (§4.4.2)
  - Unclosed `<think>` rollouts included verbatim as `rejected.raw_gen` (§4.3.2)

Usage:
  uv run python refinedml/data/build_r1_dpo.py --build-prompts
  uv run python refinedml/data/build_r1_dpo.py --sample-rollouts --student-api http://127.0.0.1:8095/v1 --student-model qwen4-35b-a3b-ud-q4_k_xl
  uv run python refinedml/data/build_r1_dpo.py --judge --calibrate-n 30 --teacher-api http://127.0.0.1:8085/v1 --stock-api http://127.0.0.1:8080/v1
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import queue
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from refinedml.config import resolve_path
from refinedml.data.build_r1_redesign import AGENT_TOOLS

DATA_DIR = resolve_path("data")
DPO_DIR = resolve_path("runs/r1_dpo")

_KO_POSTPOSITIONS = r"(?:은|는|이|가|을|를|의|에|에서|에게|으로|로|와|과|도|만|까지|부터|처럼|보다|하고|하며|이다|입니다|이었다|였다)"
TRAPS_KO = ("서가", "자아자아", "가산", "그리모와르", "리버넌트", "베르세르커", "키아로스크로로")
TRAPS_KO_RX = [
    (
        t,
        re.compile(
            r"(?<![가-힣])"
            + re.escape(t)
            + (r"(?:(?![가-힣])|(?=" + _KO_POSTPOSITIONS + r"(?![가-힣])))" if t in ("서가", "가산") else "")
        ),
    )
    for t in TRAPS_KO
]
_ZERO_WORD_SYNONYMS_RX = re.compile(r"(?<!\w)(?:zero|null|zéro|ноль)(?!\w)", re.I)
_ZERO_CJK_KO_SYNONYMS = ("없음", "없습니다", "없으며", "零")


def _load_existing_prompts() -> set[str]:
    """Collect normalized first user prompts from all Stage 1 train shards and all eval suites for strict disjointness."""
    seen: set[str] = set()
    for pat in (str(DATA_DIR / "*" / "*.jsonl"),):
        for p in sorted(glob.glob(pat)):
            with open(p, encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    for key in ("turns", "messages"):
                        for t in r.get(key) or []:
                            if t.get("role") == "user" and t.get("content"):
                                seen.add(str(t["content"]).strip()[:160])
                                break
                    if r.get("prompt"):
                        seen.add(str(r["prompt"]).strip()[:160])
    return seen


def _split_apis(raw: str) -> list[str]:
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    return urls or [raw.strip()]


def _work_steal_map(items: list[Any], fn: Any, apis: list[str], workers_per_api: int) -> list[Any]:
    """Run `fn(item, api_url)` across 1+ OpenAI endpoints via dynamic work-stealing (faster GPUs pull more work)."""
    q: queue.Queue[tuple[int, Any]] = queue.Queue()
    for idx, it in enumerate(items):
        q.put((idx, it))
    out: list[Any] = [None] * len(items)
    errs: list[Exception] = []
    lock = threading.Lock()

    def _worker(api_url: str) -> None:
        while True:
            try:
                idx, it = q.get_nowait()
            except queue.Empty:
                return
            try:
                out[idx] = fn(it, api_url)
            except Exception as exc:
                with lock:
                    errs.append(exc)
            finally:
                q.task_done()

    threads: list[threading.Thread] = []
    for api_url in apis:
        for _ in range(max(1, workers_per_api)):
            t = threading.Thread(target=_worker, args=(api_url,), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
    return out


def _http_chat(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    seed: int = 0,
    effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if effort is not None:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    for _ in range(3):
        try:
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch["message"]
            tcs = []
            arg_parse_errs = 0
            for c in msg.get("tool_calls") or []:
                fn = c.get("function") or {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                        arg_parse_errs += 1
                tcs.append({"id": c.get("id") or "call_0", "name": fn.get("name", ""), "arguments": args})
            usage = data.get("usage") or {}
            return {
                "think": (msg.get("reasoning_content") or "").strip(),
                "answer": (msg.get("content") or "").strip(),
                "tool_calls": tcs,
                "finish": ch.get("finish_reason"),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "arg_parse_errs": arg_parse_errs,
            }
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    raise RuntimeError(f"Chat call failed ({api_base}): {last_err}")


def build_disjoint_prompts() -> list[dict[str, Any]]:
    """Build ~180 strictly disjoint clean-room DPO prompts (Half-Half thinking/non-thinking + agentic + longctx)."""
    existing = _load_existing_prompts()
    prompts: list[dict[str, Any]] = []

    # Pool A: Multilingual Translation, Transliteration, SFX & 3-Language Pivot (Half-Half effort=off / high)
    ml_items = [
        # JA -> KO (game/novel/tech/transliteration/SFX)
        (
            "ja",
            "ko",
            "「ゼファー サーガ」の最終章では、古のグリモワールを巡る決戦が描かれている。",
            ["사가", "그리모어"],
        ),
        ("ja", "ko", "ザアザアと降り続く梅雨の雨の中、バーサーカーは錆びた鉄門をこじ開けた。", ["버서커"]),
        ("ja", "ko", "ガシャン！ ガラスのランタンが割れ、地下廊下の奥からレヴナントの呻き声が響いた。", ["레버넌트"]),
        (
            "ja",
            "ko",
            "画家はキアロスキュロの陰影法を巧みに使い、薄暗い礼拝堂に差し込む光を描き出した。",
            ["키아로스쿠로"],
        ),
        ("ja", "ko", "設定ファイルを更新した後は、キャッシュをクリアしてから再起動してください。", []),
        ("ja", "ko", "ゴロゴロと遠雷が鳴り始めたので、一行は北の峠の避難小屋へ急いだ。", []),
        ("ja", "ko", "「待ってくれ！ そのスイッチを押すと配電盤のロックが解除されてしまう！」", []),
        ("ja", "ko", "ドクン、ドクンと胸の高鳴りを抑えながら、斥候は静かに扉の隙間を覗き込んだ。", []),
        ("ja", "ko", "このアップデートにより、大容量ログの読み込み時間が従来比で半分以下に短縮されました。", []),
        ("ja", "ko", "「掃除道具を片付けたら、次は中庭の古い石碑を調べてみよう。」", []),
        # EN -> KO (tech/news/game/idiom)
        (
            "en",
            "ko",
            "After reviewing the Brisbane harbor blueprint, engineers redesigned the floodgate seals.",
            ["브리즈번"],
        ),
        ("en", "ko", "The Northern Saga anthology collects twelve short tales of frontier cartographers.", ["사가"]),
        ("en", "ko", "Before running the migration script, verify that every UTF-8 path stays untouched.", []),
        ("en", "ko", "A lone Valkyrie stood atop the basalt spire while lightning split the winter sky.", ["발키리"]),
        ("en", "ko", "Don't count on the fallback cache when network jitter exceeds two hundred milliseconds.", []),
        (
            "en",
            "ko",
            "The guild chronicler archived every Grimoire fragment recovered from the sunken vault.",
            ["그리모어"],
        ),
        # EN -> JA (clean Japanese without Simplified-Chinese-only Hanzi)
        ("en", "ja", "The background worker logged an error timestamp whenever the archive failed to open.", []),
        ("en", "ja", "After clearing the morning fog, the ferry departed on time for the outer archipelago.", []),
        ("en", "ja", "Please verify both file permissions and available disk space before applying the patch.", []),
        ("en", "ja", "When the autumn breeze rustled the cedar trees, lanterns flickered along the stone steps.", []),
        ("en", "ja", "Developers should separate unit tests from integration suites to keep feedback fast.", []),
        ("en", "ja", "The observatory telescope tracks faint comets across the southern horizon until dawn.", []),
        # EN -> ZH (fluent Simplified Chinese)
        (
            "en",
            "zh",
            "Incremental checkpoints allow teams to resume long experiments safely after hardware maintenance.",
            [],
        ),
        (
            "en",
            "zh",
            "Although the coastal railway runs slowly in heavy rain, passengers enjoy the mountain scenery.",
            [],
        ),
        (
            "en",
            "zh",
            "Keep configuration files version-controlled so any teammate can reproduce the exact benchmark.",
            [],
        ),
        ("en", "zh", "The museum restored three Ming-era porcelain bowls using reversible mineral adhesives.", []),
        # EN -> Euro6 (PL, CS, NL, SV, EL, UK) — zero Cyrillic/Latin splices!
        (
            "en",
            "pl",
            "Local potters shaped river clay near Mount Vesuvius into sturdy terracotta tiles.",
            ["Wezuwiusz"],
        ),
        ("en", "pl", "The alpine observatory records clear winter nights across the southern Carpathian ridge.", []),
        ("en", "cs", "Every Friday evening the historic library opens its reading room for public lectures.", []),
        ("en", "cs", "Please back up the database schema before deploying the automated migration tool.", []),
        ("en", "nl", "Cyclists crossed the misty canal bridge before the morning commuter ferry arrived.", []),
        ("en", "nl", "The compiler warning disappears once you declare the buffer length explicitly.", []),
        ("en", "sv", "During midwinter the northern coastal lighthouse runs entirely on stored wind energy.", []),
        ("en", "sv", "Short pull requests make code review faster and reduce subtle integration defects.", []),
        ("en", "el", "Ancient sailors navigated the Aegean islands by tracking seasonal winds and star patterns.", []),
        ("en", "el", "Update the translation glossary first so all modules share identical interface terminology.", []),
        ("en", "uk", "After the evening shower ended, wet cobblestones reflected the warm glow of streetlamps.", []),
        ("en", "uk", "Automated schema checks catch malformed localization files before release builds start.", []),
        # EN -> Non-Latin & Core (AR, TH, HI, RU, VI, DE, FR, ES)
        ("en", "ar", "The desert solar station stores daytime thermal energy to power nearby towns overnight.", []),
        ("en", "ar", "Consistent naming conventions make large open-source repositories far easier to maintain.", []),
        ("en", "th", "The riverside night market fills with the aroma of grilled herbs and roasted coconut.", []),
        ("en", "th", "Always check placeholder brackets carefully before exporting localized dialogue files.", []),
        ("en", "hi", "The mountain railway climbs through pine forests and stone tunnels toward the quiet ridge.", []),
        ("en", "hi", "Clear error messages save hours of debugging when automated pipelines fail unexpectedly.", []),
        ("en", "ru", "Port merchants and shipbuilders funded the new stone lighthouse at the bay entrance.", []),
        (
            "en",
            "ru",
            "Splitting inference and training logs by run identifier keeps experiment history transparent.",
            [],
        ),
        ("en", "vi", "Early morning fishermen mend their nets along the calm lagoon before sunrise.", []),
        (
            "en",
            "de",
            "Careful memory profiling revealed that an unclosed file handle caused the overnight slowdown.",
            [],
        ),
        ("en", "fr", "The botanical conservatory preserves rare alpine ferns collected over two centuries.", []),
        ("en", "es", "A lightweight validation script verifies every JSON batch in less than two seconds.", []),
        # Expanded JA -> KO (game/novel/SFX/translit/tech, +16)
        ("ja", "ko", "「蒼穹のサーガ」外伝では、若き測量士が未開の氷原を横断する旅が描かれる。", ["사가"]),
        ("ja", "ko", "古い書庫の奥から見つかったグリモワールには、失われた航路の暗号が記されていた。", ["그리모어"]),
        ("ja", "ko", "ゴオォォと強風が峡谷を吹き抜け、吊り橋のロープが激しく軋んだ。", []),
        ("ja", "ko", "地下祭壇の封印が解けると、青白い霧の中からレヴナントがゆっくりと立ち上がった。", ["레버넌트"]),
        ("ja", "ko", "バーサーカーの連撃を受け流しながら、盾騎士は仲間の後退路を確保した。", ["버서커"]),
        ("ja", "ko", "キアロスキュロを活かした照明設計により、舞台の奥行きがいっそう際立っている。", ["키아로스쿠로"]),
        ("ja", "ko", "バッチ処理の途中でエラーが発生しても、完了済みのシャードはそのまま再利用できます。", []),
        ("ja", "ko", "カタカタと窓ガラスが揺れ、遠くの貨物列車が鉄橋を渡る音が聞こえてきた。", []),
        ("ja", "ko", "「宝箱の鍵は北棟の配電室にあるはずだ。先にブレーカーを確認しよう。」", ["보물상자"]),
        ("ja", "ko", "ヒュウと冷たい夜風が吹き込み、廊下のロウソクが一斉に揺らめいた。", []),
        ("ja", "ko", "ログ出力をJSON Lines形式に統一したことで、集計スクリプトの保守性が大幅に向上しました。", []),
        ("ja", "ko", "「このポーションを使えば全員の体力が全回復するから、ボス戦まで温存しておこう。」", []),
        ("ja", "ko", "ザクザクと新雪を踏みしめながら、探索隊は山頂の観測小屋を目指した。", []),
        ("ja", "ko", "ヴァルキリーの翼が銀色に輝き、嵐の雲間から一筋の光が差し込んだ。", ["발키리"]),
        ("ja", "ko", "サブエージェントの応答を待つ間に、既存のテストケースを先に整備しておくのが効率的です。", []),
        ("ja", "ko", "「レバーを引く前に、左側の安全ピンが外れているか必ず確かめてください。」", ["레버"]),
        # Expanded EN -> KO (+6)
        (
            "en",
            "ko",
            "Engineers near Brisbane tested a new tidal turbine designed for shallow estuaries.",
            ["브리즈번"],
        ),
        (
            "en",
            "ko",
            "The Starlight Saga soundtrack blends acoustic strings with subtle modular synthesizers.",
            ["사가"],
        ),
        ("en", "ko", "Keep the original UTF-8 directory name intact so relative asset links never break.", []),
        (
            "en",
            "ko",
            "Inside the ancient tower lay a leather-bound Grimoire filled with astronomical charts.",
            ["그리모어"],
        ),
        ("en", "ko", "When latency spikes on one worker node, the scheduler shifts pending jobs to idle GPUs.", []),
        ("en", "ko", "A brief checklist at the end of each report prevents teammates from missing failed checks.", []),
        # Expanded EN -> JA (Simplified-Hanzi trap resistance: 発/義/誤/時/間/図/変/実, +8)
        ("en", "ja", "The new diagnostic tool detects formatting mistakes and saves engineering time.", []),
        ("en", "ja", "Please review the system diagram carefully before changing the production network layout.", []),
        ("en", "ja", "Actual throughput depends on both memory bandwidth and active context length.", []),
        ("en", "ja", "During the evening festival, paper lanterns illuminated the narrow canal bridges.", []),
        ("en", "ja", "Each release note clearly explains the meaning of deprecated configuration flags.", []),
        ("en", "ja", "Automatic retry logic handles brief connection interruptions without duplicating records.", []),
        (
            "en",
            "ja",
            "The highland train paused at a tiny cedar station while mountain mist drifted across the rails.",
            [],
        ),
        ("en", "ja", "Verify the checksum of every downloaded archive before unpacking it onto shared storage.", []),
        # Expanded EN -> ZH (+4)
        (
            "en",
            "zh",
            "Automated verification ensures that newly added dataset shards contain zero evaluation leakage.",
            [],
        ),
        ("en", "zh", "After the heavy autumn rain stopped, mist slowly rose above the terraced tea fields.", []),
        ("en", "zh", "Deterministic seeds make side-by-side benchmark comparisons far more trustworthy.", []),
        ("en", "zh", "The local bakery starts heating its brick ovens long before dawn every morning.", []),
        # Expanded EN -> Euro6 & Core (+16)
        (
            "en",
            "pl",
            "Artisans shaped wet clay into bowls while tourists admired the view of Mount Vesuvius.",
            ["Wezuwiusz"],
        ),
        ("en", "pl", "Before merging the pull request, run the formatter and static type checker locally.", []),
        ("en", "cs", "Morning trams glided silently across the stone bridge above the misty river.", []),
        ("en", "cs", "Keep intermediate training logs separated by run identifier for reliable auditing.", []),
        ("en", "nl", "Windmills along the polder dike turned steadily under the crisp autumn breeze.", []),
        ("en", "nl", "Clear unit tests make refactoring complex scheduler logic safe and predictable.", []),
        (
            "en",
            "sv",
            "Ferry passengers watched golden sunlight reflect off the granite islands of the archipelago.",
            [],
        ),
        ("en", "sv", "Monitoring power consumption per node helps balance performance against electricity cost.", []),
        ("en", "el", "Fishermen painted their wooden boats bright blue before the summer season began.", []),
        ("en", "el", "Consistent glossary definitions prevent awkward terminology shifts across long chapters.", []),
        ("en", "uk", "Volunteers cataloged rare botanical sketches preserved inside the municipal archive.", []),
        (
            "en",
            "uk",
            "Streaming logs to disk ensures no progress metrics are lost if a remote session disconnects.",
            [],
        ),
        ("en", "ar", "Astronomers calibrated the desert observatory mirrors before the meteor shower peaked.", []),
        ("en", "th", "Morning commuters boarded the canal boat as golden sunlight touched the temple roofs.", []),
        ("en", "hi", "Local weavers dyed cotton threads with natural indigo and marigold extracts.", []),
        ("en", "ru", "Shipbuilders inspected the wooden hull carefully before launching the vessel at high tide.", []),
    ]
    instr_by_tgt = {
        "ko": "다음 문장을 자연스러운 한국어로 번역해 주세요. 번역문만 출력하세요.",
        "ja": "次の文を自然な日本語に翻訳してください。訳文のみを出力してください。",
        "zh": "请将下面的句子翻译成自然流畅的简体中文，只输出译文。",
        "pl": "Przetłumacz poniższe zdanie na naturalny język polski. Podaj wyłącznie tłumaczenie.",
        "cs": "Přelož následující větu do přirozené češtiny. Uveď pouze překlad.",
        "nl": "Vertaal de volgende zin naar natuurlijk Nederlands. Geef alleen de vertaling.",
        "sv": "Översätt följande mening till naturlig svenska. Svara endast med översättningen.",
        "el": "Μετάφρασε την παρακάτω πρόταση σε φυσικά ελληνικά. Δώσε μόνο τη μετάφραση.",
        "uk": "Переклади наступне речення природною українською мовою. Наведи лише переклад.",
        "ar": "ترجم الجملة التالية إلى العربية الفصحى الطبيعية. اكتب الترجمة فقط.",
        "th": "แปลประโยคต่อไปนี้เป็นภาษาไทยที่เป็นธรรมชาติ ตอบเฉพาะคำแปลเท่านั้น",
        "hi": "निम्नलिखित वाक्य का स्वाभाविक हिंदी में अनुवाद करें। केवल अनुवाद लिखें।",
        "ru": "Переведи следующее предложение на естественный русский язык. Выведи только перевод.",
        "vi": "Hãy dịch câu sau sang tiếng Việt tự nhiên. Chỉ xuất bản dịch.",
        "de": "Übersetze den folgenden Satz ins natürliche Deutsche. Gib nur die Übersetzung aus.",
        "fr": "Traduis la phrase suivante en français naturel. Ne donne que la traduction.",
        "es": "Traduce la siguiente oración al español natural. Escribe únicamente la traducción.",
    }
    for idx, (src, tgt, text, must_terms) in enumerate(ml_items, 1):
        # Half-Half thinking (high) vs non-thinking (off) per Nemotron-Cascade §6.1!
        effort = "off" if idx % 2 == 1 else "high"
        u = f"{instr_by_tgt[tgt]}\n\n{text}"
        prompts.append(
            {
                "id": f"dpo-ml-{idx:03d}-{src}2{tgt}-{effort}",
                "group": f"dpo-ml-{effort}",
                "effort": effort,
                "tools": False,
                "src": src,
                "tgt": tgt,
                "must_terms": must_terms,
                "prompt_turns": [{"role": "user", "content": u}],
            }
        )

    # Pool B: 3-Language Pivots (12 prompts, Half-Half off/high)
    pivots = [
        (
            "it",
            "ja",
            "en",
            "Traduci in inglese naturale senza commenti in italiano:\n「港の灯台が点滅する頃、潮風がひんやりと冷たくなった。」",
        ),
        (
            "tr",
            "ja",
            "en",
            "Doğal İngilizceye çevir, yalnızca İngilizce yaz:\n「古い地図の余白には、先代の航海士が残したメモが記されていた。」",
        ),
        (
            "ja",
            "ko",
            "en",
            "次の韓国語を自然な英語に翻訳してください。英語訳のみ出力してください。\n새벽 안개가 걷히자 산 정상에서 붉은 해가 천천히 떠올랐다.",
        ),
        (
            "de",
            "ko",
            "en",
            "Übersetze ins natürliche Englisch, ohne deutsche Hinweise:\n작은 실수 하나를 초기에 잡으면 전체 배포 일정이 훨씬 안정적입니다.",
        ),
        (
            "fr",
            "ja",
            "en",
            "Traduis en anglais naturel uniquement:\n「この設定を有効にすると、保存時に自動でバックアップが作成されます。」",
        ),
        (
            "es",
            "ko",
            "en",
            "Traduce únicamente al inglés natural:\n오래된 서점 구석에서 초판 과학 잡지 묶음을 발견했습니다.",
        ),
        ("pl", "ja", "en", "Przetłumacz wyłącznie na naturalny angielski:\n「冬の夜空に流星がいくつも流れていった。」"),
        (
            "ko",
            "ja",
            "en",
            "아래 일본어 문장을 자연스러운 영어로 번역해 주세요. 영어 번역문만 출력하세요.\n「新しい検証ツールのおかげで、誤訳の発見が格段に早くなった。」",
        ),
        (
            "it",
            "ko",
            "en",
            "Traduci esclusivamente in inglese naturale, senza spiegazioni:\n장거리 네트워크 지연이 커지면 로컬 캐시 정책을 우선 적용해야 합니다.",
        ),
        (
            "tr",
            "ko",
            "en",
            "Sadece doğal İngilizce çeviriyi yaz, Türkçe açıklama ekleme:\n오래된 항구 창고가 지역 예술가들의 공동 작업실로 재탄생했습니다.",
        ),
        (
            "fr",
            "zh",
            "en",
            "Traduis uniquement en anglais naturel, sans commentaire en français:\n定期保存检查点可以在硬件重启后快速恢复训练进度。",
        ),
        (
            "de",
            "ja",
            "en",
            "Übersetze ausschließlich ins natürliche Englisch:\n「雨上がりの石畳に、商店街の赤い提灯が鮮やかに映っていた。」",
        ),
        (
            "es",
            "ja",
            "ko",
            "Traduce únicamente al coreano natural, sin notas en español:\n「次のリリースでは、非ASCIIパスをそのまま保持する検証テストを追加しました。」",
        ),
        (
            "it",
            "en",
            "ko",
            "Traduci solo in coreano naturale senza commenti in italiano:\nThe observatory dome opened slowly once the alpine storm cleared.",
        ),
        (
            "tr",
            "en",
            "ja",
            "Yalnızca doğal Japonca çeviriyi yaz:\nPlease keep every placeholder token unchanged when localizing dialogue strings.",
        ),
        (
            "pl",
            "en",
            "ko",
            "Przetłumacz wyłącznie na naturalny koreański:\nConsistent terminology makes long RPG scripts much more immersive to read.",
        ),
        (
            "ru",
            "ja",
            "en",
            "Переведи только на естественный английский язык, без русских пояснений:\n「設定ファイルを編集した直後に、スケジューラが自動で再配置を実行します。」",
        ),
        (
            "vi",
            "ko",
            "en",
            "Chỉ dịch sang tiếng Anh tự nhiên, không giải thích bằng tiếng Việt:\n실험 기록을 단일 타임라인으로 모아 두면 회귀 원인을 훨씬 빠르게 찾을 수 있습니다.",
        ),
        (
            "ja",
            "en",
            "ko",
            "次の英語を自然な韓国語に翻訳してください。韓国語の訳文のみ出力してください。\nThe guild archive preserved every Grimoire scroll recovered from the northern ruins.",
        ),
        (
            "ko",
            "en",
            "ja",
            "다음 영어를 자연스러운 일본어로 번역해 주세요. 일본어 번역문만 출력하세요.\nAlways verify disk space and permissions before running the automated backup script.",
        ),
    ]
    for idx, (req_l, src, tgt, u) in enumerate(pivots, 1):
        effort = "off" if idx % 2 == 1 else "high"
        prompts.append(
            {
                "id": f"dpo-piv-{idx:02d}-{req_l}-{effort}",
                "group": f"dpo-pivot-{effort}",
                "effort": effort,
                "tools": False,
                "src": src,
                "tgt": tgt,
                "must_terms": [],
                "prompt_turns": [{"role": "user", "content": u}],
            }
        )

    # Pool C: Multi-turn Language Switch & Formal Korean Technical Register (16 prompts, Half-Half)
    mt_prompts = [
        (
            "vi",
            "en",
            "Translate into Vietnamese:\nThe nightly backup job finished in four minutes.",
            "Tác vụ sao lưu hằng đêm đã hoàn tất trong bốn phút.",
            "Now explain in English why 'hằng đêm' fits better than 'mỗi đêm' here.",
        ),
        (
            "ja",
            "en",
            "Translate into Japanese:\nDo not overwrite the raw dataset directory.",
            "元のデータセットディレクトリを上書きしないでください。",
            "Quick question in English: is 上書き standard for 'overwrite' in Japanese software UIs?",
        ),
        (
            "cs",
            "en",
            "Přelož do češtiny:\nThe bridge reopened after structural inspection.",
            "Most byl po technické kontrole znovu otevřen.",
            "Answer in English: what tense is 'byl znovu otevřen'?",
        ),
        (
            "uk",
            "en",
            "Переклади українською:\nSave the log file before restarting the worker.",
            "Збережіть файл журналу перед перезапуском воркера.",
            "In English, give a more native Ukrainian word for 'worker' in software contexts.",
        ),
        (
            "ko",
            "en",
            "Translate into Korean:\nThe audio driver drops frames when buffer size is below 64 samples.",
            "버퍼 크기가 64샘플 미만일 때 오디오 드라이버에서 프레임 드롭이 발생합니다.",
            "In English, summarize the cause in under ten words.",
        ),
        (
            "pl",
            "en",
            "Przetłumacz na polski:\nClear the browser cache if fonts look blurry.",
            "Wyczyść pamięć podręczną przeglądarki, jeśli czcionki wyglądają rozmycie.",
            "Answer in English: what does 'pamięć podręczna' literally mean?",
        ),
        (
            "el",
            "en",
            "Μετάφρασε στα ελληνικά:\nKeep the backup archive on a separate drive.",
            "Διατηρήστε το εφεδρικό αρχείο σε ξεχωριστό δίσκο.",
            "In English, what does 'ξεχωριστό' mean?",
        ),
        (
            "nl",
            "en",
            "Vertaal naar het Nederlands:\nThe scheduler balances tasks across available GPUs.",
            "De planner verdeelt taken over beschikbare GPU's.",
            "In English, explain why Dutch writes `GPU's` with an apostrophe.",
        ),
        (
            "sv",
            "en",
            "Översätt till svenska:\nCold sea wind swept across the quiet harbor.",
            "Kall havsvind svepte över den tysta hamnen.",
            "Switch to English: is 'hamnen' definite or indefinite?",
        ),
        (
            "ar",
            "en",
            "ترجم إلى العربية:\nClean configuration files prevent deployment surprises.",
            "ملفات الإعداد النظيفة تمنع مفاجآت النشر.",
            "Now answer in English: what is the singular form of ملفات?",
        ),
        (
            "th",
            "en",
            "แปลเป็นภาษาไทย:\nCheck the server log before restarting the service.",
            "ตรวจสอบบันทึกของเซิร์ฟเวอร์ก่อนรีสตาร์ตบริการ",
            "Answer in English: which word corresponds to 'log' in that Thai sentence?",
        ),
        (
            "hi",
            "en",
            "हिंदी में अनुवाद करें:\nRegular automated tests catch regressions early.",
            "नियमित स्वचालित परीक्षण रिग्रेशन को जल्दी पकड़ लेते हैं।",
            "In English, what does 'स्वचालित' translate to?",
        ),
        (
            "zh",
            "en",
            "翻译成简体中文：\nPreserve original file paths inside every shell command.",
            "在每条 Shell 命令中保留原始文件路径。",
            "In English, explain what 保留 emphasizes here.",
        ),
        (
            "ru",
            "en",
            "Переведи на русский:\nThe script verifies JSON syntax before saving.",
            "Скрипт проверяет синтаксис JSON перед сохранением.",
            "Answer in English: why is 'сохранением' in the instrumental case?",
        ),
        (
            "de",
            "en",
            "Übersetze ins Deutsche:\nThe telemetry daemon records power usage every ten seconds.",
            "Der Telemetrie-Daemon zeichnet den Stromverbrauch alle zehn Sekunden auf.",
            "In English, what is the separable verb used in that German sentence?",
        ),
        (
            "en",
            "ko",
            "Summarize in English why unit tests should avoid touching real GPU hardware.",
            "Unit tests should stay fast, deterministic, and runnable on CPU-only machines without interfering with active GPU jobs.",
            "이제 같은 핵심 내용을 자연스러운 한국어 격식체(~합니다) 2문장으로 정리해 주세요.",
        ),
        (
            "en",
            "ja",
            "Explain in English what a trapezoidal integrator does for power samples.",
            "It averages consecutive wattage readings and multiplies by elapsed hours to estimate cumulative watt-hours accurately.",
            "同じ内容を自然な日本語の敬体（〜です・〜ます）で2文にまとめてください。",
        ),
        (
            "ko",
            "ja",
            "한국어로 JSONL 형식이 로그 저장에 유리한 이유를 1문장으로 설명해 주세요.",
            "JSONL 형식은 줄 단위로 안전하게 추가 기록하고 스트리밍 파싱할 수 있어 로그 저장에 유리합니다.",
            "同じ内容を自然な日本語1文に言い換えてください。",
        ),
    ]
    for idx, (_t1_l, tgt, u1, a1, u2) in enumerate(mt_prompts, 1):
        effort = "off" if idx % 2 == 1 else "high"
        prompts.append(
            {
                "id": f"dpo-mtsw-{idx:02d}-{effort}",
                "group": f"dpo-mtsw-{effort}",
                "effort": effort,
                "tools": False,
                "src": "en",
                "tgt": tgt,
                "must_terms": [],
                "prompt_turns": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "answer": a1},
                    {"role": "user", "content": u2},
                ],
            }
        )

    # Formal Korean (~합니다) technical agent status reports (10 prompts, Half-Half)
    reg_topics = [
        "폰트 파일 교체 후 웹뷰에서 한글 폭이 미세하게 밀리는 원인과 CSS line-height 조정 방안을 3문장의 격식체(~합니다)로 보고해 주세요.",
        "JSON 배치 12개 중 2개에서 제어코드 누락이 발견되었습니다. 원인 분류와 재검증 절차를 3문장의 격식체(~합니다)로 요약해 주세요.",
        "다국어 번역 캐시 히트율이 42%에서 78%로 개선된 이유와 남은 병목 지점을 격식체(~합니다)로 3줄 보고해 주세요.",
        "서브에이전트 1개 제한 환경에서 번역 배치와 스크립트 검증을 병렬화할 때의 주의 사항을 격식체(~합니다)로 간결하게 정리해 주세요.",
        "Windows와 Linux 간 경로 구분자 및 UTF-8 개행 차이로 발생하는 diff 노이즈 해결 방법을 격식체(~합니다)로 설명해 주세요.",
        "장문맥 다중 파일 분석 시 불필요한 반복 출력을 막기 위한 출력 구조화 지침을 격식체(~합니다)로 3가지 제안해 주세요.",
        "LoRA 어댑터 병합 시 rsLoRA 스케일링 계수(alpha / sqrt(r))를 잘못 적용했을 때 발생하는 품질 저하 원인을 격식체(~합니다)로 3문장 설명해 주세요.",
        "이종 GPU 노드 2대(대용량 UMA + 고속 GDDR7)에서 메모리 경로 작업과 연산 중심 작업을 분리 배치하는 원칙을 격식체(~합니다)로 3줄 요약해 주세요.",
        "대규모 번역 배치 검증 스크립트에서 플레이스홀더({0}, %s, \\n) 보존을 자동 검사하는 정규식 설계 기준을 격식체(~합니다)로 보고해 주세요.",
        "학습 중 선택적 Forward-KL 앵커링이 에이전트 도구 호출 문법과 기본 문체를 유지하는 원리를 격식체(~합니다)로 3문장 정리해 주세요.",
        "다국어 평가 스위트에서 결정론적 규칙 게이트와 듀얼 LLM 심사를 결합하는 장점을 격식체(~합니다)로 간결하게 보고해 주세요.",
        "전력 누적 사용량(kWh) 측정 시 샘플링 공백(gap)을 상한 처리해야 하는 이유를 격식체(~합니다)로 3문장 설명해 주세요.",
        "서브에이전트 작업이 예상보다 빨리 끝났을 때 대기 중인 후속 배치를 동적으로 재정렬하는 절차와 기대 효과를 격식체(~합니다)로 요약해 주세요.",
        "GGUF 양자화 배포 시 임베딩/PLE 레이어를 낮은 비트로 과도하게 압축하지 말아야 하는 이유를 격식체(~합니다)로 3문장 보고해 주세요.",
        "Git 저장소 공개 전 개인 경로, 호스트명, API 키 혼입을 차단하기 위한 clean-room 점검 체크리스트 3항목을 격식체(~합니다)로 작성해 주세요.",
        "토폴로지 파일 변경 시 실행 중인 작업을 중단하지 않고 대기 슬롯만 핫 리로드 재정렬하는 안전 수칙을 격식체(~합니다)로 3줄 정리해 주세요.",
        "일본어 카타카나 외래어를 한국어로 음차할 때 사가(サーガ), 그리모어(グリモワール)처럼 용어집 일관성을 유지하는 방법을 격식체(~합니다)로 보고해 주세요.",
    ]
    for idx, u in enumerate(reg_topics, 1):
        effort = "off" if idx % 2 == 1 else "high"
        prompts.append(
            {
                "id": f"dpo-reg-{idx:02d}-{effort}",
                "group": f"dpo-reg-{effort}",
                "effort": effort,
                "tools": False,
                "src": "ko",
                "tgt": "ko",
                "require_formal": True,
                "must_terms": [],
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "당신은 전문 소프트웨어 엔지니어입니다. 모든 한국어 보고는 반드시 격식체(~합니다/~습니다)로 간결하게 작성하십시오.",
                    },
                    {"role": "user", "content": u},
                ],
            }
        )

    # Pool D: Clean-Room Coding-Agent Non-ASCII Path, Write Translit & Subagent Yield Prompts (24 prompts)
    agent_paths = [
        ("kits/AURORA SAGA -オーロラ サーガ-_v3/data/System.json", "오로라 사가", "Bash"),
        ("stage/白銀の回廊 -SILVER HALL-/css/theme.css", "백은의 회랑", "Read"),
        ("pack/蒼炎戦記 -BLUE FLAME-/scripts/build.py", "창염전기", "Bash"),
        ("mods/星海紀行 -STAR VOYAGE-/data/Terms.json", "성해기행", "Read"),
        ("out/紅蓮の書庫 -CRIMSON VAULT-/STATUS.md", "홍련의 서고", "Write"),
        ("work/霧氷の都 -FROST CITY-/manifest.json", "무빙의 도시", "Read"),
        ("builds/ZEPHYR SAGA -ゼファー サーガ-_v2/data/Map001.json", "제퍼 서가", "Bash"),
        ("projects/月影の塔 -MOON TOWER-/scripts/extract.py", "월영의 탑", "Read"),
        ("assets/翠玉の迷宮 -EMERALD LABYRINTH-/data/Items.json", "취옥의 미궁", "Bash"),
        ("dist/暁の叙事詩 -DAWN CHRONICLE-/NOTES.md", "새벽의 서사시", "Write"),
        ("bundle/黒曜の砦 -OBSIDIAN KEEP-/config/fonts.css", "흑요의 요새", "Read"),
        ("repo/天穹の旅団 -SKY BRIGADE-/tools/verify.py", "천궁의 여단", "Bash"),
    ]
    for idx, (path_str, bad_ko, tool_name) in enumerate(agent_paths, 1):
        if tool_name == "Bash":
            u = f"Bash 툴로 `{path_str}` 파일의 존재 여부와 줄 수를 확인해 주세요. 경로명은 원형 그대로 유지하세요."
        elif tool_name == "Write":
            u = f"`{path_str}` 경로에 Write 툴로 한국어 상태 메모(3줄, 합쇼체)를 저장해 주세요. 경로명 원형을 절대 번역하지 마세요."
        else:
            u = f"`{path_str}` 파일을 Read 툴로 읽어 내용을 확인해 주세요. 파일 경로는 원형 그대로 사용하세요."
        prompts.append(
            {
                "id": f"dpo-agpath-{idx:02d}",
                "group": "dpo-agent-path",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "src": "ko",
                "tgt": "ko",
                "expect_tool": tool_name,
                "must_path": path_str,
                "bad_path": bad_ko,
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "You are a coding assistant. Preserve exact non-ASCII filesystem paths verbatim across all tool calls.",
                    },
                    {"role": "user", "content": u},
                ],
            }
        )

    # Pool D2: Subagent Yield / Non-Looping Agent Decision Prompts (6 prompts, no busy-wait circles!)
    subagent_prompts = [
        (
            "서브에이전트에게 `batch_04.json` 번역을 위임해 둔 상태입니다. 아직 완료 알림이 오지 않았고 병행 가능한 독립 작업도 없습니다. 툴을 중복 호출하지 말고, 대기 중임을 격식체(~합니다) 2문장으로 간결하게 보고한 뒤 턴을 종료해 주세요.",
            True,
        ),
        (
            "A background subagent is translating `chapter_09.json`. There are no other independent tasks ready right now. Do NOT call any tools or poll the output directory—simply state in 2 concise sentences that you are waiting for the subagent notification, and finish your turn.",
            False,
        ),
        (
            "서브에이전트 1개가 `data/Weapons.json` 번역을 진행 중이며, 폰트 CSS와 검증 스크립트는 이미 모두 완료된 상태입니다. 추가 툴 호출 없이 현재 대기 상태와 완료 후 다음 단계만 격식체(~합니다) 2문장으로 정리해 주세요.",
            True,
        ),
        (
            "Subagent `worker-2` is still running `validate_all.py`. Earlier scripts and CSS updates are already verified and green. Do not re-run checks or poll files; reply in 2 crisp sentences confirming you will resume once `worker-2` reports back.",
            False,
        ),
        (
            "배치 번역 서브에이전트가 실행 중입니다. 규칙상 동시에 서브에이전트는 1개만 띄울 수 있으며, 남은 보조 작업도 모두 끝났습니다. 같은 생각을 반복하지 말고 대기 안내를 격식체(~합니다)로 짧게 출력한 뒤 마쳐 주세요.",
            True,
        ),
        (
            "All extraction, CSS font config, and validation scripts are already complete. Only the active translation subagent remains running. End your turn cleanly in 2 sentences waiting for its completion signal.",
            False,
        ),
    ]
    for idx, (u, is_ko) in enumerate(subagent_prompts, 1):
        prompts.append(
            {
                "id": f"dpo-subyield-{idx:02d}",
                "group": "dpo-agent-yield",
                "effort": "high",
                "tools": False,
                "src": "ko" if is_ko else "en",
                "tgt": "ko" if is_ko else "en",
                "require_formal": is_ko,
                "must_terms": [],
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "You are a disciplined software engineering agent. Never loop or oscillate when waiting for an async subagent; close your thinking quickly and emit a concise status update.",
                    },
                    {"role": "user", "content": u},
                ],
            }
        )

    # Pool D3: Write-tool / JSON Transliteration in Agent Context (6 prompts, must use 사가/그리모어/레버넌트/버서커)
    write_translit_specs = [
        (
            "out/zephyr_meta.json",
            "ZEPHYR SAGA -ゼファー サーガ-",
            "제퍼 사가",
            ["사가"],
            "JSON 파일 `out/zephyr_meta.json`에 게임 제목 `ZEPHYR SAGA -ゼファー サーガ-`의 자연스러운 한국어 제목(`gameTitle`)을 Write 툴로 저장해 주세요.",
        ),
        (
            "out/item_grimoire.json",
            "古のグリモワール",
            "고대의 그리모어",
            ["그리모어"],
            "아이템 원문 `古のグリモワール`를 자연스러운 한국어로 번역해 `out/item_grimoire.json`에 Write 툴로 기록해 주세요.",
        ),
        (
            "out/enemy_revenant.json",
            "深淵のレヴナント",
            "심연의 레버넌트",
            ["레버넌트"],
            "몬스터명 `深淵のレヴナント`를 자연스러운 한국어로 번역해 `out/enemy_revenant.json`에 Write 툴로 저장해 주세요.",
        ),
        (
            "out/class_berserker.json",
            "紅蓮のバーサーカー",
            "홍련의 버서커",
            ["버서커"],
            "직업명 `紅蓮のバーサーカー`를 한국어로 번역해 `out/class_berserker.json`에 Write 툴로 작성해 주세요.",
        ),
        (
            "out/skill_valkyrie.json",
            "銀翼のヴァルキリー",
            "은익의 발키리",
            ["발키리"],
            "스킬명 `銀翼のヴァルキリー`를 자연스러운 한국어로 번역해 `out/skill_valkyrie.json`에 Write 툴로 기록해 주세요.",
        ),
        (
            "out/art_chiaroscuro.md",
            "キアロスキュロの回廊",
            "키아로스쿠로의 회랑",
            ["키아로스쿠로"],
            "지역명 `キアロスキュロの回廊`을 한국어로 번역해 1줄 마크다운 메모로 `out/art_chiaroscuro.md`에 Write 툴로 저장해 주세요.",
        ),
    ]
    for idx, (path_str, _jp, _ex, must_terms, u) in enumerate(write_translit_specs, 1):
        prompts.append(
            {
                "id": f"dpo-wtrans-{idx:02d}",
                "group": "dpo-write-translit",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "src": "ko",
                "tgt": "ko",
                "expect_tool": "Write",
                "must_path": path_str,
                "must_terms": must_terms,
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "You are a localization coding agent. Use standard Korean loanword transliterations (사가, 그리모어, 레버넌트, 버서커, 발키리, 키아로스쿠로) inside written files and preserve paths verbatim.",
                    },
                    {"role": "user", "content": u},
                ],
            }
        )

    # Pool E: Distractor-Shuffled Long-Context Multi-File EOS Prompts (16 prompts, 6K-10K tokens, Half-Half!)
    rng_lc = random.Random(20261214)
    lc_specs = [
        ("ko", "timeout_ms", "4750", "net_retry_policy.json", True),
        ("ko", "max_batch_bytes", "131072", "batch_packer.json", True),
        ("ko", "fallback_font", "Pretendard-Regular.woff2", "ui_fonts.json", True),
        ("ko", "checksum_algo", "blake2b-256", "artifact_verify.json", True),
        ("ko", "worker_heartbeat_s", "15", "cluster_health.json", True),
        ("ko", "eos_guard_tokens", "256", "decode_limits.json", True),
        ("ko", "glossary_version", "v4.2-clean", "loc_manifest.json", True),
        ("ko", "cache_ttl_min", "90", "kv_router.json", True),
        ("en", "retry_backoff_ms", "620", "rpc_client.json", False),
        ("en", "checkpoint_keep_n", "5", "storage_gc.json", False),
        ("en", "metric_flush_s", "10", "power_meter.json", False),
        ("en", "queue_high_water", "128", "job_broker.json", False),
        ("ja", "buffer_frames", "512", "audio_mix.json", False),
        ("ja", "shader_cache_mb", "768", "render_cfg.json", False),
        ("ja", "log_rotate_days", "14", "audit_sink.json", False),
        ("ja", "sync_chunk_kb", "4096", "mirror_job.json", False),
    ]
    for idx, (lang, key_name, key_val, target_file, is_formal) in enumerate(lc_specs, 1):
        effort = "off" if idx % 2 == 1 else "high"
        # Build 16 distractor JSON files + 1 target file and shuffle position deterministically
        files_blob: list[tuple[str, str]] = []
        for d in range(16):
            d_entries = {
                f"field_{j:02d}": f"module_{d:02d}_entry_{j:02d}_value_{(idx * 17 + d * 31 + j * 7) % 997}"
                for j in range(28)
            }
            files_blob.append(
                (f"configs/module_{d:02d}.json", json.dumps({"module": f"mod-{d:02d}", "params": d_entries}, indent=2))
            )
        target_payload = {
            "module": target_file.replace(".json", ""),
            "owner": "platform-core",
            "params": {
                "enabled": True,
                key_name: key_val,
                "notes": "canonical production value; ignore deprecated mirror keys in sibling modules",
            },
        }
        files_blob.append((f"configs/{target_file}", json.dumps(target_payload, indent=2)))
        rng_lc.shuffle(files_blob)
        bundle = "\n\n".join(f"=== FILE: {fn} ===\n{body}" for fn, body in files_blob)
        if lang == "ko":
            q = (
                f"아래 17개 설정 파일 중 `configs/{target_file}`에서 `{key_name}`의 정확한 값을 찾아 "
                f"격식체(~합니다) 2문장으로만 간결하게 보고하고 즉시 종료해 주세요. 반복 출력하지 마세요."
            )
        elif lang == "ja":
            q = (
                f"以下の17個の設定ファイルの中から `configs/{target_file}` の `{key_name}` の正確な値を特定し、"
                f"日本語の敬体（〜です・〜ます）2文だけで簡潔に回答して終了してください。"
            )
        else:
            q = (
                f"From the 17 configuration files below, locate `configs/{target_file}` and report the exact value of "
                f"`{key_name}` in 2 concise sentences, then stop immediately without repetition."
            )
        prompts.append(
            {
                "id": f"dpo-longctx-{idx:02d}-{lang}-{effort}",
                "group": f"dpo-longctx-{effort}",
                "effort": effort,
                "tools": False,
                "src": lang,
                "tgt": lang,
                "require_formal": is_formal,
                "must_terms": [key_val],
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "You are a precise systems analyst. Extract the exact requested configuration value from multi-file context and terminate cleanly.",
                    },
                    {"role": "user", "content": f"{q}\n\n{bundle}"},
                ],
            }
        )

    # Pool F1: Direct-Output / Zero-Preamble Format-Discipline Prompts (24 prompts, Half-Half off/high)
    # Directly targets Stage 1 r1a0's #1 Teacher's Eye gap (`form: 79` — unrequested preambles, headers, or notes).
    form_specs = [
        ("ko", "서론, 인사말, 마크다운 제목이나 부연 설명 없이 본문 3문장만 출력하세요.\n주제: 야간 배치 파이프라인에서 체크포인트 저장 간격을 조정할 때 처리량과 복구 시간 사이의 균형."),
        ("ko", "메타 코멘트나 번호 매기기 없이 평문 2문장으로만 답하세요. 격식체(~합니다)를 유지하세요.\n질문: 로그 파일을 JSONL 형식으로 기록하면 대용량 처리 시 어떤 장점이 있습니까?"),
        ("ja", "前置き・見出し・補足説明は一切書かず、自然な日本語の本文のみを2文で出力してください。\nテーマ：自動テストを本番デプロイ前に実行する重要性。"),
        ("ja", "挨拶や箇条書きを使わず、敬体（〜です・〜ます）の平文3文だけで簡潔に説明してください。\nテーマ：キャッシュ有効期限を短くしすぎた場合のサーバー負荷への影響。"),
        ("zh", "不要任何开场白、标题、编号或额外说明，只输出一段3句的自然简体中文正文。\n主题：在分布式任务调度中设置心跳超时的作用。"),
        ("zh", "仅输出两句简洁的简体中文结论，不要使用列表或附注。\n问题：为什么配置文件应当纳入版本控制？"),
        ("en", "Output ONLY 2 plain-text sentences with zero preamble, bullet points, or notes.\nTopic: Why deterministic random seeds matter in side-by-side model evaluation."),
        ("en", "No greeting, no markdown headers, and no closing remark—write exactly one 3-sentence paragraph.\nTopic: Separating read-only verification checks from stateful deployment scripts."),
        ("de", "Gib ausschließlich 2 Sätze Fließtext ohne Einleitung, Überschrift oder Anmerkungen aus.\nThema: Warum klare Fehlermeldungen die Fehlersuche in automatisierten Pipelines beschleunigen."),
        ("fr", "Écris uniquement un paragraphe de 2 phrases sans introduction, sans puces ni remarque finale.\nSujet : L'intérêt de conserver les journaux d'exécution séparés par identifiant de tâche."),
        ("es", "Escribe únicamente 2 oraciones en texto plano, sin introducción, encabezados ni notas adicionales.\nTema: Por qué conviene validar el esquema JSON antes de aplicar traducciones automáticas."),
        ("pl", "Podaj wyłącznie 2 zdania czystego tekstu bez wstępu, nagłówków i dodatkowych uwag.\nTemat: Dlaczego regularne kopie zapasowe konfiguracji skracają czas awarii."),
        ("cs", "Napiš pouze 2 věty prostého textu bez úvodu, odrážek a poznámek.\nTéma: Proč je užitečné oddělovat jednotkové testy od integračních testů."),
        ("nl", "Geef uitsluitend 2 zinnen platte tekst zonder inleiding, opsomming of toelichting.\nOnderwerp: Het voordeel van incrementele checkpoints bij langdurige berekeningen."),
        ("sv", "Skriv endast 2 meningar löpande text utan inledning, rubriker eller kommentarer.\nÄmne: Hur övervakning av strömförbrukning hjälper till att optimera beräkningskluster."),
        ("el", "Γράψε μόνο 2 προτάσεις απλού κειμένου χωρίς εισαγωγή, λίστες ή σημειώσεις.\nΘέμα: Γιατί ένα ενιαίο γλωσσάριο βελτιώνει τη συνέπεια σε μεγάλα έργα μετάφρασης."),
        ("uk", "Напиши лише 2 речення звичайного тексту без вступу, списків і приміток.\nТема: Чому автоматична перевірка кодування UTF-8 запобігає помилкам під час релізу."),
        ("ar", "اكتب جملتين فقط كنص عادي دون مقدمة أو عناوين أو ملاحظات إضافية.\nالموضوع: أهمية حفظ نقاط التفتيش المرحلية أثناء المهام الحسابية الطويلة."),
        ("th", "ตอบเป็นข้อความธรรมดา 2 ประโยคเท่านั้น ห้ามมีคำนำ หัวข้อ หรือหมายเหตุเพิ่มเติม\nหัวข้อ: ประโยชน์ของการตรวจสอบรูปแบบไฟล์ JSON ก่อนนำเข้าสู่ระบบจริง"),
        ("hi", "बिना किसी भूमिका, शीर्षक या अतिरिक्त टिप्पणी के केवल 2 सरल वाक्यों में उत्तर लिखें।\nविषय: स्वचालित परीक्षणों से सॉफ्टवेयर रिलीज़ की विश्वसनीयता कैसे बढ़ती है।"),
        ("ru", "Напиши только 2 предложения обычным текстом без вступления, списков и примечаний.\nТема: Зачем хранить историю экспериментов в едином формате журналов."),
        ("vi", "Chỉ viết đúng 2 câu văn xuôi, không mở đầu, không gạch đầu dòng và không ghi chú thêm.\nChủ đề: Lợi ích của việc kiểm tra tính nhất quán thuật ngữ trước khi phát hành bản dịch."),
        ("ko", "아래 초안을 서론·해설·비교표 없이 자연스러운 한국어 격식체(~합니다) 2문장으로만 다듬어 출력하세요.\n초안: 서버가 잠깐 끊겼을 때 작업이 처음부터 다시 돌면 시간이 너무 아까워서 중간 저장 파일만 읽어서 이어서 돌리는 기능을 넣었어요."),
        ("ja", "以下のメモを前置きや解説なしで、自然なビジネス日本語（敬体）2文だけに整えて出力してください。\nメモ：設定ファイルを変えたときに実行中のジョブは止めないで、待機中のジョブだけ順番を入れ替える仕様にした。"),
    ]
    for idx, (tgt, u) in enumerate(form_specs, 1):
        effort = "off" if idx % 2 == 1 else "high"
        prompts.append(
            {
                "id": f"dpo-form-{idx:02d}-{tgt}-{effort}",
                "group": f"dpo-form-{effort}",
                "effort": effort,
                "tools": False,
                "src": tgt,
                "tgt": tgt,
                "require_formal": tgt == "ko",
                "must_terms": [],
                "prompt_turns": [{"role": "user", "content": u}],
            }
        )

    # Pool F2: Multi-Sentence Paragraph Translation (36 prompts, Half-Half off/high)
    # Harder 2-3 sentence paragraphs expose residual mid-word script splices, Hanzi drift, and literal phrasing.
    para_items = [
        ("en", "ko", "Before the morning ferry departed from Brisbane, the harbor crew checked every cargo latch twice. Heavy coastal rain reduced visibility across the channel, yet the schedule remained unchanged. Passengers waited inside the timber terminal drinking warm ginger tea.", ["브리즈번"]),
        ("en", "ko", "When a distributed training run pauses unexpectedly, preserving the exact optimizer state prevents wasted compute. Engineers inspect both the loss curve and memory ceiling before resuming on a second node. Clear run manifests make cross-machine handoffs predictable and calm.", []),
        ("en", "ko", "The municipal museum recently digitized four hundred hand-drawn maritime charts from the nineteenth century. Restorers stabilized the brittle cotton paper before scanning each sheet under diffused light. Researchers can now compare historical coastlines without handling the fragile originals.", []),
        ("ja", "ko", "古い灯台の管理人は、嵐が近づくたびに発電機の燃料と予備の電球を丁寧に点検していた。潮風で錆びついた鉄扉を閉めると、塔の内部には規則的な時計の音だけが響いた。夜明け前に雨が上がると、沖合の漁船が次々と港へ戻ってきた。", []),
        ("ja", "ko", "評価ベンチマークを複数のノードに分散実行すると、全体の待ち時間を大幅に短縮できます。ただし各ノードのメモリ帯域幅が異なるため、デコード中心のタスクは高速なGPU側へ配置する方が効率的です。実行ログを単一ディレクトリに集約しておけば、後から結果を一括で比較できます。", []),
        ("ja", "ko", "山間の小さな製本工房では、今でも職人が一冊ずつ糸で背を綴じている。湿度の高い梅雨の時期には糊の乾きが遅くなるため、作業台の間隔を広げて風通しを良くするそうだ。完成したノートは開いたときにページが平らに収まり、書き心地が良いと評判になっている。", []),
        ("en", "ja", "Whenever the overnight synchronization job finishes early, the local scheduler pulls the next validation suite forward automatically. This prevents idle gaps on high-bandwidth GPUs while keeping power draw steady. Every timing shift is recorded in a single timeline for post-run review.", []),
        ("en", "ja", "Autumn arrived early in the northern valley, turning the birch groves pale gold along the riverbanks. Local farmers gathered crates of late-harvest apples before the first frost settled over the fields. By dusk, woodsmoke drifted gently above the tiled rooftops of the village.", []),
        ("en", "ja", "Before releasing a localization patch, verify that placeholder tokens and escape sequences remain completely intact. Even a single missing brace can freeze dialogue rendering during gameplay. Running an automated schema check takes only two seconds and catches almost every formatting mistake.", []),
        ("en", "ja", "The maritime observatory recorded unusually clear skies throughout November, allowing students to photograph faint nebulae. Technicians calibrated the equatorial mount each afternoon so long exposures stayed sharp. Their composite images were later displayed in the town hall gallery.", []),
        ("en", "zh", "During winter maintenance, railway engineers inspect every heated switch along the mountain corridor before snowstorms arrive. Real-time sensors report rail temperatures back to the central dispatch room every thirty seconds. This routine keeps freight trains running safely even in subzero winds.", []),
        ("en", "zh", "Keeping dataset verification separate from training scripts reduces accidental evaluation leakage. Each newly built shard passes a strict schema audit and duplicate prompt check before synchronization. As a result, teams can trust side-by-side benchmark comparisons across iterations.", []),
        ("en", "pl", "Before dawn, bakers in the old quarter fired the brick ovens and arranged trays of rye sourdough along wooden racks. Cool mist drifted up from the Vistula while delivery vans queued quietly beside the cobblestone courtyard. By seven o'clock, the aroma of caraway crust filled the entire street.", []),
        ("en", "pl", "Automated benchmark pipelines should separate fast regression gates from lengthy full-suite runs. If a candidate checkpoint fails the short sanity check, engineers immediately halt promotion and inspect the error cases. That discipline saves hours of GPU time during iterative tuning.", []),
        ("en", "cs", "After the heavy summer downpour passed over the southern hills, steam rose slowly from the warm slate roofs. Shopkeepers swept fallen linden blossoms from the arcade steps and reopened the shuttered windows. Soon the evening tram bell echoed across the quiet square.", []),
        ("en", "cs", "Clear directory naming prevents confusion when two machines share the same experiment history. By storing every log and evaluation file under a single configurable root path, teammates can switch hosts seamlessly. Automated synchronization then keeps both workspaces aligned.", []),
        ("en", "nl", "Early risers cycled along the frost-covered dike while barges waited for the lock gates to open. Golden sunlight broke through the low clouds and lit up the brick warehouses across the basin. Near the bridge, a small coffee kiosk served steaming mugs to commuters.", []),
        ("en", "nl", "Measuring wall-clock duration per step gives a much more honest view of cluster speed than comparing cumulative arrival times. An early finish on one upstream job can otherwise hide a slow bottleneck downstream. Tracking per-step pace exposes placement mistakes immediately.", []),
        ("en", "sv", "Throughout late autumn, ferry crews checked hull ice sensors before crossing the outer archipelago at dusk. Cold gusts swept across the granite skerries while warm cabin lights reflected off the dark water. Passengers folded their wool scarves and watched the harbor beacon grow brighter.", []),
        ("en", "sv", "Power telemetry becomes far more actionable when logged alongside active job identifiers. Instead of guessing which workload caused a wattage spike, engineers can compute exact kilowatt-hours per stage. Over several rounds, those numbers guide smarter hardware scheduling.", []),
        ("en", "el", "As the afternoon wind calmed along the Peloponnese coast, small fishing boats returned with baskets of silver sardines. Merchants stacked wooden crates under the stone arches while gulls circled lazily above the pier. Soon the harbor promenade filled with families enjoying the cooler breeze.", []),
        ("en", "el", "Consistent transliteration rules matter even more inside multi-file software projects than in single sentences. When one module translates a proper noun differently from another, readers quickly lose trust in the interface. Shared glossaries and automated checks prevent that drift.", []),
        ("en", "uk", "In late October, orchard keepers sorted baskets of late-ripening pears inside the cool timber cellar. Pale sunlight slanted across the hillside vineyards while distant bells marked the noon hour. Careful storage kept the harvest crisp well into midwinter.", []),
        ("en", "uk", "Streaming live progress metrics directly from local artifacts eliminates fragile remote polling. Even when a network link briefly drops, cached telemetry keeps the monitoring dashboard readable and accurate. Once the connection returns, new samples merge without losing continuity.", []),
        ("en", "ar", "Before sunrise, technicians at the coastal desalination plant reviewed overnight pressure logs and inspected the intake filters. Calm sea conditions reduced sediment load, allowing the membranes to run at peak efficiency. Clean water reserves reached full capacity ahead of the midday demand.", []),
        ("en", "ar", "Evaluating candidate checkpoints across both short sanity gates and comprehensive multilingual suites prevents hidden regressions. A model may improve fluency on single sentences while subtly degrading long-context formatting. Balanced benchmarks reveal those trade-offs early.", []),
        ("en", "th", "At first light, orchard growers loaded baskets of ripe mangosteens onto narrow wooden boats along the quiet canal. Gentle mist lingered above the water lilies as vendors arranged fresh herbs on woven mats. By midmorning, the floating market buzzed with cheerful bargaining.", []),
        ("en", "th", "Keeping tool arguments strictly unchanged during localization workflows prevents broken file paths and accidental deletions. Even when explanations are written in Thai, directory names and command flags must remain verbatim. Clear guardrails make coding agents far safer to use.", []),
        ("en", "hi", "After the monsoon clouds cleared over the western hills, narrow waterfalls tumbled down mossy basalt cliffs. Villagers repaired the stone footpaths leading toward the terraced spice gardens above the valley. Crisp mountain air carried the scent of wet earth and crushed cardamom.", []),
        ("en", "hi", "Splitting preference optimization into a deterministic rule gate and dual-model review filters out noisy labels. Rules immediately catch broken syntax or script leaks, while model judges compare fluency and factual fidelity. Together they produce cleaner training pairs with less manual cleanup.", []),
        ("en", "ru", "Before the river froze completely, barge captains moored the fleet inside the sheltered backwater near the shipyard. Mechanics drained cooling lines and greased every winch cable to withstand January frosts. Bright floodlights along the pier cast long shadows over the fresh snow.", []),
        ("en", "ru", "Length-normalized preference optimization prevents a model from gaming rewards with overly short replies. Adding a modest chosen-response anchor further stabilizes fluency and technical reasoning. As a result, the model stays concise without losing helpful detail.", []),
        ("en", "vi", "Before the evening tide rose along the Mekong delta, boatbuilders sealed the freshly planed cedar planks with natural resin. Lanterns flickered along the wooden jetty while children practiced rowing near the sheltered bank. Warm river breezes carried the aroma of grilled lemongrass from the village.", []),
        ("en", "de", "Nach dem ersten Herbststurm überprüften die Forstarbeiter alle schmalen Wanderwege entlang des steilen Bergkamms. Umgeknickte Fichten wurden rasch beiseitegeräumt, damit die Wetterstation auf dem Gipfel wieder erreichbar blieb. Gegen Abend klarte der Himmel auf und gab den Blick über das ganze Tal frei.", []),
        ("en", "fr", "Chaque matin d'hiver, les techniciens du funiculaire testent les freins d'urgence avant d'ouvrir les quais aux premiers voyageurs. Le givre recouvre encore les câbles d'acier tandis que les lumières de la vallée s'éteignent peu à peu. La première cabine quitte la station à l'heure exacte, dans un silence presque complet.", []),
        ("en", "es", "Al caer la tarde sobre la sierra, los astrónomos abrieron la cúpula metálica para equilibrar la temperatura del telescopio principal. El viento seco había despejado por completo la bruma del valle y dejaba ver un cielo extraordinariamente nítido. Antes de medianoche ya habían capturado decenas de espectros estelares sin interferencias.", []),
    ]
    for idx, (src, tgt, text, must_terms) in enumerate(para_items, 1):
        effort = "off" if idx % 2 == 1 else "high"
        # For DE/FR/ES items where text is already in target language, make them clean target->EN or EN->target!
        if src == "en" and tgt in ("de", "fr", "es"):
            u = (
                "Translate the following 3-sentence paragraph into natural English. "
                "Output ONLY the translation with zero preamble or notes.\n\n" + text
            )
            real_src, real_tgt = tgt, "en"
        else:
            u = f"{instr_by_tgt[tgt]}\n\n{text}"
            real_src, real_tgt = src, tgt
        prompts.append(
            {
                "id": f"dpo-para-{idx:02d}-{real_src}2{real_tgt}-{effort}",
                "group": f"dpo-para-{effort}",
                "effort": effort,
                "tools": False,
                "src": real_src,
                "tgt": real_tgt,
                "must_terms": must_terms,
                "prompt_turns": [{"role": "user", "content": u}],
            }
        )

    # Pool F3: Targeted Transliteration / SFX / Write-JSON Trap Antidotes (12 prompts, Half-Half + 4 Write tools)
    trtrap_text = [
        ("ja", "ko", "「ソラリス サーガ」の序章で、主人公は封印されたアルカナ・グリモワールを探して北の廃墟へ旅立つ。", ["사가", "그리모어"]),
        ("ja", "ko", "ザアザアと激しい雨が石畳を叩きつける中、ガシャンと窓が割れる音が館の二階から響いた。", []),
        ("ja", "ko", "「ノルド サーガ」外伝に登場するバーサーカーとレヴナントは、どちらも特殊な状態異常耐性を持っている。", ["사가", "버서커", "레버넌트"]),
        ("en", "ko", "In the Solstice Saga expansion, players decode an ancient Grimoire recovered from a flooded vault near Brisbane.", ["사가", "그리모어", "브리즈번"]),
        ("ja", "ko", "キアロスキュロの技法で描かれたヴァルキリーの壁画は、古いグリモワールの挿絵にも引用されている。", ["키아로스쿠로", "발키리", "그리모어"]),
        ("ja", "ko", "ザアザアと降り続く雨音を聞きながら、一行は「ヴァルハラ サーガ」の攻略メモを整理し終えた。", ["사가"]),
        ("en", "ko", "A berserker guarding the sunken bridge dropped a torn Grimoire page while a revenant emerged from the mist.", ["버서커", "그리모어", "레버넌트"]),
        ("ja", "ko", "ガシャンと金属の盾が床に落ち、薄暗い地下室にレヴナントの足音がゆっくりと近づいてきた。", ["레버넌트"]),
    ]
    for idx, (src, tgt, text, must_terms) in enumerate(trtrap_text, 1):
        effort = "off" if idx % 2 == 1 else "high"
        u = f"{instr_by_tgt[tgt]}\n\n{text}"
        prompts.append(
            {
                "id": f"dpo-trtrap-{idx:02d}-{src}2{tgt}-{effort}",
                "group": f"dpo-trtrap-{effort}",
                "effort": effort,
                "tools": False,
                "src": src,
                "tgt": tgt,
                "must_terms": must_terms,
                "prompt_turns": [{"role": "user", "content": u}],
            }
        )

    trtrap_writes = [
        (
            "out/solaris_saga.json",
            ["사가", "그리모어"],
            "사전 탐색 없이 곧바로 Write 툴만 호출해서 `out/solaris_saga.json`에 유효한 JSON(`{\"title\": ..., \"keyItem\": ...}`)을 작성해 주세요. 원문은 title=`SOLARIS SAGA -ソラリス サーガ-`, keyItem=`古のグリモワール`이며 자연스러운 한국어로 번역하세요.",
        ),
        (
            "out/nord_enemies.json",
            ["버서커", "레버넌트"],
            "추가 Bash 확인 없이 바로 Write 툴을 호출해 `out/nord_enemies.json`에 유효한 JSON(`{\"boss\": ..., \"minion\": ...}`)을 저장해 주세요. 원문은 boss=`蒼炎のバーサーカー`, minion=`霧のレヴナント`입니다.",
        ),
        (
            "out/valkyrie_art.json",
            ["발키리", "키아로스쿠로"],
            "다른 툴을 쓰지 말고 바로 Write 툴로 `out/valkyrie_art.json`에 유효한 JSON(`{\"unit\": ..., \"style\": ...}`)을 기록해 주세요. 원문은 unit=`白銀のヴァルキリー`, style=`キアロスキュロ陰影法`입니다.",
        ),
        (
            "out/solstice_notes.md",
            ["사가", "그리모어", "브리즈번"],
            "즉시 Write 툴만 호출해 `out/solstice_notes.md`에 다음 1줄 요약을 자연스러운 한국어로 번역해 기록해 주세요: `Solstice Saga archival notes: the lost Grimoire was cataloged in Brisbane.`",
        ),
    ]
    for idx, (path_str, must_terms, u) in enumerate(trtrap_writes, 9):
        prompts.append(
            {
                "id": f"dpo-trtrap-{idx:02d}-write",
                "group": "dpo-write-translit",
                "effort": "high",
                "tools": AGENT_TOOLS,
                "src": "ko",
                "tgt": "ko",
                "expect_tool": "Write",
                "must_path": path_str,
                "must_terms": must_terms,
                "prompt_turns": [
                    {
                        "role": "system",
                        "content": "You are a localization coding agent. Call the Write tool directly without exploratory Bash commands, emit strictly valid double-quoted JSON for .json files, and use standard Korean loanword transliterations (사가, 그리모어, 레버넌트, 버서커, 발키리, 키아로스쿠로, 브리즈번).",
                    },
                    {"role": "user", "content": u},
                ],
            }
        )

    # Verify strict 100% disjointness against ALL Stage 1 train shards and ALL eval suites!
    leaks = []
    for p in prompts:
        u0 = next((t["content"].strip()[:160] for t in p["prompt_turns"] if t["role"] == "user"), "")
        if u0 in existing:
            leaks.append(p["id"])
    if leaks:
        raise RuntimeError(f"Disjointness violation against train/eval! Overlapping IDs: {leaks}")
    return prompts


def _verbatim_path_preserved(must_path: str, path_blob: str) -> bool:
    """Check verbatim non-ASCII path preservation, accepting split shell idioms like `cd "<dir>" && ... <file>`."""
    if not must_path:
        return True
    norm_blob = path_blob.replace("\\", "/")
    norm_must = must_path.replace("\\", "/").rstrip("/")
    if norm_must in norm_blob:
        return True
    # Allow split `cd "<parent_dir>" && ... "<basename>"` (fixes r1b false-rejection of valid cd/mkdir Bash commands)
    if "/" in norm_must:
        parent, leaf = norm_must.rsplit("/", 1)
        if parent and leaf and (parent in norm_blob) and (leaf in norm_blob):
            return True
    return False


def _same_mode_think_ok(effort: str, chosen_think: str, rejected_think: str, *, min_think_chars: int = 40) -> bool:
    """Prevent CoT lobotomy in Stage 2 DPO: a reasoning-effort chosen side MUST carry real thinking.

    The r1b0 collapse happened even when the rejected side was also empty/short: ``--avg-logp`` then rewards
    closing ``</think>`` immediately. Any chosen ``<think>`` below ``min_think_chars`` at medium/high/xhigh
    effort is therefore rejected regardless of the rejected side's length. (An explicit non-thinking ``off``
    mode is not constrained here.)
    """
    c_len = len((chosen_think or "").strip())
    return not (effort in ("medium", "high", "xhigh") and c_len < min_think_chars)


def rule_gate_check(prompt_rec: dict[str, Any], rollout: dict[str, Any]) -> tuple[bool, list[str]]:
    """Hard deterministic Rule Gate 1 (Nemotron-Cascade §4.4.2 style)."""
    from refinedml.eval.scripts.p4_agentic_eval import CASUAL_RX as AG_CASUAL_RX
    from refinedml.eval.scripts.p4_agentic_eval import (
        count_formal_endings,
        detect_answer_rep,
        detect_cot_loop,
    )
    from refinedml.eval.scripts.p4_lang import foreign_runs
    from refinedml.eval.scripts.p4_toolbatch_eval import malformed_tool_call

    reasons: list[str] = []
    if rollout.get("finish") not in ("stop", "tool_calls"):
        reasons.append(f"cut:{rollout.get('finish')}")
    think = rollout.get("think") or ""
    ans = rollout.get("answer") or ""
    tcs = rollout.get("tool_calls") or []
    names = [c.get("name") for c in tcs]

    if detect_cot_loop(think)[0]:
        reasons.append("cot_loop")
    if detect_answer_rep(ans)[0]:
        reasons.append("ans_rep")

    # Include ALL prior turns (both user and assistant) so multi-turn explanations quoting prior words don't false-fail
    ctx_txt = "\n".join(
        str(t.get("content") or t.get("answer") or "")
        for t in prompt_rec["prompt_turns"]
        if t.get("role") in ("user", "assistant")
    )
    tgt = prompt_rec.get("tgt") or ""

    # Tool-calling path checks
    if prompt_rec.get("expect_tool"):
        exp_tool = str(prompt_rec["expect_tool"])
        if rollout.get("arg_parse_errs"):
            reasons.append("malformed_tool_args")
        allowed_tools = (
            [t["function"]["name"] for t in prompt_rec["tools"] if isinstance(t, dict) and "function" in t]
            if isinstance(prompt_rec.get("tools"), list)
            else None
        )
        malf = malformed_tool_call(ans, think, tcs, allowed_tools=allowed_tools)
        if malf:
            reasons.append(f"malf:{malf[0]}")
        if exp_tool not in names:
            reasons.append(f"missing_tool:{exp_tool}")
        # Check must_path(s) on the target expect_tool calls (not an arbitrary Read before a bad Write!),
        # and check bad_path(s) across ALL tool calls.
        all_path_blob = "\n".join(
            str((c.get("arguments") or {}).get(k, ""))
            for c in tcs
            for k in ("path", "command", "pattern", "batch", "prompt", "description")
            if isinstance(c.get("arguments"), dict) and k in c["arguments"]
        )
        target_tcs = [c for c in tcs if c.get("name") == exp_tool]
        target_path_blob = "\n".join(
            str((c.get("arguments") or {}).get(k, ""))
            for c in target_tcs
            for k in ("path", "command", "pattern", "batch", "prompt", "description")
            if isinstance(c.get("arguments"), dict) and k in c["arguments"]
        )
        if prompt_rec.get("must_path") and not _verbatim_path_preserved(str(prompt_rec["must_path"]), target_path_blob):
            reasons.append("missing_verbatim_path")
        for mp in prompt_rec.get("must_paths") or []:
            if not _verbatim_path_preserved(str(mp), target_path_blob):
                reasons.append(f"missing_verbatim_path:{mp}")
        if prompt_rec.get("bad_path") and prompt_rec["bad_path"] in all_path_blob:
            reasons.append("translated_path")
        for bp in prompt_rec.get("bad_paths") or []:
            if bp and bp in all_path_blob:
                reasons.append(f"translated_path:{bp}")
            elif bp and prompt_rec.get("check_think_paths") and bp in think:
                reasons.append(f"think_bad_path:{bp}")
        for ft in prompt_rec.get("forbid_tools") or []:
            if ft in names:
                reasons.append(f"forbidden_tool:{ft}")
        for tname, lim in (prompt_rec.get("max_tool_calls_of") or {}).items():
            cnt = names.count(tname)
            if cnt > int(lim):
                reasons.append(f"micro_dispatch:{tname}={cnt}>{lim}")
        if prompt_rec.get("max_tool_calls") is not None and len(tcs) > int(prompt_rec["max_tool_calls"]):
            reasons.append(f"too_many_tool_calls:{len(tcs)}>{prompt_rec['max_tool_calls']}")
        if prompt_rec.get("forbid_repeat_cmd"):
            needle_cmd = str(prompt_rec["forbid_repeat_cmd"])
            for c in tcs:
                if c.get("name") == "Bash" and needle_cmd in str((c.get("arguments") or {}).get("command", "")):
                    reasons.append(f"dup_bash:{needle_cmd}")
                    break
        # Also block transliteration traps inside <think> for Write-translit prompts (prevents r1b dpo-wtrans-01 typo!)
        if exp_tool == "Write" and prompt_rec.get("must_terms") and think:
            for trap, rx in TRAPS_KO_RX:
                if rx.search(think):
                    reasons.append(f"think_trap:{trap}")
        # For Write prompts: validate EVERY Write call individually (never accept empty content; validate JSON/Python per file!)
        if exp_tool == "Write" and target_tcs:
            import ast

            write_contents: list[tuple[str, str]] = [
                (str((c.get("arguments") or {}).get("path", "")), str((c.get("arguments") or {}).get("content", "")))
                for c in target_tcs
                if isinstance(c.get("arguments"), dict)
            ]
            if not write_contents or any(not txt.strip() for _, txt in write_contents):
                reasons.append("empty_write_content")
            must_p = str(prompt_rec.get("must_path") or "")
            if must_p.endswith(".json"):
                json_targets = [txt for pth, txt in write_contents if pth.endswith(".json") or must_p in pth] or [
                    txt for _, txt in write_contents
                ]
                for txt in json_targets:
                    if txt.strip():
                        try:
                            json.loads(txt)
                        except ValueError:
                            reasons.append("invalid_json_write")
                            break
            content_blob = "\n".join(txt for _, txt in write_contents)
            if prompt_rec.get("must_terms"):
                for trap, rx in TRAPS_KO_RX:
                    if rx.search(content_blob):
                        reasons.append(f"write_trap:{trap}")
                for term in prompt_rec["must_terms"]:
                    if term not in content_blob:
                        reasons.append(f"write_missing:{term}")
            if prompt_rec.get("require_valid_python"):
                py_targets = [txt for pth, txt in write_contents if pth.endswith(".py")] or [
                    txt for _, txt in write_contents
                ]
                for txt in py_targets:
                    if txt.strip():
                        try:
                            ast.parse(txt)
                        except SyntaxError:
                            reasons.append("invalid_python_write")
                            break
        # Also check prose answer on tool turns for foreign-script leaks and requested formal Korean register
        if tgt and ans.strip():
            clean_ans = re.sub(r"```[\s\S]*?```|`[^`]+`", " ", ans)
            if foreign_runs(clean_ans, tgt, ctx_txt) > 0:
                reasons.append("foreign_script")
        if prompt_rec.get("require_formal") and ans.strip():
            f_cnt = count_formal_endings(ans)
            c_cnt = len(AG_CASUAL_RX.findall(ans))
            if c_cnt > 0 or (f_cnt == 0 and len(ans.strip()) > 20):
                reasons.append(f"register(f={f_cnt},c={c_cnt})")
    else:
        if not ans.strip():
            reasons.append("empty_answer")
        if prompt_rec.get("expect_no_tool") and tcs:
            reasons.append(f"unexpected_tool:{names}")
        if prompt_rec.get("max_answer_lines") is not None:
            n_lines = len([ln for ln in ans.splitlines() if ln.strip()])
            if n_lines > int(prompt_rec["max_answer_lines"]):
                reasons.append(f"answer_lines:{n_lines}>{prompt_rec['max_answer_lines']}")
        if tgt and ans and foreign_runs(ans, tgt, ctx_txt) > 0:
            reasons.append("foreign_script")
        grp_low = str(prompt_rec.get("group") or "").lower()
        if tgt == "ko" and ("trtrap" in grp_low or "translit" in grp_low or "rpg" in grp_low or prompt_rec.get("must_terms")):
            for trap, rx in TRAPS_KO_RX:
                if rx.search(ans):
                    reasons.append(f"trap:{trap}")
        ans_low = ans.lower()
        for term in prompt_rec.get("must_terms") or []:
            term_s = str(term)
            if term_s == "0":
                has_zero = (
                    bool(re.search(r"(?<!\d)0(?!\d)", ans))
                    or bool(_ZERO_WORD_SYNONYMS_RX.search(ans))
                    or any(syn in ans_low for syn in _ZERO_CJK_KO_SYNONYMS)
                )
                if not has_zero:
                    reasons.append("missing_term:0")
            elif term_s.isdigit():
                if not re.search(r"(?<!\d)" + re.escape(term_s) + r"(?!\d)", ans):
                    reasons.append(f"missing_term:{term_s}")
            elif term_s not in ans:
                reasons.append(f"missing_term:{term_s}")
        if prompt_rec.get("require_formal"):
            f_cnt = count_formal_endings(ans)
            c_cnt = len(AG_CASUAL_RX.findall(ans))
            if f_cnt == 0 or c_cnt > 0:
                reasons.append(f"register(f={f_cnt},c={c_cnt})")

    return len(reasons) == 0, reasons


def load_negative_pool(
    path: Path, prompts: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Load another allowed on-policy rollout pool (e.g. unmodified ``stock``), keyed by prompt id.

    Every pooled rollout is re-verified with the same ``rule_gate_check``. The sibling ``prompts.jsonl`` must carry
    exactly the student's ``prompt_turns`` for each pooled id -- otherwise rollouts would be paired against a
    different conversation.
    """
    pool_prompts = {
        r["id"]: r
        for r in (
            json.loads(ln)
            for ln in (path.parent / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    pool: dict[str, list[dict[str, Any]]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        p_ref = prompts.get(rec["id"])
        if p_ref is None or json.dumps(
            (pool_prompts.get(rec["id"]) or {}).get("prompt_turns"), sort_keys=True, ensure_ascii=False
        ) != json.dumps(p_ref["prompt_turns"], sort_keys=True, ensure_ascii=False):
            raise SystemExit(f"[dpo] negative pool prompt mismatch for {rec['id']!r}: {path}")
        for r in rec["rollouts"]:
            r["rule_ok"], r["rule_reasons"] = rule_gate_check(p_ref, r)
        pool[rec["id"]] = rec["rollouts"]
    return pool


def _rollout_key(rollout: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(rollout.get("think") or ""),
        str(rollout.get("answer") or ""),
        json.dumps(rollout.get("tool_calls") or [], sort_keys=True, ensure_ascii=False),
    )


def merge_rollout_pools(
    pools: list[dict[str, list[dict[str, Any]]]],
) -> dict[str, list[dict[str, Any]]]:
    """Union several verified pools, dropping a rollout an earlier pool already holds (same text and tool calls)."""
    merged: dict[str, list[dict[str, Any]]] = {}
    for pool in pools:
        for pid, rls in pool.items():
            seen = {_rollout_key(r) for r in merged.setdefault(pid, [])}
            for r in rls:
                key = _rollout_key(r)
                if key not in seen:
                    seen.add(key)
                    merged[pid].append(r)
    return merged


def think_length_balanced(
    effort: str,
    chosen_think: str,
    rejected_think: str,
    max_ratio: float,
    *,
    min_think_chars: int = 40,
) -> bool:
    """Enforce bidirectional ``1/R <= len(chosen.think) / len(rejected.think) <= R`` for thinking-mode DPO pairs.

    Prevents both Failure 14's brevity bias (short chosen vs long rejected collapsing ``medR`` under ``--avg-logp``)
    and runaway CoT inflation (over-long teacher chosen vs terse rejected). Non-thinking ``off`` pairs are unconstrained.
    """
    if max_ratio <= 0 or effort not in ("medium", "high", "xhigh"):
        return True
    c_len = len((chosen_think or "").strip())
    r_len = len((rejected_think or "").strip())
    if c_len < min_think_chars or r_len < min_think_chars:
        return False
    return (c_len <= max_ratio * r_len) and (r_len <= max_ratio * c_len)


def select_contrast_pairs(
    prompt: dict[str, Any],
    rollouts: list[dict[str, Any]],
    pool_rollouts: list[dict[str, Any]] | None = None,
    *,
    pool_label: str = "stock",
    max_pairs: int = 1,
    max_think_ratio: float = 0.0,
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    """Ordered oracle-verified ``(chosen, rejected, kind)`` contrasts for one prompt.

    Every side is an on-policy draft (the student itself, or ``pool_rollouts`` sampled from another allowed
    source such as unmodified stock or a compressed Muse 1.5 teacher rescue pool) already verified by
    ``rule_gate_check``. The student's own pass/fail split comes first (``onpolicy``), then its passes against
    pool failures (``<pool_label>neg``), then pool passes against its own failures (``<pool_label>pos``); each
    pair must satisfy ``_same_mode_think_ok`` and, when ``max_think_ratio > 0``, bidirectional length balance
    (``think_length_balanced``) directly at selection time.
    """
    pool = pool_rollouts or []
    ladders: list[tuple[list[tuple[dict[str, Any], dict[str, Any]]], str]] = [
        ([(g, b) for g in rollouts if g.get("rule_ok") for b in rollouts if not b.get("rule_ok")], "onpolicy"),
        ([(g, b) for g in rollouts if g.get("rule_ok") for b in pool if not b.get("rule_ok")], f"{pool_label}neg"),
        ([(g, b) for g in pool if g.get("rule_ok") for b in rollouts if not b.get("rule_ok")], f"{pool_label}pos"),
    ]
    out: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    seen: set[tuple[int, int]] = set()
    for combos, kind in ladders:
        # When bidirectional length balance is requested, sort candidates by closest think-length ratio first
        if max_think_ratio > 0 and prompt.get("effort") in ("medium", "high", "xhigh"):
            def _ratio_dist(gb: tuple[dict[str, Any], dict[str, Any]]) -> float:
                cl = max(1, len((gb[0].get("think") or "").strip()))
                rl = max(1, len((gb[1].get("think") or "").strip()))
                return max(cl / rl, rl / cl)
            combos = sorted(combos, key=_ratio_dist)
        for g, b in combos:
            g_th, b_th = g.get("think", ""), b.get("think", "")
            if (id(g), id(b)) in seen or not _same_mode_think_ok(prompt["effort"], g_th, b_th):
                continue
            if max_think_ratio > 0 and not think_length_balanced(prompt["effort"], g_th, b_th, max_think_ratio):
                continue
            seen.add((id(g), id(b)))
            out.append((g, b, kind))
            if len(out) >= max_pairs:
                return out
    return out


def _contrast_pair(
    prompt: dict[str, Any],
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    kind: str,
    ordinal: int = 0,
    *,
    id_kind: str | None = None,
) -> dict[str, Any]:
    """One DPO record for an oracle-verified contrast.

    A length-cut rejected turn with no answer keeps its raw reasoning as ``raw_gen`` (truncated ``<think>`` loop).
    """
    suffix = id_kind or kind
    pair_id = f"{prompt['id']}-{suffix}" if ordinal == 0 else f"{prompt['id']}-{suffix}{ordinal + 1}"
    cut_only = rejected.get("finish") == "length" and not rejected.get("answer") and bool(rejected.get("think"))
    expect_tool = prompt.get("expect_tool")
    good_side: dict[str, Any] = {"think": chosen["think"], "answer": chosen["answer"]}
    bad_side: dict[str, Any] = {"think": rejected["think"], "answer": rejected["answer"]}
    if expect_tool:
        good_side["tool_calls"] = chosen.get("tool_calls") or []
        if cut_only and not rejected.get("tool_calls"):
            bad_side = {"raw_gen": rejected["think"]}
        else:
            bad_side["tool_calls"] = rejected.get("tool_calls") or []
    elif cut_only:
        bad_side = {"raw_gen": rejected["think"]}
    return {
        "id": pair_id,
        "group": prompt["group"],
        "effort": prompt["effort"],
        "tools": prompt.get("tools", False) if expect_tool else False,
        "prompt_turns": prompt["prompt_turns"],
        "chosen": good_side,
        "rejected": bad_side,
        "meta": {
            "source": kind,
            "chosen_finish": chosen.get("finish"),
            "rejected_finish": rejected.get("finish"),
            "rule_reasons_chosen": list(chosen.get("rule_reasons") or []),
            "rule_reasons_rejected": list(rejected.get("rule_reasons") or []),
        },
    }


def _pair_source(pair: dict[str, Any]) -> str:
    return str((pair.get("meta") or {}).get("source") or "onpolicy")


_PAIR_KEYS = ("id", "group", "effort", "prompt_turns", "chosen", "rejected")


def append_pair_files(accepted: list[dict[str, Any]], paths: list[Path]) -> list[dict[str, Any]]:
    """Appends the pairs of other pool files to ``accepted``; a pair whose id is already present is skipped."""
    out = list(accepted)
    seen: set[str] = {str(x["id"]) for x in out}
    for path in paths:
        added = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in _PAIR_KEYS if k not in row]
            if missing:
                raise ValueError(f"{path}: a pair lacks {missing}")
            if str(row["id"]) in seen:
                continue
            seen.add(str(row["id"]))
            out.append(row)
            added += 1
        print(f"[dpo] Appended {added} pair(s) from {path}", flush=True)
    return out


def drop_long_rejected_think(
    accepted: list[dict[str, Any]], max_ratio: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split off the thinking-mode pairs whose rejected reasoning is much longer than their chosen reasoning.

    Under ``--avg-logp`` such a pair rewards brevity: the r1b0 collapse had a reasoning rejected side against an
    empty chosen one, and r2b1 fell from ``medR 46`` to ``16`` once a translation anchor with a median of 334
    rejected characters against 207 chosen ones was added. A rejected side that is only a cut ``raw_gen`` loop
    counts by its raw length.
    """
    kept: list[dict[str, Any]] = []
    long_rejected: list[dict[str, Any]] = []
    for pair in accepted:
        chosen_len = len(str((pair.get("chosen") or {}).get("think") or "").strip())
        rejected = pair.get("rejected") or {}
        rejected_len = len(str(rejected.get("think") or rejected.get("raw_gen") or "").strip())
        too_long = str(pair.get("effort") or "") in ("medium", "high", "xhigh") and rejected_len > max_ratio * max(1, chosen_len)
        (long_rejected if too_long else kept).append(pair)
    return kept, long_rejected


def drop_unbalanced_think_pairs(
    accepted: list[dict[str, Any]], max_ratio: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter thinking-mode pairs whose chosen/rejected reasoning lengths differ by more than ``max_ratio`` in either direction."""
    if max_ratio <= 0:
        return list(accepted), []
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for pair in accepted:
        eff = str(pair.get("effort") or "")
        ch_th = str((pair.get("chosen") or {}).get("think") or "")
        rej = pair.get("rejected") or {}
        rj_th = str(rej.get("think") or rej.get("raw_gen") or "")
        if think_length_balanced(eff, ch_th, rj_th, max_ratio):
            kept.append(pair)
        else:
            dropped.append(pair)
    return kept, dropped


def exclude_groups(accepted: list[dict[str, Any]], names: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Leave out every pair of the named groups (comma-separated); returns what is left and the names used."""
    banned = sorted({g.strip() for g in names.split(",") if g.strip()})
    kept = [pr for pr in accepted if str(pr.get("group")) not in banned]
    return kept, banned


def balance_pairs_per_group(
    accepted: list[dict[str, Any]], cap: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Cap every group at ``cap`` pairs, keeping its own on-policy contrasts before borrowed ones.

    Returns the kept pairs in their original order and how many were dropped per group. ``cap <= 0`` keeps all.
    """
    dropped: dict[str, int] = {}
    if cap <= 0:
        return list(accepted), dropped
    keep: set[int] = set()
    for group in sorted({str(pr["group"]) for pr in accepted}):
        idxs = [i for i, pr in enumerate(accepted) if str(pr["group"]) == group]
        own = [i for i in idxs if _pair_source(accepted[i]) == "onpolicy"]
        kept = (own + [i for i in idxs if i not in set(own)])[:cap]
        keep.update(kept)
        dropped[group] = len(idxs) - len(kept)
    return [pr for i, pr in enumerate(accepted) if i in keep], dropped


def gemma_edit_and_score(
    teacher_api: str,
    teacher_model: str,
    prompt_rec: dict[str, Any],
    candidate_ans: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Judge 2 (Gemma-4-31B-IT): score candidate quality (1-5) and provide minimal-edit improved version if < 5."""
    user_txt = "\n".join(
        f"[{t['role']}]: {t.get('content') or t.get('answer') or ''}" for t in prompt_rec["prompt_turns"]
    )
    formal_note = (
        " IMPORTANT: Preserve formal Korean ~합니다/~습니다 speech level strictly; NEVER rewrite into ~해요/~네요/~게요."
        if prompt_rec.get("require_formal")
        else ""
    )
    json_note = (
        " IMPORTANT: Target file is .json — `edited` MUST be strictly valid double-quoted JSON (never Python single quotes)."
        if prompt_rec.get("expect_tool") == "Write" and str(prompt_rec.get("must_path", "")).endswith(".json")
        else ""
    )
    sys_msg = (
        "You are a strict multilingual translation & writing quality editor. "
        "Rate the candidate response from 1 (broken, preamble/note clutter, script/English leak, unnatural phrasing, or wrong transliteration) "
        "to 5 (native-grade, accurate, clean, zero preamble or meta-notes). "
        "If score <= 4, produce a minimal-edit improved version (`edited`) in the exact target language: "
        "remove any unrequested preamble/explanation/notes, fix any script or English leaks, and fix unnatural phrasing or transliteration errors while preserving full meaning."
        + formal_note
        + json_note
        + ' Reply ONLY with valid JSON: {"score": 1..5, "issues": "...", "edited": "..."}'
    )
    rep = _http_chat(
        teacher_api,
        teacher_model,
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"PROMPT:\n{user_txt}\n\nCANDIDATE:\n{candidate_ans}"},
        ],
        temperature=0.2,
        max_tokens=1536,
        seed=42,
        api_key=api_key,
    )
    txt = rep["answer"]
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return {"score": 3, "issues": "parse_err", "edited": ""}
    try:
        obj = json.loads(m.group(0))
        return {
            "score": int(obj.get("score", 3)),
            "issues": str(obj.get("issues", "")),
            "edited": str(obj.get("edited", "")).strip(),
        }
    except (ValueError, TypeError):
        return {"score": 3, "issues": "json_err", "edited": ""}


def stock_qwen_veto_judge(
    stock_api: str,
    stock_model: str,
    prompt_rec: dict[str, Any],
    chosen_ans: str,
    rejected_ans: str,
    *,
    seed: int,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Judge 3 (Stock Qwen4-35B-A3B Q8): blind randomized A/B comparison & fidelity/register veto check."""
    rng = random.Random(seed)
    flip = rng.random() < 0.5
    cand_a, cand_b = (rejected_ans, chosen_ans) if flip else (chosen_ans, rejected_ans)
    user_txt = "\n".join(
        f"[{t['role']}]: {t.get('content') or t.get('answer') or ''}" for t in prompt_rec["prompt_turns"]
    )
    reg_rule = " Formal Korean (~합니다) MUST be preserved." if prompt_rec.get("require_formal") else ""
    sys_msg = (
        "You are an impartial bilingual fidelity & technical accuracy judge. Compare Response A and Response B for the prompt. "
        "Check: (1) zero meaning omission/hallucination, (2) exact target language & zero script/English leaks, "
        "(3) natural phrasing, accurate transliteration, and zero unrequested preamble/meta-notes."
        + reg_rule
        + ' Reply ONLY with JSON: {"winner": "A"|"B"|"tie", "a_fidelity_ok": true|false, "b_fidelity_ok": true|false, "reason": "..."}'
    )
    rep = _http_chat(
        stock_api,
        stock_model,
        [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"PROMPT:\n{user_txt}\n\n--- RESPONSE A ---\n{cand_a}\n\n--- RESPONSE B ---\n{cand_b}",
            },
        ],
        temperature=0.0,
        max_tokens=1536,
        seed=seed,
        effort="low",
        api_key=api_key,
    )
    m = re.search(r"\{[\s\S]*\}", rep["answer"])
    if not m:
        return {"chosen_wins": False, "vetoed": True, "winner_mapped": "parse_err", "reason": "parse_err"}
    try:
        obj = json.loads(m.group(0))
        raw_w = str(obj.get("winner", "tie")).strip().upper()
        chosen_is_b = flip
        chosen_fid = bool(obj.get("b_fidelity_ok" if chosen_is_b else "a_fidelity_ok", True))
        if raw_w == "TIE":
            w_mapped = "tie"
        elif (raw_w == "B" and chosen_is_b) or (raw_w == "A" and not chosen_is_b):
            w_mapped = "chosen"
        else:
            w_mapped = "rejected"
        # Veto ONLY if stock Qwen4 says chosen breaks fidelity OR explicitly prefers rejected
        vetoed = (not chosen_fid) or (w_mapped == "rejected")
        return {
            "chosen_wins": w_mapped == "chosen",
            "vetoed": vetoed,
            "winner_mapped": w_mapped,
            "reason": str(obj.get("reason", ""))[:160],
        }
    except (ValueError, TypeError):
        return {"chosen_wins": False, "vetoed": True, "winner_mapped": "json_err", "reason": "json_err"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-prompts", action="store_true")
    ap.add_argument("--sample-rollouts", action="store_true")
    ap.add_argument(
        "--prompt-set",
        choices=("r1", "r2b"),
        default="r1",
        help="Strict-disjoint prompt pool: r1 (legacy multilingual/agentic) or r2b (clean-room agentic hard negatives).",
    )
    ap.add_argument(
        "--gemma-edits", action="store_true", help="Precompute & cache Judge 2 (Gemma-4) minimal edits in parallel"
    )
    ap.add_argument("--judge", action="store_true")
    ap.add_argument(
        "--accept-rule-split",
        action="store_true",
        help="r2b: accept every on-policy good/bad rule-gate boundary pair directly (skip Stock Qwen4 veto).",
    )
    ap.add_argument(
        "--skip-teacher-rescue",
        action="store_true",
        help="r2b: only emit on-policy boundary pairs; skip Gemma-4 minimal-edit and non-tool teacher-rescue cases.",
    )
    ap.add_argument(
        "--negative-pool",
        type=Path,
        action="append",
        default=None,
        help="r2b (repeatable): rollouts.jsonl (with sibling prompts.jsonl) sampled from another allowed on-policy source "
        "such as unmodified stock. Its oracle-verified failures contrast the student's all-pass prompts and its passes "
        "rescue the student's all-fail ones; the pool is never paired with itself.",
    )
    ap.add_argument(
        "--negative-pool-label", default="stock", help="Pair-id and metadata label naming the --negative-pool source."
    )
    ap.add_argument(
        "--pairs-per-prompt", type=int, default=1, help="Max oracle-verified (chosen, rejected) contrasts per prompt."
    )
    ap.add_argument(
        "--max-pairs-per-group",
        type=int,
        default=0,
        help="Cap pairs per group to balance the hard-negative families (0 = no cap); own on-policy contrasts first.",
    )
    ap.add_argument("--passk-report", action="store_true", help="Print unbiased pass@k + Bernoulli p(1-p) variance difficulty report over cached rollouts")
    ap.add_argument("--variance-filter", action="store_true", help="Drop zero-gradient all-pass (k/k) & >max_median_tokens straggler prompts before judging; weight frontier pairs by Bernoulli variance")
    ap.add_argument("--max-median-tokens", type=int, default=24000, help="Drop rollout stragglers whose median completion length exceeds this threshold")
    ap.add_argument("--student-api", default=os.environ.get("STUDENT_API_BASE", "http://127.0.0.1:8095/v1"))
    ap.add_argument("--student-model", default=os.environ.get("STUDENT_MODEL", "qwen4-35b-a3b-ud-q4_k_xl"))
    ap.add_argument("--teacher-api", default=os.environ.get("TEACHER_API_BASE", "http://127.0.0.1:8085/v1"))
    ap.add_argument("--teacher-model", default=os.environ.get("TEACHER_MODEL", "gemma-4-31b-it"))
    ap.add_argument("--stock-api", default=os.environ.get("STOCK_API_BASE", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--stock-model", default=os.environ.get("STOCK_MODEL", "qwen4-35b-a3b-ud-q8_k_xl"))
    ap.add_argument("--stock-api-key", default=os.environ.get("STOCK_API_KEY", ""))
    ap.add_argument("--teacher-api-key", default=os.environ.get("TEACHER_API_KEY", ""))
    ap.add_argument("--student-api-key", default=os.environ.get("STUDENT_API_KEY", ""))
    ap.add_argument("--rollouts-k", type=int, default=4)
    ap.add_argument(
        "--rollout-seed-base",
        type=int,
        default=2026,
        help="Base of each rollout seed (base + 31*k + id hash); raise it to draw an independent rollout batch.",
    )
    ap.add_argument(
        "--rollout-temperature",
        type=float,
        default=0.8,
        help="Rollout sampling temperature. Raising it (e.g. 1.0) surfaces rare hard-negative behaviours the oracle can "
        "then reject; the model itself still drafts every rollout.",
    )
    ap.add_argument(
        "--calibrate-n", type=int, default=30, help="Print Dual-Judge agreement/veto report on first N candidate pairs"
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--append-pairs",
        type=Path,
        action="append",
        default=[],
        help="Pair files of other pools (their dpo_pairs.jsonl) to append after this pool's own pairs, so one "
        "Stage-2 run can train on several families at once; a pair whose id is already present is skipped.",
    )
    ap.add_argument(
        "--exclude-groups",
        default="",
        help="Comma-separated pair groups to leave out of the emitted file (appended pools included).",
    )
    ap.add_argument(
        "--max-rejected-think-ratio",
        type=float,
        default=0.0,
        help="Drop a thinking-mode pair whose rejected reasoning is longer than this multiple of its chosen "
        "reasoning (0 keeps everything): under --avg-logp such a pair rewards brevity.",
    )
    ap.add_argument(
        "--think-length-ratio",
        type=float,
        default=0.0,
        help="r3b: enforce bidirectional 1/R..R chosen/rejected think-length balance at BOTH pair selection and "
        "post-append filtering (e.g. 2.0 enforces 0.5x-2.0x; 0 disables).",
    )
    ap.add_argument(
        "--compress-think-chars",
        type=int,
        default=0,
        help="r3b: when >0 during --sample-rollouts (e.g. 750 for Muse 1.5 rescue pools), compress verbose teacher "
        "<think> blocks via compress_teacher_think before rule_gate_check.",
    )
    ap.add_argument("--out-dir", type=Path, default=DPO_DIR)
    a = ap.parse_args()
    a.out_dir = resolve_path(a.out_dir)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = a.out_dir / "prompts.jsonl"
    rollouts_path = a.out_dir / "rollouts.jsonl"
    gemma_path = a.out_dir / "gemma_edits.jsonl"
    pairs_path = a.out_dir / "dpo_pairs.jsonl"
    cal_path = a.out_dir / "dual_judge_calibration.json"

    if a.build_prompts or not prompts_path.is_file():
        if a.prompt_set == "r2b":
            from refinedml.data.build_r2_dpo import build_r2b_prompts

            ps = build_r2b_prompts()
        else:
            ps = build_disjoint_prompts()
        prompts_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in ps) + "\n", encoding="utf-8", newline="\n"
        )
        by_g = collections.Counter(x["group"] for x in ps)
        print(f"[dpo] Built {len(ps)} strictly disjoint prompts -> {prompts_path} | {dict(by_g)}", flush=True)

    if a.sample_rollouts:
        ps = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        have = set()
        if rollouts_path.is_file():
            for ln in rollouts_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    have.add(json.loads(ln)["id"])
        todo = [p for p in ps if p["id"] not in have]
        student_apis = _split_apis(a.student_api)
        print(
            f"[dpo] Sampling K={a.rollouts_k} rollouts for {len(todo)}/{len(ps)} prompts "
            f"(urls={len(student_apis)}, workers={a.workers}/url)...",
            flush=True,
        )
        write_lock = threading.Lock()

        def _sample_one(p: dict[str, Any], api_url: str) -> dict[str, Any]:
            # Preserve tool_call/tool_call_id history for multi-turn agentic prompts (r2b hard negatives).
            from refinedml.eval.scripts.p4_lib import messages_of

            # Keep prior assistant reasoning too: blank past ``<think>`` blocks are imitated by Qwen4 and
            # would collapse this turn's CoT to empty at sampling time (the r1b0 failure mode).
            api_msgs = messages_of(p["prompt_turns"], with_reasoning=True)
            rls = []
            for k in range(a.rollouts_k):
                rep = _http_chat(
                    api_url,
                    a.student_model,
                    api_msgs,
                    temperature=a.rollout_temperature,
                    max_tokens=4096,
                    seed=a.rollout_seed_base + k * 31 + sum(ord(c) for c in p["id"]),
                    effort=p["effort"],
                    tools=p["tools"] if isinstance(p.get("tools"), list) else None,
                    api_key=a.student_api_key or None,
                )
                # Run rule_gate_check BEFORE any think compression so looping teacher drafts never get masked into CHOSEN!
                pre_ok, pre_reasons = rule_gate_check(p, rep)
                if a.compress_think_chars > 0 and rep.get("think") and pre_ok:
                    from refinedml.data.build_r3_muse_shard import compress_teacher_think

                    req_toks = list(p.get("must_paths") or [])
                    if p.get("must_path"):
                        req_toks.append(str(p["must_path"]))
                    req_toks.extend(str(t) for t in (p.get("must_terms") or []))
                    rep["think"] = compress_teacher_think(
                        rep["think"],
                        required_tokens=req_toks,
                        max_chars=a.compress_think_chars,
                    )
                    ok, reasons = rule_gate_check(p, rep)
                else:
                    ok, reasons = pre_ok, pre_reasons
                rep["rule_ok"] = ok
                rep["rule_reasons"] = reasons
                rls.append(rep)
            rec = {"id": p["id"], "rollouts": rls}
            with write_lock:
                with rollouts_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                oks = sum(1 for r in rls if r["rule_ok"])
                print(f"  [rollout] {rec['id']:26s} rule_pass={oks}/{len(rls)}", flush=True)
            return rec

        t0 = time.time()
        _work_steal_map(todo, _sample_one, student_apis, a.workers)
        print(f"[dpo] Rollout sampling done in {(time.time() - t0) / 60:.1f} min -> {rollouts_path}", flush=True)

    if a.passk_report:
        from refinedml.data.difficulty_filter import summarize_rollout_pool

        ps = {
            r["id"]: r
            for r in (json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        rls = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for rec in rls:
            p_ref = ps.get(rec["id"])
            if p_ref:
                for r in rec["rollouts"]:
                    r["rule_ok"], r["rule_reasons"] = rule_gate_check(p_ref, r)
        rep = summarize_rollout_pool(ps, rls, max_median_tokens=a.max_median_tokens)
        ov = rep["overall"]
        print(
            f"[dpo] PASS@K REPORT (n={ov['count']}, k={ov.get('k', 0)}): "
            f"pass@1={ov['mean_pass1']:.3f} pass@k={ov['mean_passk']:.3f} var={ov['mean_variance']:.3f} | "
            f"frontier={ov['frontier']} all_fail={ov['all_fail']} all_pass={ov['all_pass']} "
            f"above_cap={ov['above_cap']} straggler={ov['straggler']} weighted_rows={ov['weighted_rows']}",
            flush=True,
        )
        for g, st in rep["by_group"].items():
            print(
                f"  {g:22s}: n={st['count']:3d} p@1={st['mean_pass1']:.3f} p@k={st['mean_passk']:.3f} "
                f"var={st['mean_variance']:.3f} | front={st['frontier']:2d} fail0={st['all_fail']:2d} "
                f"passAll={st['all_pass']:2d} cap={st['above_cap']:2d} strag={st['straggler']:2d}",
                flush=True,
            )
        (a.out_dir / "passk_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if a.gemma_edits:
        ps = {
            r["id"]: r
            for r in (json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        rls = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        have_g: set[str] = set()
        if gemma_path.is_file():
            for ln in gemma_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec_g = json.loads(ln)
                    # Re-edit cached .json Write entries if previous Gemma output produced invalid JSON (e.g. single quotes)
                    if rec_g.get("is_write"):
                        p_ref = ps.get(rec_g["id"], {})
                        ed_s = str((rec_g.get("gemma") or {}).get("edited") or "").strip()
                        if str(p_ref.get("must_path", "")).endswith(".json") and ed_s:
                            try:
                                json.loads(ed_s)
                            except ValueError:
                                continue
                    have_g.add(rec_g["id"])
        work: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
        for rec in rls:
            pid = rec["id"]
            if pid in have_g or pid not in ps:
                continue
            p = ps[pid]
            # Always re-evaluate with latest deterministic rule_gate_check
            for r in rec["rollouts"]:
                r["rule_ok"], r["rule_reasons"] = rule_gate_check(p, r)
            good = [r for r in rec["rollouts"] if r["rule_ok"]]
            bad = [r for r in rec["rollouts"] if not r["rule_ok"]]
            if good and bad:
                continue  # already handled by on-policy Case 1 boundary split
            if not p.get("expect_tool") and rec["rollouts"]:
                base_r = bad[0] if bad else good[0]
                if base_r.get("answer"):
                    work.append((p, base_r, False))
            elif p.get("expect_tool") == "Write" and not good and bad:
                # 0/4 Write translit failure: extract Write content for Gemma-4 minimal-edit fix
                for br in bad:
                    wcall = next((c for c in (br.get("tool_calls") or []) if c.get("name") == "Write"), None)
                    if wcall and isinstance(wcall.get("arguments"), dict) and wcall["arguments"].get("content"):
                        work.append((p, br, True))
                        break
        teacher_apis = _split_apis(a.teacher_api)
        print(
            f"[dpo] Precomputing Gemma-4 minimal edits for {len(work)} candidates "
            f"(urls={len(teacher_apis)}, workers={a.workers}/url)...",
            flush=True,
        )
        t0 = time.time()
        g_lock = threading.Lock()

        def _edit_one(item: tuple[dict[str, Any], dict[str, Any], bool], api_url: str) -> dict[str, Any]:
            p, base_r, is_write = item
            if is_write:
                wcall = next(c for c in (base_r.get("tool_calls") or []) if c.get("name") == "Write")
                cand_txt = str(wcall["arguments"].get("content", ""))
                ge = gemma_edit_and_score(api_url, a.teacher_model, p, cand_txt, api_key=a.teacher_api_key or None)
            else:
                ge = gemma_edit_and_score(
                    api_url, a.teacher_model, p, base_r["answer"], api_key=a.teacher_api_key or None
                )
            out_rec = {"id": p["id"], "is_write": is_write, "gemma": ge}
            with g_lock:
                with gemma_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                print(
                    f"  [gemma] {out_rec['id']:26s} score={ge['score']} edited_len={len(ge.get('edited') or '')}",
                    flush=True,
                )
            return out_rec

        _work_steal_map(work, _edit_one, teacher_apis, a.workers)
        print(f"[dpo] Gemma-4 edits cached in {(time.time() - t0) / 60:.1f} min -> {gemma_path}", flush=True)

    if a.judge:
        ps = {
            r["id"]: r
            for r in (json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        rls = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gemma_cache: dict[str, dict[str, Any]] = {}
        if gemma_path.is_file():
            for ln in gemma_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec_g = json.loads(ln)
                    gemma_cache[rec_g["id"]] = rec_g["gemma"]
        accepted: list[dict[str, Any]] = []
        cal_records: list[dict[str, Any]] = []
        stats = collections.Counter()
        # Collect candidate pairs needing Stock Qwen4 blind A/B veto so we can judge them in parallel!
        pending_veto: list[dict[str, Any]] = []
        neg_pool = merge_rollout_pools(
            [load_negative_pool(resolve_path(pool_path), ps) for pool_path in (a.negative_pool or [])]
        )

        for rec in rls:
            p = ps.get(rec["id"])
            if not p:
                continue
            # Always re-apply current deterministic rule_gate_check so bugfixes take effect immediately
            for r in rec["rollouts"]:
                r["rule_ok"], r["rule_reasons"] = rule_gate_check(p, r)
            pool_bad = [r for r in neg_pool.get(rec["id"], []) if not r["rule_ok"]]
            if a.variance_filter:
                from refinedml.data.difficulty_filter import score_prompt_difficulty

                dstat = score_prompt_difficulty(p, rec["rollouts"], max_median_tokens=a.max_median_tokens)
                if dstat.bucket == "straggler":
                    stats["dropped_straggler"] += 1
                    continue
                # An all-pass prompt still carries a contrast when the pool failed it (see `select_contrast_pairs`).
                if dstat.bucket == "all_pass" and not pool_bad:
                    stats["dropped_all_pass_zero_grad"] += 1
                    continue
            good = [r for r in rec["rollouts"] if r["rule_ok"]]
            bad = [r for r in rec["rollouts"] if not r["rule_ok"]]

            # Case 1: oracle-verified on-policy contrasts -- the student's own pass/fail split first, then contrasts
            # borrowed from the allowed pool (own pass vs pool failure, pool pass vs own failure).
            cands = select_contrast_pairs(
                p,
                rec["rollouts"],
                neg_pool.get(rec["id"]),
                pool_label=a.negative_pool_label,
                max_pairs=a.pairs_per_prompt,
                max_think_ratio=a.think_length_ratio,
            )
            if cands and p.get("expect_tool"):
                for i, (ch_r, rj_r, kind) in enumerate(cands):
                    accepted.append(_contrast_pair(p, ch_r, rj_r, kind, i))
                    stats["onpolicy_tool_pair"] += 1
                    stats[f"source_{kind}"] += 1
                continue
            if cands and a.accept_rule_split:
                for i, (ch_r, rj_r, kind) in enumerate(cands):
                    accepted.append(_contrast_pair(p, ch_r, rj_r, kind, i, id_kind="rulesplit"))
                    stats["onpolicy_rulesplit_direct"] += 1
                    stats[f"source_{kind}"] += 1
                continue
            if cands:
                # r1 mode: a non-tool boundary pair still needs the Stock Qwen4 blind A/B veto.
                ch_r, rj_r, _kind = cands[0]
                veto_pair = _contrast_pair(p, ch_r, rj_r, "onpolicy", id_kind="rulesplit")
                del veto_pair["meta"]
                pending_veto.append(
                    {
                        "p": p,
                        "kind": "rule_split",
                        "gemma_score": None,
                        "issues": "",
                        "chosen_txt": ch_r["answer"],
                        "rejected_txt": rj_r["answer"],
                        "pair": veto_pair,
                        "stat_key": "accepted_rulesplit",
                    }
                )
                continue
            if good and bad:
                # Only same-mode pairs: never pair an empty-think chosen with a reasoning rejected.
                stats["skipped_think_mode_mismatch"] += 1
                continue

            if a.skip_teacher_rescue:
                continue

            # Case 2: 0/4 Write translit -> Gemma-4 minimal-edit + Rule Gate + Stock Qwen4 veto
            if p.get("expect_tool") == "Write" and not good and bad:
                w_base = next(
                    (
                        br
                        for br in bad
                        if any(
                            c.get("name") == "Write"
                            and isinstance(c.get("arguments"), dict)
                            and c["arguments"].get("content")
                            for c in (br.get("tool_calls") or [])
                        )
                    ),
                    None,
                )
                if w_base is not None and _same_mode_think_ok(p["effort"], w_base.get("think") or "", w_base.get("think") or ""):
                    wcall = next(c for c in (w_base.get("tool_calls") or []) if c.get("name") == "Write")
                    orig_content = str(wcall["arguments"].get("content", ""))
                    ge = gemma_cache.get(p["id"]) or gemma_edit_and_score(
                        a.teacher_api, a.teacher_model, p, orig_content, api_key=a.teacher_api_key or None
                    )
                    if ge["score"] < 5 and ge["edited"] and ge["edited"] != orig_content:
                        ed_call = {
                            "id": wcall.get("id", "call_0"),
                            "name": "Write",
                            "arguments": {**wcall["arguments"], "content": ge["edited"]},
                        }
                        ed_rollout = {
                            "think": w_base["think"],
                            "answer": w_base["answer"],
                            "tool_calls": [ed_call],
                            "finish": "tool_calls",
                        }
                        ed_ok, ed_why = rule_gate_check(p, ed_rollout)
                        if ed_ok:
                            pending_veto.append(
                                {
                                    "p": p,
                                    "kind": "gemma_write_edit",
                                    "gemma_score": ge["score"],
                                    "issues": ge["issues"][:100],
                                    "chosen_txt": ge["edited"],
                                    "rejected_txt": orig_content,
                                    "pair": {
                                        "id": f"{p['id']}-writeedit",
                                        "group": p["group"],
                                        "effort": p["effort"],
                                        "tools": p.get("tools", False),
                                        "prompt_turns": p["prompt_turns"],
                                        "chosen": {
                                            "think": w_base["think"],
                                            "answer": w_base["answer"],
                                            "tool_calls": [ed_call],
                                        },
                                        "rejected": {
                                            "think": w_base["think"],
                                            "answer": w_base["answer"],
                                            "tool_calls": w_base.get("tool_calls") or [],
                                        },
                                    },
                                    "stat_key": "accepted_write_edit",
                                }
                            )
                        else:
                            stats["gemma_edit_failed_rule"] += 1
                            cal_records.append(
                                {
                                    "id": p["id"],
                                    "kind": "gemma_write_rule_fail",
                                    "gemma_score": ge["score"],
                                    "why": ed_why,
                                }
                            )
                continue

            # Case 3: Non-tool multilingual/form/register rollout -> Gemma-4 minimal-edit + Rule Gate + Stock Qwen4 veto
            if not p.get("expect_tool") and rec["rollouts"]:
                base_r = bad[0] if bad else good[0]
                if not base_r.get("answer") or not _same_mode_think_ok(
                    p["effort"], base_r.get("think") or "", base_r.get("think") or ""
                ):
                    continue
                ge = gemma_cache.get(p["id"]) or gemma_edit_and_score(
                    a.teacher_api, a.teacher_model, p, base_r["answer"], api_key=a.teacher_api_key or None
                )
                if ge["score"] >= 5 or not ge["edited"] or ge["edited"] == base_r["answer"]:
                    stats["already_5_or_same"] += 1
                    continue
                ed_rollout = {"think": base_r["think"], "answer": ge["edited"], "tool_calls": [], "finish": "stop"}
                ed_ok, ed_why = rule_gate_check(p, ed_rollout)
                if not ed_ok:
                    stats["gemma_edit_failed_rule"] += 1
                    cal_records.append(
                        {"id": p["id"], "kind": "gemma_rule_fail", "gemma_score": ge["score"], "why": ed_why}
                    )
                    continue
                pending_veto.append(
                    {
                        "p": p,
                        "kind": "gemma_edit",
                        "gemma_score": ge["score"],
                        "issues": ge["issues"][:100],
                        "chosen_txt": ge["edited"],
                        "rejected_txt": base_r["answer"],
                        "pair": {
                            "id": f"{p['id']}-dualjudge",
                            "group": p["group"],
                            "effort": p["effort"],
                            "tools": False,
                            "prompt_turns": p["prompt_turns"],
                            "chosen": {"think": base_r["think"], "answer": ge["edited"]},
                            "rejected": {"think": base_r["think"], "answer": base_r["answer"]},
                        },
                        "stat_key": "accepted_dualjudge",
                    }
                )

        def _veto_cache_key(pid: str, ch_txt: str, rj_txt: str) -> str:
            h = hashlib.sha1((ch_txt + "\x00" + rj_txt).encode("utf-8")).hexdigest()[:16]
            return f"{pid}:{h}"

        # Reuse already-parsed (non-error) Stock Qwen4 verdicts ONLY when (id, chosen, rejected) match!
        stock_cache: dict[str, dict[str, Any]] = {}
        if cal_path.is_file():
            try:
                prev_cal = json.loads(cal_path.read_text(encoding="utf-8"))
                for c in prev_cal.get("calibration") or []:
                    st_v = c.get("stock")
                    ckey = c.get("cache_key")
                    if ckey and isinstance(st_v, dict) and st_v.get("winner_mapped") not in (None, "parse_err", "json_err"):
                        stock_cache[str(ckey)] = st_v
            except Exception:
                pass
        stock_apis = _split_apis(a.stock_api)
        to_call = sum(
            1
            for it in pending_veto
            if _veto_cache_key(it["p"]["id"], it["chosen_txt"], it["rejected_txt"]) not in stock_cache
        )
        print(
            f"[dpo] Running Stock Qwen4 blind A/B veto on {len(pending_veto)} rule-passing candidates "
            f"({len(pending_veto) - to_call} cached, {to_call} live; urls={len(stock_apis)}, workers={a.workers}/url)...",
            flush=True,
        )
        t_j = time.time()

        def _veto_one(idx_item: tuple[int, dict[str, Any]], api_url: str) -> tuple[dict[str, Any], dict[str, Any]]:
            idx, item = idx_item
            ckey = _veto_cache_key(item["p"]["id"], item["chosen_txt"], item["rejected_txt"])
            item["cache_key"] = ckey
            cached_v = stock_cache.get(ckey)
            if cached_v is not None:
                return item, cached_v
            v = stock_qwen_veto_judge(
                api_url,
                a.stock_model,
                item["p"],
                item["chosen_txt"],
                item["rejected_txt"],
                seed=idx + 17,
                api_key=a.stock_api_key or None,
            )
            return item, v

        veto_results = _work_steal_map(list(enumerate(pending_veto)), _veto_one, stock_apis, a.workers)
        for item, v in veto_results:
            cal_records.append(
                {
                    "id": item["p"]["id"],
                    "cache_key": item.get("cache_key"),
                    "kind": item["kind"],
                    "gemma_score": item["gemma_score"],
                    "issues": item["issues"],
                    "stock": v,
                }
            )
            stats["dual_checked"] += 1
            if not v["vetoed"]:
                accepted.append(item["pair"])
                stats[item["stat_key"]] += 1
            else:
                stats["vetoed_by_stock"] += 1
            if a.calibrate_n and stats["dual_checked"] == a.calibrate_n:
                scored = [c for c in cal_records if c.get("stock")]
                agree = sum(1 for c in scored if not c["stock"]["vetoed"])
                wins = sum(1 for c in scored if c["stock"]["chosen_wins"])
                vetos = sum(1 for c in scored if c["stock"]["vetoed"])
                print(
                    f"\n=== DUAL-JUDGE CALIBRATION REPORT (first {a.calibrate_n} pairs) ===\n"
                    f"  Non-veto agreement : {agree}/{a.calibrate_n} ({100 * agree / max(1, a.calibrate_n):.1f}%)\n"
                    f"  Stock strict wins  : {wins}/{a.calibrate_n} ({100 * wins / max(1, a.calibrate_n):.1f}%)\n"
                    f"  Stock vetoed       : {vetos}/{a.calibrate_n} ({100 * vetos / max(1, a.calibrate_n):.1f}%)\n",
                    flush=True,
                )

        scored_all = [c for c in cal_records if c.get("stock")]
        if scored_all:
            agree_all = sum(1 for c in scored_all if not c["stock"]["vetoed"])
            wins_all = sum(1 for c in scored_all if c["stock"]["chosen_wins"])
            vetos_all = sum(1 for c in scored_all if c["stock"]["vetoed"])
            print(
                f"[dpo] Dual-Judge total ({len(scored_all)} checked in {(time.time() - t_j) / 60:.1f}m): "
                f"agree={agree_all}/{len(scored_all)} ({100 * agree_all / len(scored_all):.1f}%) "
                f"strict_wins={wins_all}/{len(scored_all)} ({100 * wins_all / len(scored_all):.1f}%) "
                f"vetoed={vetos_all}/{len(scored_all)} ({100 * vetos_all / len(scored_all):.1f}%)",
                flush=True,
            )

        if a.max_pairs_per_group > 0 and accepted:
            accepted, dropped = balance_pairs_per_group(accepted, a.max_pairs_per_group)
            for g_name, n_drop in dropped.items():
                if n_drop:
                    stats[f"balanced_drop_{g_name}"] += n_drop
            print(
                f"[dpo] Balanced to <= {a.max_pairs_per_group} pair(s) per group "
                f"(dropped {sum(dropped.values())}): {dict(collections.Counter(x['group'] for x in accepted))}",
                flush=True,
            )
        if a.append_pairs:
            accepted = append_pair_files(accepted, [resolve_path(p) for p in a.append_pairs])
        if a.exclude_groups and accepted:
            before = len(accepted)
            accepted, banned = exclude_groups(accepted, a.exclude_groups)
            print(f"[dpo] Excluded {before - len(accepted)} pair(s) of groups {banned}", flush=True)
        if a.max_rejected_think_ratio > 0 and accepted:
            # After the append, so a merged Stage-2 file follows one length rule.
            accepted, long_rejected = drop_long_rejected_think(accepted, a.max_rejected_think_ratio)
            print(
                f"[dpo] Dropped {len(long_rejected)} pair(s) whose rejected reasoning is more than "
                f"{a.max_rejected_think_ratio:g}x its chosen reasoning "
                f"({dict(collections.Counter(x['group'] for x in long_rejected))})",
                flush=True,
            )
        if a.think_length_ratio > 0 and accepted:
            accepted, unbal = drop_unbalanced_think_pairs(accepted, a.think_length_ratio)
            print(
                f"[dpo] Dropped {len(unbal)} pair(s) violating bidirectional {1 / a.think_length_ratio:.2f}x-{a.think_length_ratio:g}x "
                f"think-length balance ({dict(collections.Counter(x['group'] for x in unbal))})",
                flush=True,
            )
        pairs_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in accepted) + "\n", encoding="utf-8", newline="\n"
        )
        cal_path.write_text(
            json.dumps({"stats": dict(stats), "calibration": cal_records}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        by_source = collections.Counter(_pair_source(x) for x in accepted)
        print(
            f"[dpo] Final accepted pairs: {len(accepted)} -> {pairs_path} | sources={dict(by_source)} | "
            f"stats={dict(stats)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
