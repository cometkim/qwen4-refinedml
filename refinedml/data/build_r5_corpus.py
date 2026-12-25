# ruff: noqa: RUF001, RUF003
"""Clean-slate `data_r5/` corpus builder for Qwen4-35B-A3B-RefinedML.

Subcommands:
  - `curate-base`        : Curate clean non-agentic rows from `data_r4/` (drop agentic/anchors/`*-note`/bold,
                           cap `-> en`, attach opening + `at_end` `<|im_end|>` `focus`, copy disjoint `val-r5`).
  - `draft-multilingual` : Draft & oracle-verify starved `high` multilingual shards, single-line/constrained `off`
                           translations, clean Japanese conversational rows, and 22-lang multi-turn via Gemma-4-31B.
  - `draft-preserve-kl`  : Generate 100% on-policy unmodified `stock` `kl_only: true` preservation anchors
                           (real coding, math, reasoning, and `xhigh`/`high` multi-turn agentic tool use).
  - `audit-summary`      : Print full language, effort, focus, `kl_only`, script-purity, and contamination report.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import json
import random
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.config import REPO_ROOT, get_settings, resolve_path
from refinedml.models.dataset import parse_training_row

_SCRIPTS_DIR = REPO_ROOT / "refinedml" / "eval" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import p4_lang as P4L  # noqa: E402

app = typer.Typer(add_completion=False, help="Build and audit clean-slate `data_r5/` corpus & `kl_only` anchors.")

# ---------------------------------------------------------------------------
# Constants & Language Metadata (all 22 target languages)
# ---------------------------------------------------------------------------

LANG_META: dict[str, tuple[str, str]] = {
    "ja": ("Japanese", "日本語"),
    "ko": ("Korean", "한국어"),
    "zh": ("Simplified Chinese", "简体中文"),
    "en": ("English", "English"),
    "el": ("Greek", "Ελληνικά"),
    "pl": ("Polish", "Polski"),
    "cs": ("Czech", "Čeština"),
    "uk": ("Ukrainian", "Українська"),
    "nl": ("Dutch", "Nederlands"),
    "sv": ("Swedish", "Svenska"),
    "th": ("Thai", "ภาษาไทย"),
    "ar": ("Modern Standard Arabic", "العربية"),
    "hi": ("Hindi (Devanagari)", "हिन्दी"),
    "ru": ("Russian", "Русский"),
    "fr": ("French", "Français"),
    "de": ("German", "Deutsch"),
    "es": ("Spanish", "Español"),
    "pt": ("Portuguese", "Português"),
    "it": ("Italian", "Italiano"),
    "vi": ("Vietnamese", "Tiếng Việt"),
    "id": ("Indonesian", "Bahasa Indonesia"),
    "tr": ("Turkish", "Türkçe"),
}

EURO6_LANGS = ("el", "pl", "cs", "uk", "nl", "sv")
NON_LATIN_CORE = ("ja", "ko", "zh", "th", "ar", "hi", "ru")
LATIN_CORE = ("fr", "de", "es", "pt", "it", "vi", "id", "tr")

PREAMBLE_RX = re.compile(
    r"^\s*(?:here\s+(?:is|are)\s+(?:the\s+)?(?:translation|translated|natural|revised|updated)|"
    r"sure[,!.:]|certainly[,!.:]|of\s+course[,!.:]|below\s+is|"
    r"translation\s*:|translated\s+text\s*:|output\s*:|"
    r"\*\*[^*\n]{1,40}:\*\*|#{1,4}\s+|---\s*$|"
    r"以下に|翻訳結果|こちらが|번역 결과|다음은\s+번역|以下是翻译)",
    re.I | re.M,
)

TRAILING_NOTE_RX = re.compile(
    r"(?:\n\s*(?:note|notes|translator'?s?\s+note|explanation|commentary|syllable|mora|character\s+count|참고|주석|注|補足|说明|注釈)\s*[:：]|"
    r"[（(]\s*(?:仮名|音数|文字数|モーラ|음절|글자|syllable|mora|char|word|literal|lit\.|note)[^)）\n]{0,60}[)）]\s*$|"
    r"\n\s*[※\*]\s*(?:音数|文字数|注|Note|참고))",
    re.I,
)

BOLD_OR_HDR_RX = re.compile(r"\*\*[^*\n]{1,60}\*\*|^#{1,4}\s+", re.M)
ZH_PUNCT_IN_JA_RX = re.compile(r"[，；]")
SIMP_HANZI = P4L._load_zh_simp_only()

DOMAINS = [
    "coastal weather observatory", "artisan bakery & sourdough fermentation", "urban tramway electrification",
    "botanical conservatory & rare orchids", "independent bookstore & printmaking", "marine archaeology shipwreck",
    "alpine mountaineering & glacier monitoring", "symphony orchestra acoustics", "precision watchmaking workshop",
    "renewable microgrid storage", "community ceramic kiln studio", "historical map restoration",
    "night-market street food stalls", "regional rail timetable software", "observational astronomy & comets",
    "beekeeping & wildflower meadows", "traditional wooden shipbuilding", "biomedical imaging lab notes",
    "public library archive digitization", "ceramic tea ware & kiln glazes", "freight harbor logistics",
    "film sound design & foley studio", "agricultural soil sensor telemetry", "bicycle frame welding shop",
    "mountain hot-spring inn hospitality", "river ferry navigation safety", "children's museum science exhibit",
    "geothermal greenhouse tomatoes", "custom mechanical keyboard firmware", "architectural timber joinery",
    "high-altitude coffee roasting", "maritime lighthouse automation", "vintage camera lens repair",
    "epidemiology field clinic report", "classical guitar luthier notes", "wildlife corridor bridge engineering",
    "nordic winter ferry icebreaking", "silk textile loom preservation", "commercial flight dispatch briefing",
    "indie puzzle game dialogue & lore", "cooperative credit union mobile app", "municipal water filtration plant",
]

GENRES = [
    "concise regional news dispatch",
    "literary fiction narrative passage",
    "everyday conversational dialogue between two people",
    "practical step-by-step how-to instructions",
    "software UI tooltip, error banner, and confirmation copy",
    "short encyclopedia entry on a craft or natural phenomenon",
    "colloquial idiom-rich personal letter or journal note",
    "technical troubleshooting note with domain terms",
    "travel guidebook blurb with vivid sensory phrasing",
    "fantasy or mystery game scene with character dialogue",
]

PROMPT_STYLES_EN = [
    "Translate the following into natural {tgt_en}. Output only the translation.\n\n{src}",
    "Render this into idiomatic {tgt_en} without adding notes or headers:\n\n{src}",
    "Please translate into {tgt_en} (direct translation only, no preamble):\n\n{src}",
    "Convert the passage below into smooth, natural {tgt_en}:\n\n{src}",
    "Translate into {tgt_en}. Return solely the translated text.\n\n{src}",
]

PROMPT_STYLES_LOCAL: dict[str, list[str]] = {
    "ja": [
        "次の文章を自然な日本語に翻訳してください。訳文のみ出力してください。\n\n{src}",
        "以下のテキストを違和感のない日本語に訳してください（注釈・前置き不要）。\n\n{src}",
    ],
    "ko": [
        "다음 글을 자연스러운 한국어로 번역해 주세요. 번역문만 출력하세요.\n\n{src}",
        "아래 문장을 매끄러운 한국어로 옮겨 주세요(설명이나 머릿말 없이 번역만).\n\n{src}",
    ],
    "zh": [
        "请将以下内容翻译成自然流畅的简体中文，仅输出译文：\n\n{src}",
    ],
    "el": [
        "Μετάφρασε το παρακάτω κείμενο σε φυσικά ελληνικά. Δώσε μόνο τη μετάφραση:\n\n{src}",
    ],
    "pl": [
        "Przetłumacz poniższy tekst na naturalny język polski. Podaj wyłącznie tłumaczenie:\n\n{src}",
    ],
    "cs": [
        "Přelož následující text do přirozené češtiny. Vypiš pouze překlad:\n\n{src}",
    ],
    "uk": [
        "Переклади наведений текст природною українською мовою. Виведи лише переклад:\n\n{src}",
    ],
    "nl": [
        "Vertaal de volgende tekst naar natuurlijk Nederlands. Geef alleen de vertaling:\n\n{src}",
    ],
    "sv": [
        "Översätt följande text till naturlig svenska. Skriv endast översättningen:\n\n{src}",
    ],
    "de": [
        "Übersetze den folgenden Text in natürliches Deutsch. Gib nur die Übersetzung aus:\n\n{src}",
    ],
    "fr": [
        "Traduis le texte suivant en français naturel. Donne uniquement la traduction :\n\n{src}",
    ],
    "es": [
        "Traduce el siguiente texto a un español natural. Devuelve solo la traducción:\n\n{src}",
    ],
}


# ---------------------------------------------------------------------------
# Text Normalization, Contamination Guard & Script-Purity Oracle
# ---------------------------------------------------------------------------


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _is_cjk_dense(s: str) -> bool:
    if not s:
        return False
    cjk = sum(1 for c in s if "\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7a3")
    return cjk / max(1, len(s)) >= 0.25


def _extract_content_body(text: str) -> str:
    """Extract the content-bearing body paragraph (excluding generic translation instruction headers)."""
    paras = [_norm_ws(p) for p in str(text or "").split("\n\n") if _norm_ws(p)]
    if len(paras) >= 2:
        tail = [p for p in paras[1:] if len(p) >= 20]
        if tail:
            best_tail = max(tail, key=len)
            if not (len(paras[0]) >= 240 and len(paras[0]) > 2 * len(best_tail)):
                return best_tail
    return _norm_ws(text)


def _shingles(text: str) -> set[str]:
    s = _extract_content_body(text).casefold()
    if len(s) < 24:
        return set()
    win = 24 if _is_cjk_dense(s) else 48
    if len(s) < win:
        return set()
    step = max(8, win // 3)
    return {s[i : i + win] for i in range(0, len(s) - win + 1, step)}


class ContaminationGuard:
    """Blocks exact matches AND normalized 48-char (24-char CJK) content-body substring matches against all benchmarks."""

    def __init__(self) -> None:
        self.exact: set[str] = set()
        self.shingle_set: set[str] = set()
        self.sources_loaded: dict[str, int] = {}

    def _add_text(self, text: str) -> None:
        s = _norm_ws(text)
        if len(s) < 16:
            return
        self.exact.add(s.casefold())
        self.shingle_set.update(_shingles(text))

    def _add_any(self, val: Any) -> None:
        if isinstance(val, str):
            self._add_text(val)
        elif isinstance(val, list):
            for item in val:
                self._add_any(item)
        elif isinstance(val, dict):
            for k in ("content", "text", "prompt", "source", "src", "source_text", "original_text", "s"):
                if k in val:
                    self._add_any(val[k])

    def _ingest_jsonl_fields(self, label: str, path: Path, keys: tuple[str, ...]) -> None:
        if not path.is_file():
            return
        n = 0
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n += 1
            for k in keys:
                if k in obj:
                    self._add_any(obj.get(k))
            for t in obj.get("turns") or []:
                if isinstance(t, dict) and t.get("content"):
                    self._add_text(str(t["content"]))
            for m in obj.get("messages") or []:
                if isinstance(m, dict) and m.get("content"):
                    self._add_text(str(m["content"]))
            ref = obj.get("ref") or {}
            if isinstance(ref, dict):
                for sf in (ref.get("seed_files") or {}).values():
                    if isinstance(sf, str):
                        self._add_text(sf)
                for it in ref.get("items") or []:
                    if isinstance(it, dict) and it.get("src"):
                        self._add_text(str(it["src"]))
            for ent in obj.get("entries") or []:
                if isinstance(ent, dict) and ent.get("s"):
                    self._add_text(str(ent["s"]))
        self.sources_loaded[label] = n

    @classmethod
    def load_all(cls, *, eval_dir: Path, val_dir: Path | None = None) -> ContaminationGuard:
        guard = cls()
        s = get_settings()
        if eval_dir.is_dir():
            for p in sorted(eval_dir.glob("*.jsonl")):
                guard._ingest_jsonl_fields(f"eval/{p.name}", p, ("prompt", "user", "text", "source", "question"))
        if val_dir and val_dir.is_dir():
            for p in sorted(val_dir.glob("*.jsonl")):
                guard._ingest_jsonl_fields(f"val/{p.name}", p, ("prompt", "user"))
        ib = s.resolve(s.ibench_dir)
        for rel, keys in (
            ("sandglass/sandglass_bench.jsonl", ("source", "src", "source_text", "text", "prompt", "input")),
            ("insttrans/data/test.jsonl", ("source", "src", "source_text", "text", "prompt", "input", "instruction")),
            ("meme/data/test.jsonl", ("original_text", "source", "src", "text", "prompt", "input", "sentence")),
        ):
            guard._ingest_jsonl_fields(f"ibench/{rel}", ib / rel, keys)
        ext = s.resolve(s.runs_dir) / "ext"
        guard._ingest_jsonl_fields(
            "ext/pfgen", ext / "pfgen-bench" / "data" / "questions.jsonl", ("question", "prompt", "text")
        )
        guard._ingest_jsonl_fields(
            "ext/ja-clean", ext / "qwen4-ja-clean" / "p3" / "dev_prompts.jsonl", ("prompt", "text", "user")
        )
        he = s.resolve(s.humaneval_data)
        guard._ingest_jsonl_fields("ext/humaneval", he, ("prompt", "canonical_solution"))
        return guard

    def is_contaminated(self, *texts: str) -> bool:
        for txt in texts:
            s = _norm_ws(txt)
            if not s:
                continue
            if s.casefold() in self.exact:
                return True
            if self.shingle_set.intersection(_shingles(txt)):
                return True
        return False


def detect_text_lang(text: str) -> str:
    """Detect language code (from 22 supported languages) directly from text content via lingua + dominant script."""
    body = P4L.PAREN_GLOSS.sub(" ", P4L.QUOTED.sub(" ", P4L.prose(text))).strip()
    if not body:
        body = P4L.prose(text).strip()
    if not body:
        return "?"
    letters = P4L.LETTER.findall(body)
    n_let = max(1, len(letters))
    # Require genuine script dominance (>=25% of letters or >=3 when short) so a single quoted/math gloss never hijacks detection
    dom = max(3, n_let // 4)
    n_ja_kana = sum(1 for c in letters if "\u3040" <= c <= "\u30ff")
    n_ko = sum(1 for c in letters if "\uac00" <= c <= "\ud7a3")
    n_el = sum(1 for c in letters if "\u0370" <= c <= "\u03ff")
    n_th = sum(1 for c in letters if "\u0e00" <= c <= "\u0e7f")
    n_ar = sum(1 for c in letters if "\u0600" <= c <= "\u06ff")
    n_hi = sum(1 for c in letters if "\u0900" <= c <= "\u097f")
    n_han = sum(1 for c in letters if "\u4e00" <= c <= "\u9fff")
    cyr = [c.casefold() for c in letters if "\u0400" <= c <= "\u052f"]
    if n_ja_kana >= 2 and (n_ja_kana + n_han) >= dom:
        return "ja"
    if n_ko >= dom:
        return "ko"
    if n_el >= dom:
        return "el"
    if n_th >= dom:
        return "th"
    if n_ar >= dom:
        return "ar"
    if n_hi >= dom:
        return "hi"
    if len(cyr) >= dom:
        if any(c in "ґєїі" for c in cyr):
            return "uk"
        if any(c in "ёъыэ" for c in cyr):
            return "ru"
    if n_han >= dom and n_ja_kana == 0:
        return "zh"
    vals = P4L.detector().compute_language_confidence_values(body)
    if vals:
        code = vals[0].language.iso_code_639_1.name.lower()
        if code == "ms":
            code = "id"
        if code in LANG_META:
            return code
    return "?"


def detect_row_target_lang(row: dict[str, Any]) -> str:
    """Infer target language strictly from explicit metadata or actual assistant response text (never from `id`)."""
    if row.get("lang") in LANG_META:
        return str(row["lang"])
    ass_answers = [
        (t.get("answer") or "").strip()
        for t in (row.get("turns") or [])
        if t.get("role") == "assistant" and (t.get("answer") or "").strip()
    ]
    if not ass_answers:
        return "?"
    if len(ass_answers) >= 2:
        detected = {detect_text_lang(a) for a in ass_answers} - {"?"}
        if len(detected) >= 2:
            return "multi"
        if len(detected) == 1:
            return next(iter(detected))
    return detect_text_lang(ass_answers[-1])


def clean_focus_for_direct_answer(
    answer: str,
    existing_focus: list[Any] | None = None,
    *,
    opening_chars: int = 12,
    weight: float = 1.5,
) -> list[list[Any]]:
    """Attach clean opening `[0, K, w]` + `at_end` `[len(ans), len(ans), w]` focus while capping legacy weights."""
    ans = (answer or "").strip()
    n = len(ans)
    if n == 0:
        return []
    spans: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    # 1) Opening anti-preamble anchor
    k_open = min(n, opening_chars)
    spans.append([0, k_open, weight])
    seen.add((0, k_open))
    # 2) Preserve audited linguistic edit spans (capped at 2.0 so no 3.0 note/format distortion survives)
    for item in existing_focus or []:
        if not isinstance(item, list) or len(item) < 2:
            continue
        s, e = int(item[0]), int(item[1])
        w = float(item[2]) if len(item) >= 3 else 1.5
        if s < 0 or e < s or e > n:
            continue
        w = min(max(w, 1.0), 2.0)
        if (s, e) in seen:
            continue
        spans.append([s, e, w])
        seen.add((s, e))
    # 3) Exact `<|im_end|>` anti-trailing-note anchor (`train_lora.py:647`)
    if (n, n) not in seen:
        spans.append([n, n, weight])
    return spans


# Space-separated non-Latin scripts (Greek, Cyrillic, Arabic, Devanagari) glued directly to Latin letters
# Excludes CJK/Korean/Thai (where acronyms like `TIG溶接`, `RPG의` legitimately touch native text)
# and standalone Arabic conjunction `و` before uppercase acronyms (`وT2`).
GLUED_MIXED_SCRIPT_RX = re.compile(
    r"(?:[A-Za-z\u00c0-\u024f][\u0370-\u03ff\u0400-\u052f\u0600-\u06ff\u0900-\u097f])|"
    r"(?:[\u0370-\u03ff\u0400-\u052f\u0600-\u06ff\u0900-\u097f][a-z\u00e0-\u024f])|"
    r"(?:(?:[\u0370-\u03ff\u0400-\u052f\u0900-\u097f]|(?<=[\u0600-\u06ff])\u0648|[\u0600-\u0647\u0649-\u06ff])[A-Z\u00c0-\u00df])"
)
_GREEK_ENCLITIC_FOLLOW = r"(?![\u0370-\u03ff])(?!\s+(?:μου|σου|του|της|μας|σας|τους|με|σε|τον|την|το|τα)\b)"
GREEK_BAD_ORTHO_RX = re.compile(
    r"ς[\u0370-\u03ff]|"  # mid-word final sigma (e.g. φλάςιν)
    r"[\u03b1-\u03c9\u03ac-\u03ce][\u0391-\u03a9\u0386-\u038f]|"  # mid-word uppercase Greek (e.g. υποΔαφος)
    r"[\u0370-\u03ff]*[\u03ac-\u03af\u03cc-\u03ce][\u0370-\u03ff]{0,3}[\u03ac-\u03af\u03cc-\u03ce][\u0370-\u03ff]*"
    + _GREEK_ENCLITIC_FOLLOW
)


def has_think_loop(think: str) -> str | None:
    """Detect degenerate repetition or self-canceling `(no)` oscillation inside `<think>`."""
    th = (think or "").strip()
    if not th:
        return None
    if th.lower().count("(no)") >= 6:
        return "think_no_loop"
    s = _norm_ws(th)
    if len(s) >= 200:
        counts: collections.Counter[str] = collections.Counter()
        for i in range(0, len(s) - 25, 5):
            sub = s[i : i + 25]
            # Ignore decorative ASCII rule dividers (`====`, `----`) and whitespace-heavy code indentation
            if len(re.findall(r"[^\W\d_]", sub)) < 12:
                continue
            counts[sub] += 1
            if counts[sub] >= 6:
                return "think_ngram_loop"
    return None


def check_multilingual_answer(
    answer: str,
    tgt: str,
    user_prompt: str,
    *,
    single_line: bool = False,
    allow_bold: bool = False,
    strict_ja_conv: bool = False,
) -> str | None:
    """Return None if clean, else a concise rejection reason."""
    ans = (answer or "").strip()
    if len(ans) < 4:
        return "too_short"
    if PREAMBLE_RX.search(ans):
        return "preamble"
    if TRAILING_NOTE_RX.search(ans):
        return "trailing_note"
    if not allow_bold and BOLD_OR_HDR_RX.search(ans):
        return "bold_or_header"
    if single_line and "\n" in ans:
        return "multiline"
    if tgt not in LANG_META:
        return None
    # Script purity via exact p4_lang oracle
    fw = P4L.foreign_where(ans, tgt, user_prompt)
    if fw:
        return f"foreign_script:{fw[0][:12]}"
    keep_langs = {"id", "ms"} if tgt == "id" else {tgt}
    off_l, tot_l = P4L.other_letters(ans, keep=keep_langs, tgt=tgt)
    if tot_l >= 20 and off_l > 0:
        return f"other_lang:{off_l}/{tot_l}"
    if tgt == "ja":
        if any(ch in SIMP_HANZI for ch in ans if ch not in user_prompt):
            return "ja_simp_hanzi"
        if ZH_PUNCT_IN_JA_RX.search(ans):
            return "ja_zh_punct"
        if strict_ja_conv:
            # Disallow stray unrequested English prose runs (>=4 ASCII letters not in user prompt)
            for m in re.finditer(r"\b[A-Za-z]{4,}\b", P4L.prose(ans)):
                tok = m.group(0)
                if tok.lower() not in user_prompt.lower() and tok.upper() not in ("HTTP", "HTTPS", "JSON", "HTML", "WIFI", "GPS"):
                    return f"ja_unrequested_en:{tok}"
    if tgt == "uk" and any(ch in "ыэъёЫЭЪЁ" for ch in ans if ch not in user_prompt):
        return "uk_ru_letters"
    # Catch glued Latin+non-Latin script monsters (e.g. şiddερές, memperkenalkanώντας, неnewtonian)
    ans_prose = P4L.QUOTED.sub(" ", P4L.prose(ans))
    for m in GLUED_MIXED_SCRIPT_RX.finditer(ans_prose):
        tok_ctx = ans_prose[max(0, m.start() - 4) : min(len(ans_prose), m.end() + 4)]
        if m.group(0) not in user_prompt and tok_ctx not in user_prompt:
            return f"glued_mixed_script:{m.group(0)}"
    if tgt == "el" and GREEK_BAD_ORTHO_RX.search(ans_prose):
        return "el_bad_ortho"
    return None


# ---------------------------------------------------------------------------
# OpenAI-Compatible Client for Basalt (Gemma-4 & Qwen4 Stock)
# ---------------------------------------------------------------------------


def _chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = False,
    tools: list[dict[str, Any]] | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    ctk: dict[str, Any] = {}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
        if reasoning_effort in ("none", "off"):
            ctk["enable_thinking"] = False
    if preserve_thinking:
        ctk["preserve_thinking"] = True
    if ctk:
        body["chat_template_kwargs"] = ctk
    if tools:
        body["tools"] = tools
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    choice = raw["choices"][0]
    msg = choice["message"]
    think = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    ans = (msg.get("content") or "").strip()
    # Fallback split if model emitted inline <think>...</think>
    if not think and "<think>" in ans and "</think>" in ans:
        m = re.search(r"<think>([\s\S]*?)</think>\s*([\s\S]*)", ans)
        if m:
            think, ans = m.group(1).strip(), m.group(2).strip()
    return {
        "think": think,
        "answer": ans,
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason") or "",
    }


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


# ---------------------------------------------------------------------------
# Subcommand 1: Curate Clean Base from data_r4/
# ---------------------------------------------------------------------------


def _write_category_readmes(out_dir: Path) -> None:
    descs = {
        "core_translation": "Balanced 22-language high & off direct translations + clean JA conversation (`r5`).",
        "euro6_multilingual": "Balanced Euro6 (`el, pl, cs, uk, nl, sv`) translations and native tasks (`r5`).",
        "transliteration_sfx": "Clean transliteration, proper names, and sound-effect translations (`r5`).",
        "multiturn_conversation": "Clean multi-turn language switching conversations across 22 languages (`r5`).",
        "capability_anchors": "100% on-policy unmodified `stock` `kl_only: true` general/coding/math preservation anchors.",
        "tool_calling_batch": "100% on-policy unmodified `stock` `kl_only: true` `xhigh`/`high` agentic tool anchors.",
        "loop_exit_antidotes": "Intentionally empty in `r5` (no synthetic loop-exit SFT prefixes).",
        "validation": "Strictly disjoint multilingual validation sets (`0/0/0` Train/Val/Eval overlap).",
    }
    for cat, desc in descs.items():
        d = out_dir / cat
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(f"# {cat}\n\n{desc}\n", encoding="utf-8", newline="\n")
    (out_dir / "loop_exit_antidotes" / ".intentionally_empty").write_text(
        "Intentionally empty in r5 clean-slate build.\n", encoding="utf-8", newline="\n"
    )


@app.command("curate-base")
def curate_base(
    src_dir: Annotated[Path, typer.Option("--src-dir")] = Path("data_r4"),
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data_r5"),
    max_en_high: Annotated[int, typer.Option("--max-en-high")] = 180,
    max_en_off: Annotated[int, typer.Option("--max-en-off")] = 180,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Curate clean audited non-agentic rows from `data_r4/` into `data_r5/` with balanced `-> en` & dual focus."""
    src_root = resolve_path(src_dir)
    dst_root = resolve_path(out_dir)
    _write_category_readmes(dst_root)

    # 1) Copy disjoint validation splits
    val_map = {
        "val-r4-core.jsonl": "val-r5-core.jsonl",
        "val-r4-euro6-translit.jsonl": "val-r5-euro6-translit.jsonl",
        "val-r4-multiturn.jsonl": "val-r5-multiturn.jsonl",
    }
    for src_name, dst_name in val_map.items():
        sp = src_root / "validation" / src_name
        if sp.is_file():
            (dst_root / "validation" / dst_name).write_text(sp.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    guard = ContaminationGuard.load_all(eval_dir=REPO_ROOT / "data" / "eval_suites", val_dir=dst_root / "validation")
    rng = random.Random(seed)
    stats = collections.Counter()

    shard_specs = [
        ("core_translation", "05_r4_core_high.jsonl", "05_r5_curated_core_high.jsonl", True),
        ("core_translation", "05_r4_core_off.jsonl", "05_r5_curated_core_off.jsonl", True),
        ("euro6_multilingual", "05_r4_euro6_high.jsonl", "05_r5_curated_euro6_high.jsonl", True),
        ("euro6_multilingual", "05_r4_euro6_off.jsonl", "05_r5_curated_euro6_off.jsonl", True),
        ("transliteration_sfx", "05_r4_translit_high.jsonl", "05_r5_curated_translit_high.jsonl", True),
        ("transliteration_sfx", "05_r4_translit_off.jsonl", "05_r5_curated_translit_off.jsonl", True),
        ("multiturn_conversation", "05_r4_multiturn_thinking.jsonl", "05_r5_curated_multiturn_thinking.jsonl", False),
        ("multiturn_conversation", "05_r4_multiturn_u4.jsonl", "05_r5_curated_multiturn_u4.jsonl", False),
    ]

    en_high_pool: list[tuple[str, str, dict[str, Any]]] = []
    en_off_pool: list[tuple[str, str, dict[str, Any]]] = []
    kept_by_file: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    seen_prompts: set[str] = set()

    for cat, src_name, dst_name, is_direct_trans in shard_specs:
        sp = src_root / cat / src_name
        if not sp.is_file():
            continue
        for raw in sp.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            rid = str(obj.get("id") or "")
            grp = str(obj.get("group") or "")
            eff = str(obj.get("effort") or "off")
            turns = obj.get("turns") or []
            user_turns = [str(t.get("content") or "") for t in turns if t.get("role") == "user"]
            u0 = user_turns[0] if user_turns else ""
            if "note" in grp.lower() or re.search(
                r"\badd\s+a\s+short\s+note\b|\btranslator'?s?\s+note\b", u0, re.I
            ):
                stats["drop_note"] += 1
                continue
            u0_norm = _norm_ws(u0).casefold()
            if not u0_norm or u0_norm in seen_prompts:
                stats["drop_dup"] += 1
                continue
            if guard.is_contaminated(*user_turns):
                stats["drop_contam"] += 1
                continue

            # Check assistant answers for preamble / bold / trailing notes
            bad_reason = None
            for t in turns:
                if t.get("role") != "assistant":
                    continue
                ans = (t.get("answer") or "").strip()
                if eff in ("high", "xhigh") and not (t.get("think") or "").strip():
                    bad_reason = "empty_high_think"
                    break
                if PREAMBLE_RX.search(ans):
                    bad_reason = "preamble"
                    break
                if TRAILING_NOTE_RX.search(ans):
                    bad_reason = "trailing_note"
                    break
                if BOLD_OR_HDR_RX.search(ans):
                    bad_reason = "bold_or_header"
                    break
            if bad_reason:
                stats[f"drop_{bad_reason}"] += 1
                continue

            # Attach dual opening + `at_end` focus on all clean direct-translation rows
            tgt = detect_row_target_lang(obj)
            if tgt in LANG_META:
                obj["lang"] = tgt
            if is_direct_trans:
                for t in turns:
                    if t.get("role") == "assistant" and (t.get("answer") or "").strip():
                        t["focus"] = clean_focus_for_direct_answer(t["answer"], t.get("focus"))
            else:
                # Clamp any legacy 3.0 focus in clean multi-turn rows
                for t in turns:
                    if t.get("role") == "assistant" and t.get("focus"):
                        ans = (t.get("answer") or "").strip()
                        n = len(ans)
                        t["focus"] = [
                            [int(f[0]), int(f[1]), min(float(f[2]) if len(f) >= 3 else 1.5, 2.0)]
                            for f in t["focus"]
                            if isinstance(f, list) and len(f) >= 2 and 0 <= int(f[0]) <= int(f[1]) <= n
                        ] or None

            # Re-namespace ID cleanly (`r4-` -> `r5c-`) and validate with Pydantic
            obj["id"] = "r5c-" + rid.removeprefix("r4-")
            obj["part"] = f"r5-curated-{eff}"
            parse_training_row(obj)
            seen_prompts.add(u0_norm)

            if tgt == "en":
                if eff in ("high", "xhigh"):
                    en_high_pool.append((cat, dst_name, obj))
                else:
                    en_off_pool.append((cat, dst_name, obj))
            else:
                kept_by_file[(cat, dst_name)].append(obj)
                stats["kept_non_en"] += 1

    # Stratified downsample of `-> en` balanced across detected source-text languages
    def _select_en(pool: list[tuple[str, str, dict[str, Any]]], cap: int) -> list[tuple[str, str, dict[str, Any]]]:
        by_src: dict[str, list[tuple[str, str, dict[str, Any]]]] = collections.defaultdict(list)
        for item in pool:
            turns_i = item[2].get("turns") or []
            u_txt = next((str(t.get("content") or "") for t in turns_i if t.get("role") == "user"), "")
            src_l = detect_text_lang(_extract_content_body(u_txt))
            by_src[src_l].append(item)
        for lst in by_src.values():
            rng.shuffle(lst)
        out: list[tuple[str, str, dict[str, Any]]] = []
        keys = sorted(by_src)
        while len(out) < cap and any(by_src[k] for k in keys):
            for k in keys:
                if by_src[k] and len(out) < cap:
                    out.append(by_src[k].pop())
        return out

    sel_en_hi = _select_en(en_high_pool, max_en_high)
    sel_en_off = _select_en(en_off_pool, max_en_off)
    for cat, dst_name, obj in sel_en_hi + sel_en_off:
        kept_by_file[(cat, dst_name)].append(obj)
    stats["kept_en_high"] = len(sel_en_hi)
    stats["drop_en_high_cap"] = len(en_high_pool) - len(sel_en_hi)
    stats["kept_en_off"] = len(sel_en_off)
    stats["drop_en_off_cap"] = len(en_off_pool) - len(sel_en_off)

    total_written = 0
    for (cat, dst_name), rows in sorted(kept_by_file.items()):
        out_p = dst_root / cat / dst_name
        out_p.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
            newline="\n",
        )
        total_written += len(rows)
        typer.echo(f"  wrote {cat}/{dst_name}: {len(rows)} rows")
    typer.echo(f"[curate-base] TOTAL={total_written} | stats={dict(stats)}")


# ---------------------------------------------------------------------------
# Subcommand 2: Fresh Gemma-4-31B Multilingual Drafting
# ---------------------------------------------------------------------------


def _build_starved_high_specs() -> list[dict[str, Any]]:
    """Build deterministic drafting specs for starved `high`-effort non-EN targets."""
    targets: list[tuple[str, int, str]] = [
        ("ja", 140, "core_translation"),
        ("ko", 65, "core_translation"),
        ("zh", 65, "core_translation"),
        ("th", 65, "core_translation"),
        ("ar", 65, "core_translation"),
        ("hi", 65, "core_translation"),
        ("ru", 65, "core_translation"),
        ("fr", 30, "core_translation"),
        ("de", 30, "core_translation"),
        ("es", 30, "core_translation"),
        ("pt", 30, "core_translation"),
        ("it", 30, "core_translation"),
        ("vi", 30, "core_translation"),
        ("id", 30, "core_translation"),
        ("tr", 30, "core_translation"),
        ("el", 70, "euro6_multilingual"),
        ("pl", 70, "euro6_multilingual"),
        ("cs", 70, "euro6_multilingual"),
        ("uk", 70, "euro6_multilingual"),
        ("nl", 70, "euro6_multilingual"),
        ("sv", 70, "euro6_multilingual"),
    ]
    src_pools: dict[str, list[str]] = {
        "ja": ["en", "en", "ko", "zh", "fr", "de", "es"],
        "ko": ["en", "en", "ja", "zh", "de", "fr"],
        "zh": ["en", "en", "ja", "ko", "fr", "es"],
        "uk": ["en", "en", "ru", "pl", "de", "fr"],
        "el": ["en", "en", "fr", "de", "it", "es"],
    }
    specs: list[dict[str, Any]] = []
    idx = 0
    for tgt, count, cat in targets:
        srcs = src_pools.get(tgt, ["en", "en", "en", "fr", "de", "es", "ja", "ko"])
        for i in range(count):
            src = srcs[i % len(srcs)]
            if src == tgt:
                src = "en"
            domain = DOMAINS[(idx * 13 + i * 5) % len(DOMAINS)]
            genre = GENRES[(idx * 3 + i * 7 + (i // 10)) % len(GENRES)]
            specs.append(
                {
                    "id": f"r5-hi-{src}2{tgt}-{i:03d}",
                    "cat": cat,
                    "src": src,
                    "tgt": tgt,
                    "domain": domain,
                    "genre": genre,
                    "seed": idx * 97 + i,
                }
            )
            idx += 1
    return specs


def _build_direct_off_specs() -> list[dict[str, Any]]:
    """Build 480 `effort='off'` single-line direct & length/mora/syllable/format constrained translation specs."""
    all_tgt = [
        "ja", "ko", "zh", "el", "pl", "cs", "uk", "nl", "sv",
        "th", "ar", "hi", "ru", "fr", "de", "es", "pt", "it", "vi", "id", "tr", "en",
    ]
    # Heavier weight on ja/ko/zh/euro6/non-Latin where Sandglass & InstTrans formatting matter most
    weights = {
        "ja": 42, "ko": 36, "zh": 28, "el": 26, "pl": 24, "cs": 24, "uk": 24, "nl": 22, "sv": 22,
        "th": 22, "ar": 22, "hi": 22, "ru": 22, "fr": 18, "de": 18, "es": 18, "pt": 16, "it": 16,
        "vi": 16, "id": 14, "tr": 16, "en": 12,
    }
    modes = [
        "single_line_direct",
        "subtitle_length_constrained",
        "syllable_mora_constrained",
        "ui_placeholder_preserved",
        "register_strict_direct",
    ]
    specs: list[dict[str, Any]] = []
    idx = 0
    for tgt in all_tgt:
        n = weights[tgt]
        for i in range(n):
            src = "en" if tgt != "en" else ("ja" if i % 3 == 0 else ("ko" if i % 3 == 1 else "de"))
            if tgt != "en" and i % 4 == 3:
                src = ("ja" if tgt in ("ko", "zh") else ("de" if tgt in EURO6_LANGS else "fr"))
                if src == tgt:
                    src = "en"
            specs.append(
                {
                    "id": f"r5-off-{src}2{tgt}-{i:03d}",
                    "src": src,
                    "tgt": tgt,
                    "mode": modes[i % len(modes)],
                    "domain": DOMAINS[(idx * 11 + i * 5) % len(DOMAINS)],
                    "seed": 50000 + idx,
                }
            )
            idx += 1
    return specs


def _build_ja_clean_specs() -> list[dict[str, Any]]:
    """Build 320 natural Japanese-in -> Japanese-out specs (160 high + 160 off)."""
    categories = [
        "daily_practical_advice", "seasonal_food_and_cooking", "travel_itinerary_recommendation",
        "science_concept_plain_explanation", "workplace_polite_email_drafting", "short_creative_scene",
        "cultural_etiquette_comparison", "health_habit_and_sleep_tips", "book_or_film_mood_recommendation",
        "craft_hobby_beginner_guide", "local_history_and_architecture", "household_troubleshooting",
        "gardening_and_plants", "public_transit_and_packing", "career_and_study_planning",
        "environmental_sustainability_tips",
    ]
    specs: list[dict[str, Any]] = []
    for i in range(320):
        eff = "high" if i < 160 else "off"
        specs.append(
            {
                "id": f"r5-jaclean-{eff}-{i:03d}",
                "effort": eff,
                "topic": categories[i % len(categories)],
                "domain": DOMAINS[(i * 13 + 7) % len(DOMAINS)],
                "seed": 80000 + i,
            }
        )
    return specs


def _build_multiturn_specs() -> list[dict[str, Any]]:
    """Build 90 clean 3-turn 22-language switching specs (45 high + 45 off)."""
    triples = [
        ("en", "ja", "ko"), ("ja", "ko", "el"), ("en", "pl", "cs"), ("de", "uk", "nl"),
        ("fr", "sv", "ja"), ("ko", "zh", "th"), ("en", "ar", "hi"), ("es", "pt", "it"),
        ("ru", "uk", "pl"), ("en", "el", "tr"), ("ja", "vi", "id"), ("nl", "sv", "de"),
        ("cs", "pl", "uk"), ("ko", "ja", "fr"), ("zh", "en", "el"), ("th", "ja", "ko"),
        ("ar", "fr", "es"), ("hi", "en", "ja"),
    ]
    specs: list[dict[str, Any]] = []
    for i in range(90):
        eff = "high" if i < 45 else "off"
        l1, l2, l3 = triples[i % len(triples)]
        specs.append(
            {
                "id": f"r5-mt-{eff}-{l1}-{l2}-{l3}-{i:03d}",
                "effort": eff,
                "langs": (l1, l2, l3),
                "domain": DOMAINS[(i * 17 + 3) % len(DOMAINS)],
                "seed": 90000 + i,
            }
        )
    return specs


def _draft_one_starved_high(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | str:
    src_name = LANG_META[spec["src"]][0]
    tgt_name = LANG_META[spec["tgt"]][0]
    last_reason = "unknown"
    for attempt in range(2):
        gen_sys = (
            "You write original, vivid, natural source passages for a translation dataset. "
            'Return ONLY a JSON object: {"source": "..."}. No markdown fences, no commentary.'
        )
        gen_usr = (
            f"Write ONE original {src_name} passage ({'30-80' if spec['src'] in ('ja','zh','ko') else '40-100'} "
            f"{'characters' if spec['src'] in ('ja','zh') else 'words'}) in the genre of '{spec['genre']}' "
            f"about '{spec['domain']}' (variation #{spec['seed'] + attempt * 1009}). "
            f"Use concrete specific details, natural phrasing, zero clichés, and NO bold markdown."
        )
        r1 = _chat_completion(
            api_base, model, [{"role": "system", "content": gen_sys}, {"role": "user", "content": gen_usr}],
            temperature=0.95, max_tokens=512, reasoning_effort="none",
        )
        obj1 = _extract_json_obj(r1["answer"])
        src_txt = (obj1 or {}).get("source", "").strip()
        if len(src_txt) < 20:
            last_reason = "src_short"
            continue
        if guard.is_contaminated(src_txt) or GLUED_MIXED_SCRIPT_RX.search(P4L.prose(src_txt)):
            last_reason = "src_contam_or_mixed"
            continue

        local_tpls = PROMPT_STYLES_LOCAL.get(spec["tgt"], [])
        if local_tpls and (spec["seed"] % 3 == 0):
            user_prompt = local_tpls[spec["seed"] % len(local_tpls)].format(src=src_txt)
        else:
            user_prompt = PROMPT_STYLES_EN[spec["seed"] % len(PROMPT_STYLES_EN)].format(tgt_en=tgt_name, src=src_txt)

        r2 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": (
                        f"You are an expert literary and technical translator into {tgt_name}. "
                        "Think concisely (2-5 short points) then produce a natural, accurate, idiomatic translation. "
                        "Output ONLY the translated text — zero preamble, zero bold labels, zero trailing notes."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.55,
            max_tokens=4096,
            reasoning_effort="high",
        )
        think, ans = r2["think"], r2["answer"]
        if r2["finish_reason"] != "stop":
            last_reason = f"fr:{r2['finish_reason']}"
            continue
        if len(think) < 15:
            last_reason = "empty_think"
            continue
        th_loop = has_think_loop(think)
        if th_loop is not None:
            last_reason = th_loop
            continue
        if guard.is_contaminated(user_prompt, ans):
            last_reason = "ans_contam"
            continue
        ora = check_multilingual_answer(ans, spec["tgt"], user_prompt)
        if ora is not None:
            last_reason = f"ora:{ora}"
            continue
        min_ratio = 0.14 if spec["tgt"] in ("ja", "zh", "ko") else 0.25
        max_ratio = 6.0 if spec["src"] in ("ja", "zh", "ko") else 4.0
        if len(ans) < max(10, int(len(src_txt) * min_ratio)) or len(ans) > max(180, int(len(src_txt) * max_ratio)):
            last_reason = "len_ratio"
            continue
        row = {
            "id": spec["id"],
            "group": f"trans-{spec['tgt']}" if spec["cat"] == "euro6_multilingual" else f"r5-trans-{spec['tgt']}",
            "effort": "high",
            "tools": False,
            "history": "keep",
            "part": "r5-gemma4-high",
            "lang": spec["tgt"],
            "turns": [
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "think": think,
                    "answer": ans,
                    "focus": clean_focus_for_direct_answer(ans),
                },
            ],
        }
        parse_training_row(row)
        return row
    return last_reason


def _draft_one_direct_off(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | None:
    src_name = LANG_META[spec["src"]][0]
    tgt_name = LANG_META[spec["tgt"]][0]
    mode = spec["mode"]
    for attempt in range(2):
        # Step 1: Generate a concise single-line source sentence + tailored constraint prompt
        if mode == "ui_placeholder_preserved":
            extra_req = "Include 1-2 software placeholders such as {user}, %d, or {count} naturally in the sentence."
        elif mode == "syllable_mora_constrained":
            extra_req = "Make it a crisp, rhythmic dialogue or slogan line (8-18 words)."
        elif mode == "subtitle_length_constrained":
            extra_req = "Make it a natural spoken film/game subtitle line (8-16 words)."
        else:
            extra_req = "Make it a crisp, natural single-line sentence (10-22 words)."

        r1 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": "Return ONLY a JSON object {\"source\": \"...\"} with ONE single-line sentence (no newline). No markdown.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Write ONE original single-line {src_name} sentence about '{spec['domain']}' "
                        f"(variation #{spec['seed'] + attempt * 733}). {extra_req}"
                    ),
                },
            ],
            temperature=0.95,
            max_tokens=256,
            reasoning_effort="none",
        )
        src_txt = ((_extract_json_obj(r1["answer"]) or {}).get("source") or "").strip().replace("\n", " ")
        if (
            len(src_txt) < 12
            or "\n" in src_txt
            or guard.is_contaminated(src_txt)
            or GLUED_MIXED_SCRIPT_RX.search(P4L.prose(src_txt))
        ):
            continue

        if mode == "syllable_mora_constrained":
            unit = "mora" if spec["tgt"] == "ja" else ("syllables" if spec["tgt"] != "zh" else "characters")
            user_prompt = (
                f"Translate into concise, rhythmic {tgt_name} matching a tight spoken length "
                f"(keep the {unit} count compact for dubbing/subtitles). "
                f"Output ONLY the single translated line — do NOT print {unit} counts or notes.\n\n{src_txt}"
            )
        elif mode == "subtitle_length_constrained":
            user_prompt = (
                f"Translate into {tgt_name} as a single compact subtitle line (under 55 characters if possible). "
                f"Return ONLY the translated line with zero notes.\n\n{src_txt}"
            )
        elif mode == "ui_placeholder_preserved":
            user_prompt = (
                f"Translate this UI string into natural {tgt_name}, keeping all placeholders like {{...}} or %d intact. "
                f"Output only the translated line.\n\n{src_txt}"
            )
        elif mode == "register_strict_direct":
            reg = "polite formal" if (spec["seed"] % 2 == 0) else "natural casual"
            user_prompt = (
                f"Translate into {reg} {tgt_name}. Output only one clean translated line, no explanation.\n\n{src_txt}"
            )
        else:
            user_prompt = f"Translate into natural {tgt_name}. Output only the translation:\n\n{src_txt}"

        r2 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": (
                        f"Output ONLY a single clean translated line in {tgt_name}. "
                        "NEVER add explanations, syllable counts, parenthetical notes, quotes, or bold labels."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.45,
            max_tokens=384,
            reasoning_effort="none",
        )
        ans = r2["answer"].strip()
        if r2["finish_reason"] != "stop" or guard.is_contaminated(user_prompt, ans):
            continue
        if check_multilingual_answer(ans, spec["tgt"], user_prompt, single_line=True) is not None:
            continue
        # Verify placeholders survived if ui_placeholder_preserved
        if mode == "ui_placeholder_preserved":
            ph = re.findall(r"\{[a-zA-Z0-9_]+\}|%[sd]", src_txt)
            if any(p not in ans for p in ph):
                continue
        row = {
            "id": spec["id"],
            "group": f"r5-direct-off-{mode}",
            "effort": "off",
            "tools": False,
            "history": "keep",
            "part": "r5-gemma4-direct-off",
            "lang": spec["tgt"],
            "turns": [
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "think": "",
                    "answer": ans,
                    "focus": clean_focus_for_direct_answer(ans),
                },
            ],
        }
        parse_training_row(row)
        return row
    return None


def _draft_one_ja_clean(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | None:
    eff = spec["effort"]
    for attempt in range(2):
        r1 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": 'Return ONLY JSON {"prompt": "..."} containing one natural Japanese user question or request.',
                },
                {
                    "role": "user",
                    "content": (
                        f"Create ONE original, realistic Japanese user prompt in category '{spec['topic']}' "
                        f"inspired by '{spec['domain']}' (seed #{spec['seed'] + attempt * 613}). "
                        "Write strictly in natural modern Japanese (20-80 chars). No English words."
                    ),
                },
            ],
            temperature=0.95,
            max_tokens=256,
            reasoning_effort="none",
        )
        prompt_ja = ((_extract_json_obj(r1["answer"]) or {}).get("prompt") or "").strip()
        if len(prompt_ja) < 12 or guard.is_contaminated(prompt_ja):
            continue
        if P4L.foreign_where(prompt_ja, "ja", "") or any(c in SIMP_HANZI for c in prompt_ja):
            continue

        r2 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "あなたは日本語の自然な文章を書くアシスタントです。"
                        "簡体字や不要な英語を一切混ぜず、丁寧で分かりやすい現代日本語だけで簡潔に回答してください。"
                        "太字（**）や見出し（#）は使わず、自然な段落で答えてください。"
                    ),
                },
                {"role": "user", "content": prompt_ja},
            ],
            temperature=0.6,
            max_tokens=3072 if eff == "high" else 768,
            reasoning_effort="high" if eff == "high" else "none",
        )
        think, ans = (r2["think"] if eff == "high" else ""), r2["answer"].strip()
        if r2["finish_reason"] != "stop":
            continue
        if eff == "high" and (len(think) < 20 or has_think_loop(think) is not None):
            continue
        if len(ans) < 35 or guard.is_contaminated(prompt_ja, ans):
            continue
        if check_multilingual_answer(ans, "ja", prompt_ja, strict_ja_conv=True) is not None:
            continue
        row = {
            "id": spec["id"],
            "group": "r5-ja-clean-conv",
            "effort": eff,
            "tools": False,
            "history": "keep",
            "part": f"r5-gemma4-jaclean-{eff}",
            "lang": "ja",
            "turns": [
                {"role": "user", "content": prompt_ja},
                {
                    "role": "assistant",
                    "think": think,
                    "answer": ans,
                    "focus": clean_focus_for_direct_answer(ans),
                },
            ],
        }
        parse_training_row(row)
        return row
    return None


def _draft_one_multiturn(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | None:
    eff = spec["effort"]
    l1, l2, l3 = spec["langs"]
    n1, n2, n3 = LANG_META[l1][0], LANG_META[l2][0], LANG_META[l3][0]
    for attempt in range(2):
        # Generate 3 coherent follow-up user prompts in l1 -> l2 -> l3
        r0 = _chat_completion(
            api_base,
            model,
            [
                {
                    "role": "system",
                    "content": 'Return ONLY JSON {"u1": "...", "u2": "...", "u3": "..."} with 3 connected user turns.',
                },
                {
                    "role": "user",
                    "content": (
                        f"Design a 3-turn self-contained multilingual conversation about '{spec['domain']}' (seed #{spec['seed'] + attempt * 401}): "
                        f"u1 is a completely self-contained practical or conceptual question in {n1} (NEVER refer to an unnamed specific city, store, or file — it must be directly answerable without asking for clarification); "
                        f"u2 switches to {n2} asking to summarize or adapt the previous explanation into {n2}; "
                        f"u3 switches to {n3} asking one concrete, self-contained follow-up question in {n3}. "
                        "Keep each prompt natural and 1-2 sentences."
                    ),
                },
            ],
            temperature=0.9,
            max_tokens=512,
            reasoning_effort="none",
        )
        obj = _extract_json_obj(r0["answer"])
        if not obj:
            continue
        us = [(obj.get("u1") or "").strip(), (obj.get("u2") or "").strip(), (obj.get("u3") or "").strip()]
        if any(len(u) < 10 for u in us) or guard.is_contaminated(*us):
            continue
        if any(
            GLUED_MIXED_SCRIPT_RX.search(P4L.prose(u)) or P4L.foreign_where(u, lg, "")
            for u, lg in zip(us, (l1, l2, l3), strict=True)
        ):
            continue

        turns: list[dict[str, Any]] = []
        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a concise multilingual assistant. Always respond strictly in the language of the latest user turn. "
                    "Use clean plain paragraphs without markdown bold headings (** or #)."
                ),
            }
        ]
        ok_all = True
        for u_txt, tgt in zip(us, (l1, l2, l3), strict=True):
            msgs.append({"role": "user", "content": u_txt})
            resp = _chat_completion(
                api_base,
                model,
                msgs,
                temperature=0.55,
                max_tokens=3072 if eff == "high" else 640,
                reasoning_effort="high" if eff == "high" else "none",
            )
            th, an = (resp["think"] if eff == "high" else ""), resp["answer"].strip()
            if resp["finish_reason"] != "stop" or (eff == "high" and (len(th) < 15 or has_think_loop(th) is not None)):
                ok_all = False
                break
            if check_multilingual_answer(an, tgt, u_txt) is not None or guard.is_contaminated(an):
                ok_all = False
                break
            turns.append({"role": "user", "content": u_txt})
            turns.append(
                {
                    "role": "assistant",
                    "think": th,
                    "answer": an,
                    "focus": clean_focus_for_direct_answer(an),
                }
            )
            msgs.append({"role": "assistant", "content": an})
        if not ok_all:
            continue
        row = {
            "id": spec["id"],
            "group": "multi-r5-22lang",
            "effort": eff,
            "tools": False,
            "history": "keep",
            "part": f"r5-gemma4-mt-{eff}",
            "turns": turns,
        }
        parse_training_row(row)
        return row
    return None


def _run_resumable_draft(
    label: str,
    specs: list[dict[str, Any]],
    out_paths: dict[str, Path],
    worker_fn: Any,
    *,
    workers: int,
    limit: int = 0,
) -> int:
    """Execute a resumable parallel drafting pool, appending verified rows cleanly."""
    done_ids: set[str] = set()
    for p in out_paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    with contextlib.suppress(Exception):
                        done_ids.add(json.loads(ln)["id"])
    todo = [s for s in specs if s["id"] not in done_ids]
    if limit > 0:
        todo = todo[:limit]
    typer.echo(f"[{label}] total={len(specs)} already_done={len(done_ids)} todo={len(todo)} workers={workers}")
    if not todo:
        return len(done_ids)

    lock = threading.Lock()
    ok_n = fail_n = 0
    skip_reasons: collections.Counter[str] = collections.Counter()
    t0 = time.monotonic()

    def _run(sp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | str | None]:
        try:
            return sp, worker_fn(sp)
        except Exception as exc:
            return sp, f"exc:{type(exc).__name__}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run, sp) for sp in todo]
        for fut in concurrent.futures.as_completed(futs):
            sp, res = fut.result()
            with lock:
                if isinstance(res, dict):
                    key = sp.get("cat", "default")
                    dst = out_paths.get(key) or next(iter(out_paths.values()))
                    with dst.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ok_n += 1
                else:
                    fail_n += 1
                    skip_reasons[res if isinstance(res, str) and res else "none"] += 1
                done_now = ok_n + fail_n
                if done_now % 20 == 0 or done_now == len(todo):
                    el = time.monotonic() - t0
                    rate = done_now / max(el, 0.1)
                    eta = (len(todo) - done_now) / max(rate, 1e-4)
                    sk = f" reasons={dict(skip_reasons.most_common(4))}" if skip_reasons else ""
                    typer.echo(
                        f"  [{label}] {done_now}/{len(todo)} (ok={ok_n}, skip={fail_n}, "
                        f"{rate:.2f} row/s, ETA {eta / 60:.1f}m){sk}"
                    )
    return len(done_ids) + ok_n


@app.command("draft-multilingual")
def draft_multilingual(
    api_base: Annotated[str, typer.Option("--api")] = "http://127.0.0.1:8086/v1",
    model: Annotated[str, typer.Option("--model")] = "gemma-4-31b-it",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data_r5"),
    workers: Annotated[int, typer.Option("--workers", min=1, max=32)] = 8,
    shards: Annotated[str, typer.Option("--shards")] = "starved_high,direct_off,ja_clean,multiturn",
    limit: Annotated[int, typer.Option("--limit", help="Optional per-shard smoke cap (0=full).")] = 0,
) -> None:
    """Draft fresh, oracle-verified multilingual shards with live Gemma-4-31B."""
    dst_root = resolve_path(out_dir)
    _write_category_readmes(dst_root)
    guard = ContaminationGuard.load_all(eval_dir=REPO_ROOT / "data" / "eval_suites", val_dir=dst_root / "validation")
    typer.echo(f"[guard] loaded {sum(guard.sources_loaded.values())} benchmark rows ({len(guard.shingle_set)} shingles)")
    wanted = {x.strip() for x in shards.split(",") if x.strip()}

    if "starved_high" in wanted:
        _run_resumable_draft(
            "starved_high",
            _build_starved_high_specs(),
            {
                "core_translation": dst_root / "core_translation" / "05_r5_starved_core_high.jsonl",
                "euro6_multilingual": dst_root / "euro6_multilingual" / "05_r5_starved_euro6_high.jsonl",
            },
            lambda sp: _draft_one_starved_high(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )
    if "direct_off" in wanted:
        _run_resumable_draft(
            "direct_off",
            _build_direct_off_specs(),
            {"default": dst_root / "core_translation" / "05_r5_direct_off.jsonl"},
            lambda sp: _draft_one_direct_off(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )
    if "ja_clean" in wanted:
        _run_resumable_draft(
            "ja_clean",
            _build_ja_clean_specs(),
            {"default": dst_root / "core_translation" / "05_r5_ja_clean_conv.jsonl"},
            lambda sp: _draft_one_ja_clean(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )
    if "multiturn" in wanted:
        _run_resumable_draft(
            "multiturn",
            _build_multiturn_specs(),
            {"default": dst_root / "multiturn_conversation" / "05_r5_multiturn_clean.jsonl"},
            lambda sp: _draft_one_multiturn(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )


# ---------------------------------------------------------------------------
# Subcommand 3: On-Policy `stock` `kl_only: true` Preservation Anchors
# ---------------------------------------------------------------------------


def _make_general_preserve_prompts() -> list[dict[str, Any]]:
    """320 diverse, self-contained English coding (110), math (110), and reasoning/knowledge (100) prompts."""
    prompts: list[dict[str, Any]] = []

    # 1) 110 Real Coding Tasks (parameterized across 11 algorithmic themes x 10 concrete variants)
    coding_templates = [
        ("Implement a thread-safe {ds} in {lang} supporting {ops}, and analyze worst-case time complexity.",
         [("bounded LRU cache", "Python", "get/put/evict with TTL"),
          ("ring buffer queue", "Rust", "push/pop/drain without reallocation"),
          ("token-bucket rate limiter", "Go", "allow(n)/refill with monotonic clock"),
          ("trie with wildcard '.' search", "TypeScript", "insert/search/prefix-count"),
          ("disjoint-set union with rollback", "C++", "find/union/checkpoint/rollback"),
          ("interval merge tree", "Python", "add/remove/query_overlap"),
          ("consistent hash ring", "Go", "add_node/remove_node/locate with virtual nodes"),
          ("radix sort for signed 64-bit integers", "Rust", "in-place buffer reuse"),
          ("streaming median tracker", "Python", "push/median using dual heaps"),
          ("hierarchical timing wheel", "C++", "schedule/cancel/tick")]),
        ("Write a clean {lang} parser & evaluator for {expr} with clear syntax error locations and 4 unit test cases.",
         [("Python", "boolean filter expressions with AND/OR/NOT, parentheses, and field=value"),
          ("TypeScript", "cron 5-field schedules returning next 3 fire times"),
          ("Rust", "TOML-like dotted key=value tables with inline arrays"),
          ("Python", "CSV with RFC-4180 escaped quotes and streaming row generator"),
          ("Go", "semantic version ranges (^1.2.3, ~2.0, >=1.0 <2.0)"),
          ("Python", "glob patterns supporting *, ?, **, and character classes [a-z]"),
          ("TypeScript", "URI template expansion (RFC 6570 level 2)"),
          ("Rust", "arithmetic expressions with unary minus, power, and named variables"),
          ("Python", "YAML-subset indented config into nested dicts"),
          ("Go", "SQL WHERE clauses into an AST with parameterized placeholders")]),
        ("Debug and refactor a subtle bug in {scenario}: explain the exact root cause, fix it cleanly in {lang}, and add a regression test.",
         [("async connection pool leaking slots on CancelledError", "Python"),
          ("binary search infinite loop when computing midpoint on unsigned overflow", "Rust"),
          ("SQLite WAL transaction busy-timeout race under concurrent writers", "Python"),
          ("UTF-8 multi-byte character splitting when truncating fixed-byte log frames", "Go"),
          ("React stale closure inside debounced search handler with AbortController", "TypeScript"),
          ("floating-point Kahan summation drift in streaming variance calculation", "C++"),
          ("path traversal check bypassed by mixed slash normalization on Windows", "Python"),
          ("LRU eviction corrupting doubly-linked list head pointer when capacity=1", "Rust"),
          ("HTTP chunked transfer decoder failing when CRLF splits across TCP reads", "Go"),
          ("deadlock between two mutexes acquired in opposite order during cache invalidation", "C++")]),
        ("Design and implement a {lang} algorithm for {graph_prob}; prove correctness and handle disconnected or cyclic inputs.",
         [("Python", "Tarjan strongly connected components and condensation DAG topological order"),
          ("C++", "Dijkstra with 0-1 BFS fallback when edge weights are in {0, 1}"),
          ("Rust", "Kruskal minimum spanning forest with deterministic tie-breaking"),
          ("Python", "Kahn topological sort with lexicographically smallest output using a min-heap"),
          ("Go", "A* shortest path on a 2D weighted grid with diagonal corner-cutting prevention"),
          ("Python", "detecting all bridges (cut-edges) in an undirected multigraph"),
          ("TypeScript", "cycle detection and minimal feedback edge set heuristic in dependency graphs"),
          ("C++", "bipartite matching via Hopcroft-Karp"),
          ("Rust", "longest path in a weighted DAG with negative edge weights"),
          ("Python", "Eulerian trail reconstruction using Hierholzer's iterative algorithm")]),
        ("Write an efficient {lang} dynamic-programming solution for {dp_prob} with full path/solution reconstruction.",
         [("Python", "weighted interval scheduling maximizing profit"),
          ("C++", "longest common subsequence with Hirschberg linear-space outline"),
          ("Rust", "edit distance supporting transposition (Damerau-Levenshtein)"),
          ("Python", "0/1 knapsack with item recovery and duplicate-weight handling"),
          ("Go", "matrix chain multiplication optimal parenthesization"),
          ("Python", "minimum coin change with bounded supply per denomination"),
          ("TypeScript", "word-wrap line breaking minimizing raggedness cube penalty"),
          ("Rust", "partitioning an array into k contiguous subarrays minimizing max sum"),
          ("C++", "bitmask TSP for n<=16 with tour reconstruction"),
          ("Python", "longest increasing subsequence in O(n log n) returning exact indices")]),
        ("Write a production-ready SQL query (PostgreSQL) plus index strategy for {sql_task}.",
         [("computing 7-day rolling active user retention cohorts from an events table",),
          ("finding session boundaries via a 30-minute inactivity gap using window functions",),
          ("deduplicating latest sensor readings per device while preserving NULL vs missing",),
          ("hierarchical bill-of-materials cost rollup with cycle protection via RECURSIVE CTE",),
          ("computing p50/p95/p99 latency per endpoint per hour with sparse-hour zero fill",),
          ("detecting double-spend race conditions in a ledger table with SERIALIZABLE isolation",),
          ("top-3 products per category by revenue using LATERAL join vs DENSE_RANK",),
          ("identifying gaps and islands in consecutive billing invoice numbers",),
          ("materialized summary refresh with incremental upsert and advisory lock",),
          ("full-text search with weighted tsvector ranking and trigram typo fallback",)]),
        ("Write a concise {lang} CLI utility for {sys_task} using only the standard library.",
         [("Python", "parallel SHA-256 directory tree manifest verifier with JSON diff output"),
          ("Rust", "streaming line-oriented log deduplicator preserving first-seen order"),
          ("Go", "graceful HTTP reverse proxy with per-upstream health checks and timeouts"),
          ("Python", "atomic JSON config writer using temp file + fsync + os.replace"),
          ("TypeScript", "recursive JSON schema diff reporting breaking vs additive changes"),
          ("Python", "NDJSON external merge sort for files larger than RAM"),
          ("Go", "concurrent worker pool with context cancellation and bounded error collection"),
          ("Rust", "binary varint (LEB128) encoder/decoder with fuzz-style property tests"),
          ("Python", "deterministic tar archive creator normalizing mtimes and permissions"),
          ("C++", "memory-mapped read-only file line indexer with binary search by offset")]),
        ("Explain and implement {num_alg} in {lang}, discussing numerical stability and edge cases.",
         [("QR decomposition via Householder reflections", "Python"),
          ("conjugate gradient solver for symmetric positive-definite matrices", "Python"),
          ("FFT (Cooley-Tukey iterative radix-2) for power-of-two arrays", "C++"),
          ("numerically stable log-sum-exp and softmax Jacobian", "Python"),
          ("Welford online mean/variance and parallel Chan merge formula", "Rust"),
          ("cubic spline interpolation with natural boundary conditions", "Python"),
          ("Runge-Kutta 4th-order adaptive step ODE integrator", "C++"),
          ("reservoir sampling (Algorithm L) over an unknown-length stream", "Go"),
          ("Bloom filter with optimal k and m given target false-positive rate", "Rust"),
          ("HyperLogLog cardinality estimator with small-range linear counting", "Python")]),
        ("Implement a clean, minimal {lang} state machine for {proto} with exhaustive transitions and tests.",
         [("TypeScript", "WebSocket reconnect manager with exponential backoff and jitter"),
          ("Rust", "circuit breaker (Closed / Open / HalfOpen) with sliding failure window"),
          ("Go", "raft-style election timeout and term-stepdown state transitions"),
          ("Python", "multipart upload coordinator supporting resume and checksum verification"),
          ("TypeScript", "optimistic UI mutation queue with rollback on server conflict"),
          ("Rust", "TCP-like sliding-window ACK tracker handling out-of-order packets"),
          ("Python", "cooperative task DAG runner with retry policy and cycle guard"),
          ("Go", "lease-based distributed lock renewer with fencing token validation"),
          ("C++", "lock-free single-producer single-consumer ring queue with acquire/release atomics"),
          ("Python", "streaming SSE event parser handling multi-line data fields and retry hints")]),
        ("Compare two architectural implementations of {arch_q} in {lang}, then provide the cleaner implementation.",
         [("event sourcing vs snapshotted state for an order book", "Python"),
          ("arena allocation vs Rc<RefCell<T>> for an AST", "Rust"),
          ("channel fan-out vs mutex-guarded pub/sub broker", "Go"),
          ("structural typing vs discriminated unions for a form validator", "TypeScript"),
          ("copy-on-write B-tree vs LSM-tree memtable for small embedded KV", "Python"),
          ("zero-copy slice parsing vs owned String structs for HTTP headers", "Rust"),
          ("generator pipeline vs asyncio queue for bounded backpressure", "Python"),
          ("ECS sparse set vs object hierarchy for 100k game entities", "C++"),
          ("work-stealing deque vs central priority queue for task scheduling", "Go"),
          ("immutable persistent vector vs mutable chunked list for undo history", "TypeScript")]),
        ("Write a short, rigorous {lang} solution for {bit_prob} and verify on boundary values (0, 1, max int).",
         [("Python", "Gray code generation and O(1) rank/unrank conversion"),
          ("C++", "popcount, next permutation of bits with same Hamming weight, and bit reversal"),
          ("Rust", "Morton Z-order 2D coordinate interleaving and de-interleaving"),
          ("Go", "Base32 Crockford encoding/decoding ignoring hyphens and ambiguous chars"),
          ("Python", "CRC-32C (Castagnoli) table-driven checksum"),
          ("C++", "fast modular exponentiation and modular inverse via extended Euclid"),
          ("Rust", "UTF-16 surrogate pair encoder/decoder with invalid-sequence rejection"),
          ("Python", "Huffman canonical codebook construction and bit-stream decoder"),
          ("Go", "Roaring-bitmap style container switching between sorted array and 8KB bitset"),
          ("TypeScript", "IEEE-754 float32 half-precision (float16) bit conversion")]),
    ]
    c_idx = 0
    for tpl, variants in coding_templates:
        for vals in variants:
            keys = re.findall(r"\{(\w+)\}", tpl)
            txt = tpl.format(**dict(zip(keys, vals, strict=True)))
            prompts.append({"id": f"r5-klo-code-{c_idx:03d}", "group": "anchor-kl-coding", "effort": "high", "prompt": txt})
            c_idx += 1

    # 2) 110 Real Math & Quantitative Reasoning Problems (unique parameterized exact derivations)
    math_specs = [
        ("Number Theory", "Find all positive integers n such that {a}n + {b} divides {c}n + {d}, and prove no other solutions exist.",
         [(1, 3, 5, 29), (2, 1, 7, 15), (1, 5, 4, 41), (3, 2, 11, 20), (1, 4, 6, 42),
          (2, 3, 9, 25), (1, 6, 3, 38), (4, 1, 13, 19), (1, 2, 7, 34), (3, 1, 10, 22), (2, 5, 5, 31)]),
        ("Combinatorics", "How many {len}-character strings over an alphabet of {k} distinct symbols contain at least one run of two identical adjacent symbols? Derive the exact closed form and numerical value.",
         [(5, 4), (6, 3), (4, 6), (7, 3), (5, 5), (6, 4), (4, 7), (8, 2), (5, 6), (6, 5), (7, 4)]),
        ("Probability", "An urn contains {r} red and {b} blue balls. You draw {m} balls without replacement. Compute the exact expected number and variance of red balls drawn, plus P(at least 2 red).",
         [(5, 7, 4), (6, 4, 3), (4, 8, 5), (7, 5, 4), (5, 9, 4), (8, 4, 3), (6, 6, 4), (3, 7, 4), (9, 6, 5), (5, 6, 3), (7, 7, 5)]),
        ("Linear Algebra", "Let A be the 2x2 matrix [[{a}, {b}], [{c}, {d}]]. Compute its eigenvalues, eigenvectors, and an explicit closed form for A^n (n >= 1).",
         [(4, 1, 2, 3), (5, 2, 2, 2), (3, 4, 1, 3), (6, -2, 2, 1), (2, 3, 3, 2),
          (7, 2, -4, 1), (4, 2, 1, 5), (1, 2, 4, 3), (5, -1, 1, 3), (3, 2, 2, 6), (8, -3, 2, 1)]),
        ("Calculus", "Evaluate the definite integral of x * e^(-{a}x) from x = 0 to x = {b}, and verify by differentiating the antiderivative.",
         [(2, 3), (3, 2), (1, 4), (4, 1), (2, 5), (5, 2), (3, 4), (2, 2), (1, 3), (4, 2), (3, 1)]),
        ("Geometry", "A triangle has side lengths {a}, {b}, and {c}. Compute its exact area, circumradius R, inradius r, and verify whether it is acute, right, or obtuse.",
         [(13, 14, 15), (7, 24, 25), (9, 10, 17), (10, 17, 21), (11, 13, 20),
          (8, 15, 17), (12, 17, 25), (15, 20, 25), (13, 20, 21), (7, 15, 20), (17, 25, 28)]),
        ("Modular Arithmetic", "Solve the system of congruences x ≡ {r1} (mod {m1}), x ≡ {r2} (mod {m2}), x ≡ {r3} (mod {m3}) for the smallest positive integer x, showing every step.",
         [(2, 5, 3, 7, 4, 9), (1, 4, 5, 9, 2, 11), (3, 7, 4, 8, 1, 5), (4, 6, 2, 5, 3, 7),
          (5, 8, 2, 9, 6, 11), (2, 3, 5, 7, 3, 10), (1, 5, 6, 8, 4, 9), (3, 4, 4, 7, 5, 11),
          (6, 7, 1, 9, 2, 5), (2, 9, 3, 10, 4, 7), (5, 6, 3, 11, 1, 7)]),
        ("Recurrence Relations", "Solve the linear recurrence a_n = {p}*a_(n-1) - {q}*a_(n-2) with a_0 = {a0}, a_1 = {a1}, find a_8, and check against direct iteration.",
         [(5, 6, 1, 4), (7, 12, 2, 7), (6, 8, 1, 5), (4, 3, 2, 5), (8, 15, 1, 6),
          (5, 4, 3, 7), (9, 20, 2, 9), (6, 5, 1, 7), (7, 10, 2, 8), (4, 4, 1, 5), (6, 9, 2, 9)]),
        ("Optimization", "Maximize f(x, y) = {a}x + {b}y subject to x^2 + y^2 <= {r2} using both Lagrange multipliers and Cauchy-Schwarz, stating the exact maximizer.",
         [(3, 4, 25), (5, 12, 169), (8, 15, 289), (7, 24, 625), (6, 8, 100),
          (9, 12, 225), (2, 5, 29), (4, 7, 65), (3, 5, 34), (5, 6, 61), (1, 4, 17)]),
        ("Graph & Game Theory", "Two players play Nim with heap sizes ({h1}, {h2}, {h3}). Compute the Nim-sum, determine who wins with optimal play, and list all winning opening moves if the first player wins.",
         [(7, 11, 14), (9, 13, 6), (5, 12, 15), (8, 10, 14), (6, 11, 13),
          (4, 9, 12), (10, 15, 7), (3, 14, 11), (12, 18, 9), (7, 9, 14), (5, 11, 13)]),
    ]
    m_idx = 0
    for _topic, tpl, param_list in math_specs:
        keys = re.findall(r"\{(\w+)\}", tpl)
        for vals in param_list:
            txt = tpl.format(**dict(zip(keys, vals, strict=True)))
            prompts.append({"id": f"r5-klo-math-{m_idx:03d}", "group": "anchor-kl-math", "effort": "high", "prompt": txt})
            m_idx += 1

    # 3) 100 General Reasoning, Science, Systems & Analytical Q&A (60 high + 40 off)
    general_qs = [
        "Explain why TCP uses a 3-way handshake instead of a 2-way handshake, including the delayed duplicate SYN scenario.",
        "Compare B+ trees and LSM trees on write amplification, range-scan latency, and space amplification.",
        "Why does floating-point addition fail to be associative, and how can parallel reductions become non-deterministic?",
        "Explain how Raft prevents a stale leader from committing entries from a previous term (Figure 8 safety rule).",
        "Contrast speculative execution side channels (Spectre v1) with Meltdown in terms of hardware privilege checks.",
        "How does copy-on-write fork() interact with transparent huge pages and memory overcommit in Linux?",
        "Explain the difference between linearizability, sequential consistency, and causal consistency with concrete histories.",
        "Why does gradient clipping help stabilize recurrent and deep residual training, and how do norm clipping and value clipping differ?",
        "Explain how FlashAttention reduces HBM traffic via tiling and online softmax rescaling without changing exact mathematical output.",
        "Contrast zero-knowledge succinct proofs (SNARKs) with STARKs regarding trusted setup, post-quantum security, and proof size.",
        "Why do oceanic western boundary currents like the Gulf Stream intensify compared to eastern boundary currents?",
        "Explain how CRISPR-Cas9 achieves target specificity via gRNA and PAM recognition, and why off-target cleavage occurs.",
        "Compare mRNA translation initiation in prokaryotes (Shine-Dalgarno) versus eukaryotes (5' cap scanning).",
        "Explain the thermodynamic reason why a heat pump can achieve a coefficient of performance greater than 1.",
        "Why does a spinning bicycle wheel precess horizontally rather than falling straight down under gravity?",
        "Explain the mechanism of resonance Raman spectroscopy and why it improves sensitivity over spontaneous Raman.",
        "How does the kidney's countercurrent multiplier in the loop of Henle establish an osmotic gradient in the renal medulla?",
        "Compare fiscal multipliers under a liquidity trap versus an economy operating at full employment.",
        "Explain adverse selection vs moral hazard in insurance markets and one mechanism insurers use for each.",
        "Why can a Giffen good theoretically exhibit an upward-sloping demand curve in terms of income and substitution effects?",
        "Compare the legal standards of strict liability, negligence, and intentional tort with concise examples.",
        "Explain how the Bretton Woods fixed-exchange system worked and why the Triffin dilemma strained it.",
        "Why did the printing press accelerate vernacular standardization across early modern Europe?",
        "Compare Gothic flying buttresses with Romanesque barrel vaults in terms of load paths and wall fenestration.",
        "Explain the acoustic difference between equal temperament and just intonation on a keyboard instrument.",
        "How do circadian clock genes (CLOCK/BMAL1 and PER/CRY) form a transcription-translation feedback loop?",
        "Explain why stratospheric ozone depletion peaks over Antarctica during the austral spring.",
        "Contrast C3, C4, and CAM photosynthesis pathways and the climates where each has an advantage.",
        "Explain how phased-array radar steers a beam electronically without mechanical rotation.",
        "Why does aluminum resist bulk corrosion despite being more electrochemically reactive than iron?",
        "Explain the Nyquist-Shannon sampling theorem and what aliasing looks like in the frequency domain.",
        "How does Kalman filtering optimally combine noisy predictions and noisy measurements under linear-Gaussian dynamics?",
        "Compare L1 (Lasso) and L2 (Ridge) regularization geometrically and explain why L1 induces sparsity.",
        "Explain Simpson's paradox with a concrete 2x2 table showing how subgroup trends reverse when aggregated.",
        "Why does Benjamini-Hochberg FDR control scale better than Bonferroni correction in high-dimensional genomics?",
        "Explain the difference between precision-recall curves and ROC curves under severe class imbalance.",
        "How does Huffman coding achieve optimal prefix-free symbol lengths, and when does arithmetic coding beat it?",
        "Explain why SHA-256 is vulnerable to length-extension attacks while SHA-3 (Keccak sponge) is not.",
        "Contrast elliptic-curve Diffie-Hellman (X25519) with classical finite-field Diffie-Hellman in key size and implementation safety.",
        "Explain how TLS 1.3 reduces handshake latency to 1-RTT and what replay risks 0-RTT introduces.",
        "Why does DNSSEC use NSEC3 hashed next-domain records instead of plain NSEC?",
        "Explain how QUIC eliminates TCP head-of-line blocking across multiplexed streams and handles connection migration.",
        "Compare garbage collection via tri-color concurrent marking versus generational copying collectors.",
        "Explain how static single assignment (SSA) form simplifies compiler optimizations like constant propagation and dead-code elimination.",
        "Why do modern CPUs use physically tagged, virtually indexed L1 caches, and what synonym problem can arise?",
        "Explain false sharing across CPU cache lines and how padding or per-thread accumulation eliminates it.",
        "Contrast SIMD vectorization with SIMT GPU warp execution when branches diverge.",
        "Explain how PCIe peer-to-peer DMA bypasses host CPU copies and what IOMMU constraints apply.",
        "Why do solid-state drives require wear leveling, over-provisioning, and TRIM commands?",
        "Explain the difference between forward-mode and reverse-mode automatic differentiation in computational complexity.",
        "Why does batch normalization behave differently during training versus inference, and why do Transformers prefer LayerNorm/RMSNorm?",
        "Explain how rotary positional embeddings (RoPE) encode relative token offsets inside dot-product attention.",
        "Compare grouped-query attention (GQA) with multi-head and multi-query attention on KV-cache footprint and expressivity.",
        "Explain why symmetric per-group quantization (like Q8_0) preserves small outliers better than per-tensor quantization.",
        "Contrast direct preference optimization (DPO) with on-policy distillation on distribution shift during training.",
        "Explain how a PID controller balances proportional, integral, and derivative terms, and what causes integral windup.",
        "Why do lithium-ion batteries suffer lithium plating when fast-charged below freezing?",
        "Explain how superconducting quantum interference devices (SQUIDs) detect tiny magnetic flux changes.",
        "Compare optical fiber modal dispersion in multi-mode fiber versus chromatic dispersion in single-mode fiber.",
        "Explain why high-voltage AC transmission reduces resistive line losses compared to low-voltage distribution.",
        # 40 crisp off-effort factual/analytical questions
        "Give a crisp 3-sentence explanation of why ice floats on liquid water.",
        "State the difference between a process and a thread in 3 concise bullet points.",
        "Briefly explain what idempotency means in HTTP APIs and give two examples.",
        "In one short paragraph, explain the difference between covariance and correlation.",
        "Summarize the purpose of an operating system's Translation Lookaside Buffer (TLB) in 3 sentences.",
        "What distinguishes an acid from a base under the Brønsted-Lowry definition? Answer concisely.",
        "Briefly explain why Mars appears reddish to the naked eye.",
        "State the difference between mitosis and meiosis in 3 short sentences.",
        "Explain what an index fund tracks and why its expense ratio is typically lower than active funds.",
        "Briefly distinguish between deductive and inductive reasoning with one short example each.",
        "What is the difference between latency and throughput in networking? Keep it under 80 words.",
        "Explain what git rebase does compared to git merge in 3 clear sentences.",
        "Briefly describe how a transformer steps AC voltage up or down.",
        "What is the difference between a compiler and an interpreter? Answer concisely.",
        "Explain the Doppler effect for sound waves in 2-3 clear sentences.",
        "Briefly explain what herd immunity means in epidemiology.",
        "State the key difference between supervised and unsupervised machine learning.",
        "What is the role of hemoglobin in human blood? Answer in 2-3 sentences.",
        "Briefly explain why leap years skip century years not divisible by 400.",
        "Distinguish between nominal GDP and real GDP concisely.",
        "What does the CAP theorem state for distributed data stores? Answer in 3 sentences.",
        "Briefly explain how a catalytic converter reduces vehicle exhaust pollutants.",
        "What is the difference between symmetric and asymmetric encryption? Keep it concise.",
        "Explain why high-altitude water boils below 100 degrees Celsius.",
        "Briefly summarize the difference between RNA and DNA structure.",
        "What is a race condition in concurrent programming? Give a 2-sentence explanation.",
        "Explain the difference between weather and climate concisely.",
        "What does ACID stand for in relational databases? Define each term in one short clause.",
        "Briefly explain why astronauts experience weightlessness in low Earth orbit.",
        "State the difference between Type I and Type II errors in hypothesis testing.",
        "What is the greenhouse effect? Summarize cleanly in 3 sentences.",
        "Briefly distinguish between stack and heap memory allocation.",
        "Explain what plate tectonics subduction zones produce geologically.",
        "What is the difference between a mutex and a semaphore? Keep it short.",
        "Briefly explain how solar photovoltaic cells convert light into electric current.",
        "Distinguish between an alloy and a chemical compound with one example each.",
        "Explain what DNS caching and TTL do in 2-3 clear sentences.",
        "Briefly describe how antibiotics target bacteria without harming human cells directly.",
        "What is the difference between mean, median, and mode, and when is median preferred?",
        "Briefly explain why stainless steel resists rust better than carbon steel.",
    ]
    for i, q in enumerate(general_qs):
        eff = "high" if i < 60 else "off"
        prompts.append({"id": f"r5-klo-gen-{eff}-{i:03d}", "group": "anchor-kl-general", "effort": eff, "prompt": q})
    return prompts


# Virtual sandboxed tools & fresh multi-turn agentic scenarios for on-policy stock `kl_only` trajectories
AGENTIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "List files matching a glob pattern inside the workspace.",
            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a workspace file by relative path.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Search for a literal substring across workspace files.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace exact old_text with new_text in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write full content to a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]


def _make_agentic_preserve_scenarios() -> list[dict[str, Any]]:
    """100 fresh multi-turn software-engineering & workspace scenarios (60 xhigh + 40 high), 0 eval overlap."""
    base_projects = [
        (
            "py_billing",
            "Fix the off-by-one proration bug in `src/billing.py`, verify the formula against `docs/spec.md`, and update `tests/test_billing.py`.",
            {
                "docs/spec.md": "# Billing Proration Spec\nDaily rate = monthly_cents / days_in_month.\nActive days = (end_day - start_day) + 1 (inclusive of both start_day and end_day).\n",
                "src/billing.py": "def prorate_cents(monthly_cents: int, start_day: int, end_day: int, days_in_month: int) -> int:\n    active = end_day - start_day  # BUG: misses inclusive end day\n    return round(monthly_cents * active / days_in_month)\n",
                "tests/test_billing.py": "from src.billing import prorate_cents\ndef test_full_month():\n    assert prorate_cents(3000, 1, 30, 30) == 3000\n",
            },
        ),
        (
            "ts_router",
            "Inspect `src/router.ts` and `config/routes.json`: find why trailing slashes fail to match, fix `src/router.ts`, and report the change.",
            {
                "config/routes.json": '{"routes": ["/health", "/api/v1/orders", "/api/v1/users"]}\n',
                "src/router.ts": "export function normalizePath(p: string): string {\n  return p.trim();\n}\nexport function matchRoute(routes: string[], req: string): boolean {\n  return routes.includes(normalizePath(req));\n}\n",
            },
        ),
        (
            "py_cache",
            "Audit `cache/store.py` for expired-entry memory leaks during `get()`, patch it cleanly, and explain the fix.",
            {
                "cache/store.py": "import time\nclass TTLCache:\n    def __init__(self):\n        self._data = {}\n    def set(self, k, v, ttl_s):\n        self._data[k] = (v, time.monotonic() + ttl_s)\n    def get(self, k):\n        item = self._data.get(k)\n        if not item:\n            return None\n        val, exp = item\n        if time.monotonic() > exp:\n            return None  # BUG: expired key stays in _data\n        return val\n",
                "README.md": "Tiny in-memory TTL cache for worker metadata.\n",
            },
        ),
        (
            "go_retry",
            "Check `retry/backoff.go` and `retry/config.yaml`: cap the backoff at `max_delay_ms` and ensure jitter stays non-negative.",
            {
                "retry/config.yaml": "base_delay_ms: 100\nmax_delay_ms: 5000\nmax_attempts: 5\n",
                "retry/backoff.go": "package retry\nfunc DelayMs(attempt int, baseMs int, maxMs int) int {\n    return baseMs << attempt\n}\n",
            },
        ),
        (
            "sql_schema",
            "Inspect `migrations/001_init.sql` and `queries/report.sql`, then create `migrations/002_idx.sql` adding the missing composite index to prevent full table scans.",
            {
                "migrations/001_init.sql": "CREATE TABLE shipments (\n  id BIGSERIAL PRIMARY KEY,\n  tenant_id INT NOT NULL,\n  status TEXT NOT NULL,\n  created_at TIMESTAMPTZ NOT NULL\n);\n",
                "queries/report.sql": "SELECT id, status FROM shipments WHERE tenant_id = $1 AND status = 'pending' ORDER BY created_at DESC LIMIT 50;\n",
            },
        ),
        (
            "py_csv",
            "Inspect `etl/loader.py` and `data/sample.csv`: fix BOM handling and empty numeric cells so `load_totals` does not crash.",
            {
                "data/sample.csv": "\ufeffregion,units\nnorth,12\nsouth,\neast,8\n",
                "etl/loader.py": "import csv\ndef load_totals(path: str) -> dict[str, int]:\n    out = {}\n    with open(path, encoding='utf-8') as f:\n        for row in csv.DictReader(f):\n            out[row['region']] = int(row['units'])\n    return out\n",
            },
        ),
        (
            "rust_parse",
            "Inspect `src/parse.rs`: fix whitespace trimming around `=` in `parse_kv` and add a check rejecting empty keys.",
            {
                "src/parse.rs": "pub fn parse_kv(line: &str) -> Option<(&str, &str)> {\n    let (k, v) = line.split_once('=')?;\n    Some((k, v))\n}\n",
                "Cargo.toml": "[package]\nname = \"kvparse\"\nversion = \"0.1.0\"\n",
            },
        ),
        (
            "py_webhook",
            "Inspect `api/verify.py`: replace the non-constant-time `==` signature check with `hmac.compare_digest` and reject missing headers.",
            {
                "api/verify.py": "import hashlib, hmac\ndef verify_sig(secret: bytes, body: bytes, sig_hex: str) -> bool:\n    mac = hmac.new(secret, body, hashlib.sha256).hexdigest()\n    return mac == sig_hex\n",
                "docs/security.md": "All webhook signatures use HMAC-SHA256 hex digest and constant-time comparison.\n",
            },
        ),
        (
            "js_semver",
            "Inspect `lib/version.js`: find why `compareSemver('1.10.0', '1.2.0')` returns the wrong sign, fix it, and summarize.",
            {
                "lib/version.js": "export function compareSemver(a, b) {\n  return a < b ? -1 : a > b ? 1 : 0;\n}\n",
                "package.json": '{"name": "mini-semver", "type": "module"}\n',
            },
        ),
        (
            "py_ratelimit",
            "Inspect `middleware/limit.py`: fix the refill clamp so tokens never exceed `capacity` and handle negative `cost`.",
            {
                "middleware/limit.py": "class Bucket:\n    def __init__(self, capacity: float, rate: float):\n        self.capacity = capacity\n        self.rate = rate\n        self.tokens = capacity\n    def refill(self, dt: float) -> None:\n        self.tokens += dt * self.rate\n    def take(self, cost: float) -> bool:\n        if self.tokens >= cost:\n            self.tokens -= cost\n            return True\n        return False\n",
            },
        ),
    ]
    variants = [
        ("v0", "Keep edits minimal and concise."),
        ("v1", "Verify all relevant files before editing."),
        ("v2", "Double-check edge cases in your final summary."),
        ("v3", "Read the documentation or config file first, then patch."),
        ("v4", "Preserve existing public function signatures."),
        ("v5", "Make sure empty or boundary inputs are handled safely."),
        ("v6", "Explain the bug briefly after applying the edit."),
        ("v7", "Inspect the directory layout first using Glob or Read."),
        ("v8", "Confirm the updated file content matches the specification."),
        ("v9", "Avoid unnecessary rewrites outside the buggy function."),
    ]
    scenarios: list[dict[str, Any]] = []
    idx = 0
    for v_tag, extra in variants:
        for proj_name, base_prompt, files in base_projects:
            eff = "xhigh" if idx < 60 else "high"
            # Give each variant unique workspace prefix to ensure distinct prompts
            ns_files = {f"{v_tag}/{k}": val for k, val in files.items()}
            prompt = f"Workspace `{v_tag}/` ({proj_name}): {base_prompt} {extra}"
            scenarios.append(
                {
                    "id": f"r5-klo-agentic-{eff}-{idx:03d}",
                    "effort": eff,
                    "prompt": prompt,
                    "files": ns_files,
                }
            )
            idx += 1
    return scenarios


def _exec_virtual_tool(name: str, args: dict[str, Any], files: dict[str, str]) -> str:
    import fnmatch

    if name == "Glob":
        pat = str(args.get("pattern") or "*")
        pat_alt = pat.replace("**/", "")
        hits = sorted(k for k in files if fnmatch.fnmatch(k, pat) or fnmatch.fnmatch(k, pat_alt) or pat in k)
        return "\n".join(hits) if hits else "(no matches)"
    if name == "Read":
        p = str(args.get("path") or "").lstrip("./")
        if p in files:
            return files[p]
        # Convenience suffix match if unambiguous
        cands = [k for k in files if k.endswith("/" + p) or k == p]
        if len(cands) == 1:
            return files[cands[0]]
        return f"ERROR: file not found: {p}. Available: {sorted(files)}"
    if name == "Grep":
        q = str(args.get("query") or "")
        hits = []
        for k, v in sorted(files.items()):
            for ln_no, ln in enumerate(v.splitlines(), 1):
                if q in ln:
                    hits.append(f"{k}:{ln_no}: {ln}")
        return "\n".join(hits[:30]) if hits else "(no matches)"
    if name == "Edit":
        p = str(args.get("path") or "").lstrip("./")
        if p not in files:
            cands = [k for k in files if k.endswith("/" + p)]
            if len(cands) == 1:
                p = cands[0]
            else:
                return f"ERROR: file not found: {p}"
        old_t = str(args.get("old_text") or "")
        new_t = str(args.get("new_text") or "")
        if old_t not in files[p]:
            return f"ERROR: old_text not found in {p}"
        files[p] = files[p].replace(old_t, new_t, 1)
        return f"OK: edited {p}"
    if name == "Write":
        p = str(args.get("path") or "").lstrip("./")
        files[p] = str(args.get("content") or "")
        return f"OK: wrote {p} ({len(files[p])} bytes)"
    return f"ERROR: unknown tool {name}"


BASALT_THINK_CUTOFF_MARKER = "I have thought about this long enough"
NON_LATIN_LEAK_RX = re.compile(r"[\u0400-\u052f\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]")
# English math/science legitimately uses single Greek math symbols (`ΔT`, `2λx`, `cosφ`, `μm`);
# catch multi-char Greek splices OR any Cyrillic/Arabic/Devanagari glued to Latin.
EN_GLUED_MIXED_RX = re.compile(
    r"(?:[A-Za-z\u00c0-\u024f](?:[\u0370-\u03ff]{3,}|[\u0400-\u052f\u0600-\u06ff\u0900-\u097f]))|"
    r"(?:(?:[\u0370-\u03ff]{3,}|[\u0400-\u052f\u0600-\u06ff\u0900-\u097f])[A-Za-z\u00c0-\u024f])"
)


def check_kl_only_rollout_purity(think: str, answer: str, prompt: str) -> str | None:
    """Reject Basalt runtime thinking-budget cutoffs, UTF-8 corruption, `<think>` loops, and EN script leaks."""
    for label, txt in (("think", think), ("answer", answer)):
        if not txt:
            continue
        if BASALT_THINK_CUTOFF_MARKER in txt:
            return f"basalt_cutoff_{label}"
        if "\ufffd" in txt:
            return f"utf8_replacement_{label}"
        if EN_GLUED_MIXED_RX.search(P4L.QUOTED.sub(" ", P4L.prose(txt))):
            return f"glued_mixed_{label}"
    if think:
        tl = has_think_loop(think)
        if tl is not None:
            return tl
    # Allow non-Latin characters ONLY when the prompt explicitly involves Unicode/UTF encoding
    if not re.search(r"\b(?:utf-?8|utf-?16|unicode|surrogate)\b", prompt, re.I):
        for label, txt in (("think", think), ("answer", answer)):
            if txt and NON_LATIN_LEAK_RX.search(txt):
                return f"non_latin_leak_{label}"
    return None


def _draft_one_general_kl(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | str:
    eff = spec["effort"]
    prompt = spec["prompt"]
    if guard.is_contaminated(prompt):
        return "contam"
    sys_msg = "Be accurate, clear, and concise."
    resp = _chat_completion(
        api_base,
        model,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=10240 if eff == "high" else 1024,
        reasoning_effort="high" if eff == "high" else "none",
        timeout_s=600.0,
    )
    if resp["finish_reason"] != "stop":
        return f"fr:{resp['finish_reason']}"
    think = resp["think"] if eff == "high" else ""
    ans = resp["answer"].strip()
    if eff == "high" and len(think) < 15:
        return "empty_think"
    if len(ans) < 20:
        return "short_ans"
    purity_err = check_kl_only_rollout_purity(think, ans, prompt)
    if purity_err is not None:
        return purity_err
    row = {
        "id": spec["id"],
        "group": spec["group"],
        "effort": eff,
        "tools": False,
        "history": "keep",
        "part": f"r5-stock-kl-{eff}",
        "kl_only": True,
        "turns": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
            {"role": "assistant", "think": think, "answer": ans},
        ],
    }
    parse_training_row(row)
    return row


def _draft_one_agentic_kl(
    spec: dict[str, Any],
    *,
    api_base: str,
    model: str,
    guard: ContaminationGuard,
) -> dict[str, Any] | str:
    eff = spec["effort"]
    prompt = spec["prompt"]
    if guard.is_contaminated(prompt):
        return "contam"
    vfiles = dict(spec["files"])
    sys_msg = (
        "You are a skilled software engineering assistant with workspace tools (Glob, Read, Grep, Edit, Write). "
        "Inspect the relevant files, make the required fix cleanly, and give a concise summary."
    )
    msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    turns: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    used_tool = False
    learned_think_turns = 0

    for step_idx in range(8):
        resp = _chat_completion(
            api_base,
            model,
            msgs,
            temperature=0.7,
            max_tokens=4096,
            reasoning_effort=eff,
            preserve_thinking=True,
            tools=AGENTIC_TOOLS,
            timeout_s=600.0,
        )
        if resp["finish_reason"] not in ("stop", "tool_calls"):
            return f"fr:{resp['finish_reason']}"
        th = resp["think"]
        an = resp["answer"].strip()
        raw_tcs = resp["tool_calls"]
        parsed_tcs: list[dict[str, Any]] = []
        oai_tcs: list[dict[str, Any]] = []
        for idx_tc, tc in enumerate(raw_tcs):
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    targs = json.loads(raw_args)
                except Exception:
                    return "bad_tc_json"
            elif isinstance(raw_args, dict):
                targs = raw_args
            else:
                return "bad_tc_args"
            if not isinstance(targs, dict) or not tname:
                return "bad_tc_name"
            tc_id = str(tc.get("id") or f"call_{step_idx}_{idx_tc}")
            parsed_tcs.append({"id": tc_id, "name": tname, "arguments": targs})
            oai_tcs.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": tname, "arguments": json.dumps(targs, ensure_ascii=False)},
                }
            )

        if not an and not parsed_tcs:
            return "empty_turn"
        if not parsed_tcs and not th.strip():
            return "empty_final_think"
        purity_err = check_kl_only_rollout_purity(th, an, prompt)
        if purity_err is not None:
            return purity_err
        turn_obj: dict[str, Any] = {"role": "assistant", "think": th, "answer": an}
        if parsed_tcs:
            turn_obj["tool_calls"] = parsed_tcs
        # Mask ONLY intermediate quick-tool turns with empty <think>; final answer must retain full KL preservation
        if not th.strip():
            turn_obj["mask"] = True
        else:
            learned_think_turns += 1
        turns.append(turn_obj)

        oai_ass: dict[str, Any] = {"role": "assistant", "content": an or ""}
        if th:
            oai_ass["reasoning_content"] = th
        if oai_tcs:
            oai_ass["tool_calls"] = oai_tcs
        msgs.append(oai_ass)

        if not parsed_tcs:
            break
        used_tool = True
        for ptc in parsed_tcs:
            out_txt = _exec_virtual_tool(ptc["name"], ptc["arguments"], vfiles)
            turns.append({"role": "tool", "tool_call_id": ptc["id"], "content": out_txt})
            msgs.append({"role": "tool", "tool_call_id": ptc["id"], "content": out_txt})
    else:
        return "max_rounds"

    if not used_tool:
        return "no_tool"
    if learned_think_turns == 0:
        return "no_think_turns"
    if turns[-1]["role"] != "assistant" or not (turns[-1].get("answer") or "").strip():
        return "no_final_ans"
    row = {
        "id": spec["id"],
        "group": "anchor-kl-agentic",
        "effort": eff,
        "tools": AGENTIC_TOOLS,
        "history": "keep",
        "preserve_thinking": True,
        "part": f"r5-stock-kl-agentic-{eff}",
        "kl_only": True,
        "turns": turns,
    }
    parse_training_row(row)
    return row


@app.command("draft-preserve-kl")
def draft_preserve_kl(
    api_base: Annotated[str, typer.Option("--api")] = "http://127.0.0.1:8095/v1",
    model: Annotated[str, typer.Option("--model")] = "qwen4-stock",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data_r5"),
    workers: Annotated[int, typer.Option("--workers", min=1, max=24)] = 6,
    buckets: Annotated[str, typer.Option("--buckets")] = "general,agentic",
    limit: Annotated[int, typer.Option("--limit", help="Optional per-bucket smoke cap (0=full).")] = 0,
) -> None:
    """Generate 100% on-policy unmodified `stock` `kl_only: true` preservation anchors."""
    dst_root = resolve_path(out_dir)
    _write_category_readmes(dst_root)
    guard = ContaminationGuard.load_all(eval_dir=REPO_ROOT / "data" / "eval_suites", val_dir=dst_root / "validation")
    wanted = {x.strip() for x in buckets.split(",") if x.strip()}

    if "general" in wanted:
        _run_resumable_draft(
            "preserve_general_kl",
            _make_general_preserve_prompts(),
            {"default": dst_root / "capability_anchors" / "05_r5_preserve_general_kl.jsonl"},
            lambda sp: _draft_one_general_kl(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )
    if "agentic" in wanted:
        _run_resumable_draft(
            "preserve_agentic_kl",
            _make_agentic_preserve_scenarios(),
            {"default": dst_root / "tool_calling_batch" / "05_r5_preserve_agentic_kl.jsonl"},
            lambda sp: _draft_one_agentic_kl(sp, api_base=api_base, model=model, guard=guard),
            workers=workers,
            limit=limit,
        )


# ---------------------------------------------------------------------------
# Subcommand 4: Full Audit Summary
# ---------------------------------------------------------------------------


@app.command("audit-summary")
def audit_summary(
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data_r5"),
) -> None:
    """Print complete composition, language balance, focus, kl_only, and contamination audit of `data_r5/`."""
    root = resolve_path(data_dir)
    guard = ContaminationGuard.load_all(eval_dir=REPO_ROOT / "data" / "eval_suites", val_dir=root / "validation")
    sup_high = collections.Counter()
    sup_off = collections.Counter()
    klo_grp = collections.Counter()
    tot_sup = tot_klo = foc_rows = at_end_rows = contam_hits = bold_hits = 0

    for p in sorted(root.rglob("*.jsonl")):
        if "validation" in p.parts:
            continue
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        typer.echo(f"  {p.relative_to(root).as_posix():52s}: {len(rows):4d} rows")
        for r in rows:
            parse_training_row(r)
            user_turns = [str(t.get("content") or "") for t in r.get("turns", []) if t.get("role") == "user"]
            if guard.is_contaminated(*user_turns):
                contam_hits += 1
            if r.get("kl_only"):
                tot_klo += 1
                klo_grp[r.get("group", "?")] += 1
                continue
            tot_sup += 1
            tlang = detect_row_target_lang(r)
            if r.get("effort") in ("high", "xhigh"):
                sup_high[tlang] += 1
            else:
                sup_off[tlang] += 1
            last_a = next((t for t in reversed(r["turns"]) if t.get("role") == "assistant"), {})
            ans = (last_a.get("answer") or "").strip()
            if BOLD_OR_HDR_RX.search(ans):
                bold_hits += 1
            foc = last_a.get("focus") or []
            if foc:
                foc_rows += 1
                if any(isinstance(f, list) and len(f) >= 2 and int(f[0]) == int(f[1]) == len(ans) for f in foc):
                    at_end_rows += 1

    en_tot = sup_high["en"] + sup_off["en"]
    en_pct = 100.0 * en_tot / max(1, tot_sup)
    typer.echo("====================================================================")
    typer.echo(f"Supervised rows : {tot_sup} (high={sum(sup_high.values())}, off={sum(sup_off.values())})")
    typer.echo(f"  -> en share   : {en_tot}/{tot_sup} ({en_pct:.1f}%)")
    typer.echo(f"  focus / at_end: {foc_rows}/{tot_sup} with focus, {at_end_rows}/{tot_sup} with <|im_end|> at_end")
    typer.echo(f"  bold/hdr hits : {bold_hits} | external benchmark contam hits: {contam_hits}")
    typer.echo(f"  HIGH by lang  : {dict(sup_high.most_common())}")
    typer.echo(f"  OFF  by lang  : {dict(sup_off.most_common())}")
    typer.echo(f"kl_only anchors : {tot_klo} | by group: {dict(klo_grp)}")
    typer.echo("====================================================================")


if __name__ == "__main__":
    app()
