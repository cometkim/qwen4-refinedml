# ruff: noqa: RUF001
"""R6 Multi-Teacher Specialist Corpus Builder (`T1`: Short Translation + Transliteration, `T2`: Long-Doc + Batch).

Subcommands:
  - `build-t1`      : Build clean, contamination-free `data_r6/t1_short_translit/` (short 22-lang translations,
                      boosted natural transliteration/SFX, ~10% format compliance, bounded `kl_only` anchor).
  - `draft-t2-ldoc` : Synthesize 22-language multi-paragraph long-document translations (`1K-4K` tokens, balanced
                      non-copying planning `high` + direct `off`) via Gemma-4-31B from local Wikipedia parquets.
  - `build-t2`      : Assemble `data_r6/t2_long_doc/` from drafted long-docs, audited structured batch/document
                      localization rows, multi-turn rows, ~12% format compliance, and bounded `kl_only` anchors.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import random
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from refinedml.config import get_settings, resolve_path
from refinedml.data.assemble import CATEGORIES, _longest_body_paragraph
from refinedml.data.build_r5_corpus import (
    LANG_META,
    PREAMBLE_RX,
    TRAILING_NOTE_RX,
    ContaminationGuard,
    _chat_completion,
    _norm_ws,
    check_multilingual_answer,
    detect_text_lang,
    has_think_loop,
)
from refinedml.models.dataset import parse_training_row

app = typer.Typer(add_completion=False, help="Build clean-room R6 specialist corpora (T1 short/translit, T2 long-doc/batch).")

ALL_22_LANGS: tuple[str, ...] = tuple(LANG_META.keys())

LDOC_PROMPT_STYLES_EN: tuple[str, ...] = (
    "Translate the following multi-paragraph article into natural, fluent {tgt_en}. Preserve paragraph structure and output only the translation.\n\n{src}",
    "Render the entire passage below into idiomatic {tgt_en}, maintaining every paragraph break and domain term without adding notes or commentary:\n\n{src}",
    "Please translate this long passage into natural {tgt_en} (direct translation only, no preamble or footnotes):\n\n{src}",
)

LDOC_PROMPT_STYLES_LOCAL: dict[str, tuple[str, ...]] = {
    "ja": ("次の長文記事を自然で読みやすい日本語に全訳してください。段落構成を保ち、訳文のみ出力してください。\n\n{src}",),
    "ko": ("다음 장문 글을 자연스럽고 정확한 한국어로 전체 번역해 주세요. 문단 구성을 유지하고 번역문만 출력하세요.\n\n{src}",),
    "zh": ("请将以下长文完整翻译为自然流畅的简体中文，保留段落结构，仅输出译文：\n\n{src}",),
    "de": ("Übersetze den folgenden mehrabsätzigen Artikel vollständig in natürliches Deutsch. Behalte die Absatzstruktur bei und gib nur die Übersetzung aus:\n\n{src}",),
    "fr": ("Traduis intégralement l'article suivant en français naturel en conservant la structure des paragraphes. Donne uniquement la traduction :\n\n{src}",),
    "es": ("Traduce íntegramente el siguiente artículo a un español natural, conservando los párrafos. Devuelve solo la traducción:\n\n{src}",),
    "ru": ("Переведи следующую статью полностью на естественный русский язык, сохранив абзацы. Выведи только перевод:\n\n{src}",),
    "el": ("Μετάφρασε ολόκληρο το παρακάτω άρθρο σε φυσικά ελληνικά, διατηρώντας τις παραγράφους. Δώσε μόνο τη μετάφραση:\n\n{src}",),
    "pl": ("Przetłumacz cały poniższy artykuł na naturalny język polski, zachowując akapity. Podaj wyłącznie tłumaczenie:\n\n{src}",),
    "cs": ("Přelož celý následující článek do přirozené češtiny se zachováním odstavců. Vypiš pouze překlad:\n\n{src}",),
    "uk": ("Переклади всю наведену статтю природною українською мовою зі збереженням абзаців. Виведи лише переклад:\n\n{src}",),
}

T2_ALLOWED_BATCH_GROUPS: frozenset[str] = frozenset(
    {
        "batch-document",
        "batch-strings",
        "batch-strings-tool",
        "batch-long-tool",
        "toolbatch-write",
        "toolbatch-rpg",
        "toolbatch-chain",
        "tooldirect-rpg",
        "tooldirect-tsv",
    }
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _prompt_key(row: dict[str, Any]) -> str:
    parts = [_norm_ws(str(t.get("content") or "")) for t in (row.get("turns") or []) if t.get("role") == "user"]
    return "\n||\n".join(parts).casefold()


def _body_key(row: dict[str, Any]) -> str:
    u0 = next((str(t.get("content") or "") for t in (row.get("turns") or []) if t.get("role") == "user"), "")
    return _longest_body_paragraph(u0) if u0 else ""


def _finalize_category_readmes(out_root: Path, *, specialist_title: str, notes: dict[str, str]) -> None:
    """Write README.md for every populated category and `.intentionally_empty` + README.md for omitted ones."""
    for cat in CATEGORIES:
        cdir = out_root / cat
        cdir.mkdir(parents=True, exist_ok=True)
        has_jsonl = any(cdir.glob("*.jsonl"))
        if has_jsonl:
            (cdir / ".intentionally_empty").unlink(missing_ok=True)
            desc = notes.get(cat, f"Curated {cat} shards for {specialist_title}.")
            (cdir / "README.md").write_text(f"# {cat} ({specialist_title})\n\n{desc}\n", encoding="utf-8", newline="\n")
        else:
            (cdir / ".intentionally_empty").write_text("intentionally empty for specialist corpus\n", encoding="utf-8")
            (cdir / "README.md").write_text(
                f"# {cat} ({specialist_title})\n\nIntentionally empty: out of scope for {specialist_title}.\n",
                encoding="utf-8",
                newline="\n",
            )


def _attach_direct_focus(answer: str, *, weight: float = 1.5) -> list[list[Any]]:
    n = len(answer)
    if n <= 0:
        return []
    head = min(12, max(1, n // 3))
    return [[0, head, weight], [n, n, weight]]


def _char_ngram_overlap(think: str, answer: str, n: int = 8) -> float:
    t = _norm_ws(think).casefold()
    a = _norm_ws(answer).casefold()
    if len(t) < n or len(a) < n:
        return 0.0
    a_grams = {a[i : i + n] for i in range(0, len(a) - n + 1, 2)}
    if not a_grams:
        return 0.0
    t_grams = {t[i : i + n] for i in range(0, len(t) - n + 1, 2)}
    return len(a_grams & t_grams) / float(len(a_grams))


def _stratified_sample(rows: list[dict[str, Any]], key_fn: Any, total: int, rng: random.Random) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < total and any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop())
        idx += 1
    return out


def _clean_row_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Validate via Pydantic dataset schema so every emitted row passes `refinedml-data verify --strict`."""
    parse_training_row(row)
    return row


@app.command("build-t1")
def build_t1(
    r5_dir: Annotated[Path, typer.Option("--r5-dir")] = Path("data_r5"),
    raw_dir: Annotated[Path, typer.Option("--raw-dir")] = Path("data"),
    eval_dir: Annotated[Path, typer.Option("--eval-dir")] = Path("data/eval_suites"),
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data_r6/t1_short_translit"),
    format_count: Annotated[int, typer.Option("--format-count", help="Stratified direct-format rows mixed into T1")] = 300,
    max_extra_translit_en: Annotated[int, typer.Option("--max-extra-translit-en")] = 45,
    kl_anchor_count: Annotated[int, typer.Option("--kl-anchor-count")] = 150,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Build Specialist T1 (`data_r6/t1_short_translit/`): short 22-lang translation + boosted translit/SFX + ~10% format."""
    rng = random.Random(seed)
    r5_root = resolve_path(r5_dir)
    raw_root = resolve_path(raw_dir)
    eval_root = resolve_path(eval_dir)
    out_root = resolve_path(out_dir)

    cg = ContaminationGuard.load_all(eval_dir=eval_root, val_dir=r5_root / "validation")
    seen_prompts: set[str] = set()
    seen_bodies: set[str] = set()
    seen_ids: set[str] = set()

    def register(rows: list[dict[str, Any]], *, check_contam: bool = False) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for r in rows:
            pk = _prompt_key(r)
            bk = _body_key(r)
            if pk in seen_prompts or r["id"] in seen_ids or (bk and bk in seen_bodies):
                continue
            if check_contam:
                texts = [
                    str(t.get("content") or "") + "\n" + str(t.get("answer") or "")
                    for t in (r.get("turns") or [])
                ]
                if cg.is_contaminated(*texts):
                    continue
            _clean_row_dict(r)
            seen_prompts.add(pk)
            if bk:
                seen_bodies.add(bk)
            seen_ids.add(r["id"])
            kept.append(r)
        return kept

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Core short-form 22-lang translations (r5a1 off-centered style, excluding direct_off so format share is controlled)
    core_files = [
        "core_translation/05_r5_curated_core_off.jsonl",
        "core_translation/05_r5_curated_core_high.jsonl",
        "core_translation/05_r5_starved_core_high.jsonl",
        "core_translation/05_r5_ja_clean_conv.jsonl",
    ]
    n_core = 0
    for rel in core_files:
        rows = register(_read_jsonl(r5_root / rel))
        _write_jsonl(out_root / rel, rows)
        n_core += len(rows)

    # 2. Euro6 short-form translations
    euro_files = [
        "euro6_multilingual/05_r5_curated_euro6_off.jsonl",
        "euro6_multilingual/05_r5_curated_euro6_high.jsonl",
        "euro6_multilingual/05_r5_starved_euro6_high.jsonl",
    ]
    n_euro = 0
    for rel in euro_files:
        rows = register(_read_jsonl(r5_root / rel))
        _write_jsonl(out_root / rel, rows)
        n_euro += len(rows)

    # 3. Boosted Natural Transliteration & 20-Lang SFX (data_r5 curated + extra clean rows from data/transliteration_sfx/00_base)
    tr_r5_hi = register(_read_jsonl(r5_root / "transliteration_sfx/05_r5_curated_translit_high.jsonl"))
    tr_r5_off = register(_read_jsonl(r5_root / "transliteration_sfx/05_r5_curated_translit_off.jsonl"))
    _write_jsonl(out_root / "transliteration_sfx/06_t1_translit_high.jsonl", tr_r5_hi)
    _write_jsonl(out_root / "transliteration_sfx/06_t1_translit_off.jsonl", tr_r5_off)

    raw_tr = _read_jsonl(raw_root / "transliteration_sfx/00_base.jsonl")
    rng.shuffle(raw_tr)
    extra_tr: list[dict[str, Any]] = []
    extra_en_cnt = 0
    for r in raw_tr:
        turns = r.get("turns") or []
        if len(turns) != 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
            continue
        u_txt = str(turns[0].get("content") or "").strip()
        a_txt = str(turns[1].get("answer") or "").strip()
        if not u_txt or len(a_txt) < 10:
            continue
        if PREAMBLE_RX.search(a_txt) or TRAILING_NOTE_RX.search(a_txt):
            continue
        if cg.is_contaminated(u_txt, a_txt):
            continue
        tgt = str(r.get("tgt") or r.get("lang") or detect_text_lang(a_txt))
        if tgt not in LANG_META:
            continue
        if tgt == "en" and extra_en_cnt >= max_extra_translit_en:
            continue
        if check_multilingual_answer(a_txt, tgt, u_txt) is not None:
            continue
        new_id = f"r6-t1-xtr-{r['id']}"
        cand = {
            "id": new_id,
            "group": str(r.get("group") or "trans-translit-extra"),
            "effort": "off",
            "tools": False,
            "history": "keep",
            "part": "transliteration_sfx",
            "lang": tgt,
            "turns": [
                {"role": "user", "content": u_txt},
                {"role": "assistant", "think": "", "answer": a_txt, "focus": _attach_direct_focus(a_txt)},
            ],
        }
        pk = _prompt_key(cand)
        bk = _body_key(cand)
        if pk in seen_prompts or new_id in seen_ids or (bk and bk in seen_bodies):
            continue
        _clean_row_dict(cand)
        seen_prompts.add(pk)
        if bk:
            seen_bodies.add(bk)
        seen_ids.add(new_id)
        extra_tr.append(cand)
        if tgt == "en":
            extra_en_cnt += 1
    _write_jsonl(out_root / "transliteration_sfx/06_t1_translit_extra_off.jsonl", extra_tr)
    n_tr = len(tr_r5_hi) + len(tr_r5_off) + len(extra_tr)

    # 4. Light Format Compliance slice (~10% stratified from direct_off)
    all_fmt = _read_jsonl(r5_root / "core_translation/05_r5_direct_off.jsonl")
    picked_fmt = register(_stratified_sample(all_fmt, lambda r: r.get("group", "?"), format_count, rng))
    _write_jsonl(out_root / "core_translation/06_t1_format_light_off.jsonl", picked_fmt)

    # 5. Bounded preservation kl_only anchor (keeps T1 KL-bounded to stock for clean MOPD fusion §4.4.2)
    gen_kl = _read_jsonl(r5_root / "capability_anchors/05_r5_preserve_general_kl.jsonl")
    picked_kl = register(_stratified_sample(gen_kl, lambda r: r.get("group", "?"), kl_anchor_count, rng))
    _write_jsonl(out_root / "capability_anchors/06_t1_preserve_kl.jsonl", picked_kl)

    # 6. Validation splits
    val_out = out_root / "validation"
    val_out.mkdir(parents=True, exist_ok=True)
    for vf in ("val-r5-core.jsonl", "val-r5-euro6-translit.jsonl", "val-r5-preserve.jsonl"):
        src = r5_root / "validation" / vf
        if src.is_file():
            shutil.copy2(src, val_out / vf)

    _finalize_category_readmes(
        out_root,
        specialist_title="R6 Specialist T1 (Short Translation + Transliteration)",
        notes={
            "core_translation": "Short 22-lang translations (off-centered r5a1 style), clean JA conv, and ~10% stratified direct format.",
            "euro6_multilingual": "Clean Euro6 (nl, pl, cs, sv, el, uk) short translations.",
            "transliteration_sfx": "Boosted natural transliteration, proper-noun, and 20-language SFX/onomatopoeia corpus.",
            "capability_anchors": "Bounded stratified on-policy stock kl_only preservation anchors for MOPD KL control.",
        },
    )

    sup_total = n_core + n_euro + n_tr + len(picked_fmt)
    typer.echo(
        f"[build-t1] Built {out_root}: supervised={sup_total} "
        f"(core={n_core}, euro6={n_euro}, translit={n_tr} [+{len(extra_tr)} extra], format={len(picked_fmt)} [{100*len(picked_fmt)/max(1,sup_total):.1f}%]), "
        f"kl_only={len(picked_kl)}"
    )


def _sample_wiki_passages(
    wiki_dir: Path,
    *,
    per_lang: dict[str, int],
    cg: ContaminationGuard,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample multi-paragraph encyclopedic passages (1,800-4,000 chars) from local Wikipedia parquets."""
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    # Build source pools: English Wikipedia for en->all21 AND local Wikipedias for non-en->en & cross-lingual
    available = {p.stem: p for p in sorted(wiki_dir.glob("*.parquet")) if p.stem in LANG_META}
    if "en" not in available:
        raise FileNotFoundError(f"Expected en.parquet in {wiki_dir}")

    def extract_clean_passages(pq_path: Path, need: int, src_lang: str) -> list[tuple[str, str]]:
        pf = pq.ParquetFile(pq_path)
        found: list[tuple[str, str]] = []
        seen_titles: set[str] = set()
        min_ch = 1100 if src_lang in ("ja", "zh", "ko", "th") else 1800
        max_ch = 2400 if src_lang in ("ja", "zh", "ko", "th") else 3800
        skip_batches = rng.randint(0, max(0, min(8, (pf.metadata.num_rows // 256) - 2)))
        for b_idx, batch in enumerate(pf.iter_batches(batch_size=256, columns=["title", "text"])):
            if b_idx < skip_batches:
                continue
            if len(found) >= need:
                break
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            idxs = list(range(len(texts)))
            rng.shuffle(idxs)
            for i in idxs:
                if len(found) >= need:
                    break
                title = str(titles[i] or "").strip()
                raw = str(texts[i] or "").strip()
                if not title or title in seen_titles or len(raw) < 1600:
                    continue
                paras = [
                    p.strip()
                    for p in re.split(r"\n{2,}", raw)
                    if p.strip()
                    and not p.strip().startswith(("|", "{", "*", "=", "Category:", "See also", "References", "External links"))
                    and len(p.strip()) >= 140
                ]
                if len(paras) < 3:
                    continue
                chosen: list[str] = []
                total_ch = 0
                for p in paras:
                    if total_ch + len(p) > max_ch and len(chosen) >= 3:
                        break
                    chosen.append(p)
                    total_ch += len(p)
                    if len(chosen) >= 6:
                        break
                if len(chosen) < 3 or total_ch < min_ch or total_ch > max_ch + 600:
                    continue
                body = "\n\n".join(chosen)
                if cg.is_contaminated(body):
                    continue
                seen_titles.add(title)
                found.append((title, body))
        return found

    # Decide source->target pairs:
    # - For each non-en target lang: ~75% from en, ~25% from a distinct non-en source (when available)
    # - For target == en: evenly drawn from diverse non-en source wikipedias (ja, ko, zh, de, fr, es, ru, pl, nl, it, pt, ar, hi, tr, vi, id, th)
    src_needs: dict[str, int] = collections.Counter()
    plan: list[tuple[str, str]] = []  # (src_lang, tgt_lang)
    non_en_sources = [lg for lg in ("ja", "ko", "zh", "de", "fr", "es", "ru", "pl", "nl", "it", "pt", "ar", "tr", "vi", "id", "th", "hi") if lg in available]
    for tgt, cnt in per_lang.items():
        if tgt == "en":
            for k in range(cnt):
                src = non_en_sources[k % len(non_en_sources)]
                plan.append((src, "en"))
                src_needs[src] += 1
        else:
            n_cross = cnt // 4
            n_en = cnt - n_cross
            for _ in range(n_en):
                plan.append(("en", tgt))
                src_needs["en"] += 1
            cross_pool = [s for s in ("de", "fr", "es", "ja", "ko", "zh", "ru", "it", "pt") if s in available and s != tgt]
            for k in range(n_cross):
                src = cross_pool[k % len(cross_pool)]
                plan.append((src, tgt))
                src_needs[src] += 1

    pools: dict[str, list[tuple[str, str]]] = {}
    for src, need in src_needs.items():
        pools[src] = extract_clean_passages(available[src], need + 10, src)
        rng.shuffle(pools[src])

    jobs: list[dict[str, Any]] = []
    rng.shuffle(plan)
    for idx, (src, tgt) in enumerate(plan):
        if not pools.get(src):
            continue
        title, body = pools[src].pop()
        effort = "high" if (idx % 2 == 0) else "off"
        jobs.append({"idx": idx, "src": src, "tgt": tgt, "effort": effort, "title": title, "body": body})
    return jobs


@app.command("draft-t2-ldoc")
def draft_t2_ldoc(
    out_file: Annotated[Path, typer.Option("--out")] = Path("data_r6/t2_long_doc/06_t2_ldoc_wiki.jsonl"),
    wiki_dir: Annotated[Path | None, typer.Option("--wiki-dir", help="Optional Wikipedia parquet directory override")] = None,
    eval_dir: Annotated[Path, typer.Option("--eval-dir")] = Path("data/eval_suites"),
    val_dir: Annotated[Path, typer.Option("--val-dir")] = Path("data_r5/validation"),
    teacher_api: Annotated[str, typer.Option("--teacher-api")] = "http://127.0.0.1:8086/v1",
    teacher_model: Annotated[str, typer.Option("--teacher-model")] = "gemma-4-31b-it",
    per_lang_default: Annotated[int, typer.Option("--per-lang", help="Target passages per language (~22*N total)")] = 24,
    en_count: Annotated[int, typer.Option("--en-count", help="Target passages into English (non-en -> en)")] = 48,
    workers: Annotated[int, typer.Option("--workers")] = 4,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Synthesize clean 22-language multi-paragraph long-document translations via Gemma-4-31B (50% planning high / 50% off)."""
    s = get_settings()
    wiki_root = resolve_path(wiki_dir) if wiki_dir is not None else s.resolve(s.wiki_dir)
    if not (wiki_root / "en.parquet").is_file():
        alt = s.resolve(s.datasets_dir) / "pilot-raw" / "wikipedia"
        if (alt / "en.parquet").is_file():
            wiki_root = alt
    out_path = resolve_path(out_file)
    cg = ContaminationGuard.load_all(eval_dir=resolve_path(eval_dir), val_dir=resolve_path(val_dir))

    per_lang = {lang: (en_count if lang == "en" else per_lang_default) for lang in ALL_22_LANGS}
    jobs_cache = out_path.with_suffix(".jobs.json")
    if jobs_cache.is_file():
        jobs = json.loads(jobs_cache.read_text(encoding="utf-8"))
    else:
        t_s = time.time()
        jobs = _sample_wiki_passages(wiki_root, per_lang=per_lang, cg=cg, seed=seed)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        jobs_cache.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        print(f"[draft-t2-ldoc] Sampled & cached {len(jobs)} wiki passages in {time.time() - t_s:.1f}s -> {jobs_cache}", flush=True)
    existing = _read_jsonl(out_path)
    done_ids = {r["id"] for r in existing}
    todo = [j for j in jobs if f"r6-t2-ldoc-{j['src']}2{j['tgt']}-{j['idx']:04d}" not in done_ids]
    print(
        f"[draft-t2-ldoc] {len(jobs)} total passages ({len(existing)} already drafted, {len(todo)} todo) "
        f"via {teacher_model} @ {teacher_api} (workers={workers})",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = collections.Counter()
    t0 = time.time()

    def build_user_prompt(src_lang: str, tgt_lang: str, body: str, idx: int) -> str:
        tgt_en = LANG_META[tgt_lang][0]
        local_styles = LDOC_PROMPT_STYLES_LOCAL.get(tgt_lang, ())
        if local_styles and (idx % 3 == 0):
            return local_styles[idx % len(local_styles)].format(src=body)
        return LDOC_PROMPT_STYLES_EN[idx % len(LDOC_PROMPT_STYLES_EN)].format(tgt_en=tgt_en, src=body)

    def run_one(job: dict[str, Any]) -> dict[str, Any] | None:
        src_lang, tgt_lang, effort, body = job["src"], job["tgt"], job["effort"], job["body"]
        tgt_en = LANG_META[tgt_lang][0]
        src_en = LANG_META[src_lang][0]
        user_prompt = build_user_prompt(src_lang, tgt_lang, body, job["idx"])
        src_paras = [p for p in re.split(r"\n{2,}", body) if p.strip()]

        # Step 1: High-fidelity direct multi-paragraph translation from Gemma-4-31B
        sys_msg = (
            f"You are an expert literary and technical translator from {src_en} into natural, idiomatic {tgt_en}. "
            f"Translate EVERY paragraph completely and accurately. Preserve all paragraph breaks. "
            f"Never leave untranslated foreign words unless they are genuine proper nouns or standard acronyms. "
            f"Output ONLY the translated text — zero preamble, zero headers, zero translator notes."
        )
        try:
            rep = _chat_completion(
                teacher_api,
                teacher_model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_prompt}],
                temperature=0.35,
                max_tokens=4096,
                reasoning_effort="none",
                timeout_s=240.0,
            )
        except Exception as exc:
            with lock:
                stats[f"api_err:{type(exc).__name__}"] += 1
            return None

        ans = rep["answer"].strip()
        if rep["finish_reason"] == "length" or len(ans) < 400:
            with lock:
                stats["short_or_cut"] += 1
            return None
        if PREAMBLE_RX.search(ans) or TRAILING_NOTE_RX.search(ans):
            with lock:
                stats["preamble_or_note"] += 1
            return None
        if cg.is_contaminated(ans):
            with lock:
                stats["contam_ans"] += 1
            return None
        err = check_multilingual_answer(ans, tgt_lang, user_prompt)
        if err is not None:
            with lock:
                stats[f"oracle:{err.split(':')[0]}"] += 1
            return None
        ans_paras = [p for p in re.split(r"\n{2,}", ans) if p.strip()]
        if len(ans_paras) < max(2, int(len(src_paras) * 0.65)):
            with lock:
                stats["para_drop"] += 1
            return None

        # Step 2: For `high` rows, build a strictly non-copying concise 3-4 line English translation plan
        think_txt = ""
        if effort == "high":
            plan_sys = (
                "Write a concise 3-to-4-line English translation plan (register, key domain terms/proper-noun handling, "
                "paragraph cohesion, and script/leakage pitfalls). NEVER write full translated sentences or copy target-language clauses."
            )
            plan_usr = (
                f"Source language: {src_en}\nTarget language: {tgt_en}\nParagraphs: {len(src_paras)}\n"
                f"Opening excerpt: {body[:600]}\n\nWrite ONLY the 3-4 line English plan:"
            )
            try:
                prep = _chat_completion(
                    teacher_api,
                    teacher_model,
                    [{"role": "system", "content": plan_sys}, {"role": "user", "content": plan_usr}],
                    temperature=0.3,
                    max_tokens=220,
                    reasoning_effort="none",
                    timeout_s=120.0,
                )
                cand_think = prep["answer"].strip()
            except Exception:
                cand_think = ""
            if (
                not cand_think
                or len(cand_think) > 900
                or has_think_loop(cand_think) is not None
                or _char_ngram_overlap(cand_think, ans) >= 0.25
            ):
                # Clean deterministic fallback plan (zero copy shortcut)
                cand_think = (
                    f"- Target: natural {tgt_en} ({len(src_paras)} paragraphs), preserving structure and factual precision.\n"
                    f"- Register: informative encyclopedic prose; avoid literal calques and keep terminology consistent.\n"
                    f"- Guardrails: zero script mixing, zero untranslated English leakage, output direct translation only."
                )
            think_txt = cand_think

        row = {
            "id": f"r6-t2-ldoc-{src_lang}2{tgt_lang}-{job['idx']:04d}",
            "group": f"r6-ldoc-{tgt_lang}",
            "effort": effort,
            "tools": False,
            "history": "keep",
            "part": "long_translation",
            "lang": tgt_lang,
            "turns": [
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "think": think_txt,
                    "answer": ans,
                    "focus": _attach_direct_focus(ans),
                },
            ],
        }
        _clean_row_dict(row)
        return row

    written = 0
    with (
        out_path.open("a", encoding="utf-8", newline="\n") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex,
    ):
        futs = [ex.submit(run_one, j) for j in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            row = fut.result()
            if row is not None:
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    written += 1
                    stats["ok"] += 1
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(
                    f"[draft-t2-ldoc] {k}/{len(todo)} ({written} kept, {el/60:.1f}m) | top_stats={dict(stats.most_common(6))}",
                    flush=True,
                )
    print(f"[draft-t2-ldoc] DONE: +{written} new rows (total={len(existing) + written}) -> {out_path}", flush=True)


_VALID_BATCH_LANGS = frozenset(
    {"ko", "ja", "zh", "zh-TW", "en", "es", "fr", "de", "ru", "pt", "it", "ar", "hi", "vi", "th", "id", "tr", "pl", "nl", "sv", "uk", "el", "cs"}
)
_BATCH_PAIR_ID_RE = re.compile(r"^(?:b4doc|b4long|b4)-([a-z]{2}(?:-TW)?)-([a-z]{2}(?:-TW)?)-", re.I)
_BATCH_TGT_ID_RE = re.compile(r"^(?:tbtr-(?:rw|edit|write)|p4zf-td-(?:rpg|tsv))-([a-z]{2}(?:-TW)?)-", re.I)
_BATCH_DST_PATH_RE = re.compile(r"(?:dst|out|target)_([a-z]{2}(?:-TW)?)_", re.I)


def _infer_batch_lang(row: dict[str, Any]) -> str | None:
    """Preserve explicit `lang` or infer ISO target language from structured batch row id / destination path."""
    raw_lang = row.get("lang")
    if isinstance(raw_lang, str) and raw_lang.strip():
        return raw_lang.strip()
    rid = str(row.get("id") or "")
    m = _BATCH_PAIR_ID_RE.match(rid)
    if m:
        cand = m.group(2)
        if cand in _VALID_BATCH_LANGS:
            return cand
    m = _BATCH_TGT_ID_RE.match(rid)
    if m:
        cand = m.group(1)
        if cand in _VALID_BATCH_LANGS:
            return cand
    turns = row.get("turns") or []
    head_txt = " ".join(str(t.get("content") or "")[:400] for t in turns[:2])
    m = _BATCH_DST_PATH_RE.search(head_txt)
    if m and m.group(1) in _VALID_BATCH_LANGS:
        return m.group(1)
    # RPG batch rows without language code in ID: detect dominant Hangul in Write payload
    if rid.startswith("rpgtr-"):
        blob = " ".join(
            json.dumps(t.get("tool_calls") or [], ensure_ascii=False)
            for t in turns
            if t.get("role") == "assistant"
        )
        ko_cnt = sum(1 for ch in blob if "\uac00" <= ch <= "\ud7a3")
        if ko_cnt >= 20:
            return "ko"
    return None


@app.command("build-t2")
def build_t2(
    ldoc_file: Annotated[Path, typer.Option("--ldoc-file")] = Path("data_r6/t2_long_doc/06_t2_ldoc_wiki.jsonl"),
    r5_dir: Annotated[Path, typer.Option("--r5-dir")] = Path("data_r5"),
    raw_dir: Annotated[Path, typer.Option("--raw-dir")] = Path("data"),
    eval_dir: Annotated[Path, typer.Option("--eval-dir")] = Path("data/eval_suites"),
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data_r6/t2_long_doc"),
    format_count: Annotated[int, typer.Option("--format-count")] = 140,
    kl_general_count: Annotated[int, typer.Option("--kl-general-count")] = 60,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Assemble Specialist T2 (`data_r6/t2_long_doc/`): long-docs + audited structured batch + multiturn + ~12% format + kl_only."""
    rng = random.Random(seed)
    r5_root = resolve_path(r5_dir)
    raw_root = resolve_path(raw_dir)
    eval_root = resolve_path(eval_dir)
    out_root = resolve_path(out_dir)
    ldoc_path = resolve_path(ldoc_file)

    cg = ContaminationGuard.load_all(eval_dir=eval_root, val_dir=r5_root / "validation")
    seen_prompts: set[str] = set()
    seen_bodies: set[str] = set()
    seen_ids: set[str] = set()

    # 1. Drafted 22-lang multi-paragraph long documents (split ~30 into held-out val-r6-t2-ldoc!)
    all_ldoc = _read_jsonl(ldoc_path)
    rng.shuffle(all_ldoc)
    val_ldoc: list[dict[str, Any]] = []
    train_ldoc: list[dict[str, Any]] = []
    val_per_lang: collections.Counter[str] = collections.Counter()
    for r in all_ldoc:
        pk = _prompt_key(r)
        bk = _body_key(r)
        if pk in seen_prompts or r["id"] in seen_ids or (bk and bk in seen_bodies):
            continue
        _clean_row_dict(r)
        seen_prompts.add(pk)
        if bk:
            seen_bodies.add(bk)
        seen_ids.add(r["id"])
        lg = str(r.get("lang") or "?")
        if len(val_ldoc) < 30 and val_per_lang[lg] < 2:
            val_ldoc.append(r)
            val_per_lang[lg] += 1
        else:
            train_ldoc.append(r)
    _write_jsonl(out_root / "core_translation/06_t2_ldoc_train.jsonl", train_ldoc)

    # 2. Curated structured long/batch localization rows from data/tool_calling_batch/00_base.jsonl
    raw_tb = _read_jsonl(raw_root / "tool_calling_batch/00_base.jsonl")
    clean_tb: list[dict[str, Any]] = []
    tb_drop = collections.Counter()
    for r in raw_tb:
        if r.get("group") not in T2_ALLOWED_BATCH_GROUPS:
            tb_drop["group_excluded"] += 1
            continue
        turns = r.get("turns") or []
        all_user = "\n".join(str(t.get("content") or "") for t in turns if t.get("role") == "user")
        if cg.is_contaminated(all_user):
            tb_drop["contaminated"] += 1
            continue
        bad = False
        fixed_turns: list[dict[str, Any]] = []
        for t in turns:
            nt = dict(t)
            if nt.get("role") == "assistant":
                th = str(nt.get("think") or "").strip()
                ans = str(nt.get("answer") or "").strip()
                if th and has_think_loop(th) is not None:
                    bad = True
                    break
                # Strip verbatim-copy <think> into concise non-copying plan so T2 never learns copy shortcut
                if th and ans and _char_ngram_overlap(th, ans) >= 0.35:
                    nt["think"] = "Translate every entry cleanly while preserving exact structure, keys, tags, and placeholders."
            fixed_turns.append(nt)
        if bad:
            tb_drop["think_loop"] += 1
            continue
        inferred_lang = _infer_batch_lang(r)
        cand = {
            "id": f"r6-t2-tb-{r['id']}",
            "group": str(r["group"]),
            "effort": str(r.get("effort") or "high"),
            "tools": r.get("tools", False),
            "history": str(r.get("history") or "keep"),
            "part": "tool_calling_batch",
            "turns": fixed_turns,
        }
        if inferred_lang:
            cand["lang"] = inferred_lang
        pk = _prompt_key(cand)
        bk = _body_key(cand)
        if pk in seen_prompts or cand["id"] in seen_ids or (bk and bk in seen_bodies):
            continue
        try:
            _clean_row_dict(cand)
        except Exception:
            tb_drop["schema_err"] += 1
            continue
        seen_prompts.add(pk)
        if bk:
            seen_bodies.add(bk)
        seen_ids.add(cand["id"])
        clean_tb.append(cand)
    _write_jsonl(out_root / "tool_calling_batch/06_t2_batch_curated.jsonl", clean_tb)

    # 3. Clean multi-turn conversations from data_r5/multiturn_conversation/*
    mt_rows: list[dict[str, Any]] = []
    for rel in (
        "multiturn_conversation/05_r5_multiturn_clean.jsonl",
        "multiturn_conversation/05_r5_curated_multiturn_thinking.jsonl",
        "multiturn_conversation/05_r5_curated_multiturn_u4.jsonl",
    ):
        for r in _read_jsonl(r5_root / rel):
            pk = _prompt_key(r)
            bk = _body_key(r)
            if pk in seen_prompts or r["id"] in seen_ids or (bk and bk in seen_bodies):
                continue
            _clean_row_dict(r)
            seen_prompts.add(pk)
            if bk:
                seen_bodies.add(bk)
            seen_ids.add(r["id"])
            mt_rows.append(r)
    _write_jsonl(out_root / "multiturn_conversation/06_t2_multiturn.jsonl", mt_rows)

    # 4. Light Format Compliance slice (~12%: structural / placeholder / register / direct)
    all_fmt = _read_jsonl(r5_root / "core_translation/05_r5_direct_off.jsonl")
    picked_fmt = _stratified_sample(all_fmt, lambda r: r.get("group", "?"), format_count, rng)
    clean_fmt = []
    for r in picked_fmt:
        pk = _prompt_key(r)
        bk = _body_key(r)
        if pk in seen_prompts or r["id"] in seen_ids or (bk and bk in seen_bodies):
            continue
        _clean_row_dict(r)
        seen_prompts.add(pk)
        if bk:
            seen_bodies.add(bk)
        seen_ids.add(r["id"])
        clean_fmt.append(r)
    _write_jsonl(out_root / "core_translation/06_t2_format_light_off.jsonl", clean_fmt)

    # 5. Bounded preservation kl_only anchor (agentic 63 + stratified general 60)
    ag_kl = _read_jsonl(r5_root / "tool_calling_batch/05_r5_preserve_agentic_kl.jsonl")
    gen_kl = _stratified_sample(
        _read_jsonl(r5_root / "capability_anchors/05_r5_preserve_general_kl.jsonl"),
        lambda r: r.get("group", "?"),
        kl_general_count,
        rng,
    )
    _write_jsonl(out_root / "capability_anchors/06_t2_preserve_kl.jsonl", ag_kl + gen_kl)

    # 6. Validation splits
    val_out = out_root / "validation"
    val_out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(val_out / "val-r6-t2-ldoc.jsonl", val_ldoc)
    for vf in ("val-r5-multiturn.jsonl", "val-r5-preserve.jsonl"):
        src = r5_root / "validation" / vf
        if src.is_file():
            shutil.copy2(src, val_out / vf)

    _finalize_category_readmes(
        out_root,
        specialist_title="R6 Specialist T2 (Long-Document Translation + Structured Batch)",
        notes={
            "core_translation": "Newly synthesized 22-lang multi-paragraph long docs (high/off) + ~12% light format compliance.",
            "tool_calling_batch": "Audited structured JSON/RPG/TSV/document batch localization rows (zero copy shortcut).",
            "multiturn_conversation": "Clean multi-turn language-switching conversations.",
            "capability_anchors": "Bounded on-policy stock agentic + general kl_only preservation anchors for MOPD KL control.",
        },
    )

    # Remove intermediate raw draft file inside out_root if it sits at root so assemble doesn't double-count it
    if ldoc_path.parent.resolve() == out_root.resolve():
        typer.echo(f"[build-t2] Note: keep {ldoc_path.name} outside assemble path or pass --ldoc-file in runs/")

    sup_total = len(train_ldoc) + len(clean_tb) + len(mt_rows) + len(clean_fmt)
    typer.echo(
        f"[build-t2] Built {out_root}: supervised={sup_total} "
        f"(ldoc={len(train_ldoc)} [val={len(val_ldoc)}], batch={len(clean_tb)} [dropped={dict(tb_drop)}], "
        f"multiturn={len(mt_rows)}, format={len(clean_fmt)} [{100*len(clean_fmt)/max(1,sup_total):.1f}%]), "
        f"kl_only={len(ag_kl) + len(gen_kl)}"
    )


if __name__ == "__main__":
    app()
