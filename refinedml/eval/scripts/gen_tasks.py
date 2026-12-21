"""gen_tasks.py PLAN OUT.jsonl [--sample N] [--workers 4] [--temperature 0.8] [--retries 1] [--seeds DIR]
          qa OUT.jsonl FILE.txt [--n 4]

The teacher writes the translation tasks themselves - the request a user might type, the source text, the names it
had to render and the translation - for every language, direction and case of a balanced plan; this script checks
each one and asks again for what is wrong.  (The user asked for the prompts themselves to come from the teacher and
be checked here, and for more than literal prose: free translation of idioms, onomatopoeia, transliteration, and
requests whose language differs from the source's and the target's.)

Directions, for each of the 20 languages beside English: English into it and it into English, eleven cases each
(encyclopedia, news, how-to, dialogue, fiction, comic and game sound effects, idioms and slang, interface strings
with placeholders, technical, two paragraphs, a source with English mixed into it); and for each of them three
kinds of request in a third language (an English request for the language's text to come out in Korean, a Korean
request for English to come out in it, a request in the language for Japanese to come out in English).

What comes back has to be in the four blocks, and it holds when the request, the source and the translation are
each in their language (by script and stop words), the translation carries no other script, its length against the
source is sane, every placeholder and line of an interface string survives, the paragraphs of a two-paragraph
piece stay two, no English is left inside a translation out of English, and every line of the names block shows
in the source and in the translation.

    {"id", "src", "tgt", "req", "case", "seed", "request", "source", "note", "translation", "ok", "problems", "tries", "seconds"}

The topic of each task is a real title of the source language's Wikipedia (the parquet files under --seeds), so
that names and terms come up as they do in real text.  ids already in OUT.jsonl are skipped."""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
URL = os.environ.get("TEACHER_URL", "http://127.0.0.1:8085")
MODEL = os.environ.get("TEACHER_MODEL", "gemma-4-31b-it")

NAME = {"ko": "Korean", "ja": "Japanese", "zh": "Mandarin Chinese in simplified characters", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian",
        "ms": "Malay", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "ar": "Modern Standard Arabic", "tr": "Turkish", "es": "Spanish",
        "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian", "ru": "Russian", "pl": "Polish", "nl": "Dutch",
        "cs": "Czech", "sv": "Swedish", "el": "Greek", "uk": "Ukrainian", "en": "English"}
OTHER = [l for l in NAME if l != "en"]
SCRIPTS = {"hangul": "\uac00-\ud7af", "kana": "\u3040-\u30ff", "hanzi": "\u3400-\u4dbf\u4e00-\u9fff", "thai": "\u0e00-\u0e7f",
           "arabic": "\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff", "devanagari": "\u0900-\u0963\u0966-\u097f", "bengali": "\u0980-\u09ff", "tamil": "\u0b80-\u0bff",
           "cyrillic": "\u0400-\u052f", "greek": "\u0370-\u03ff\u1f00-\u1fff", "latin": "A-Za-z\u00c0-\u024f\u1e00-\u1eff"}   # not the danda (\u0964), which Bengali shares with Hindi
SCRIPT_RX = {k: re.compile("[" + v + "]") for k, v in SCRIPTS.items()}
SCRIPT_OF = {"ko": {"hangul"}, "ja": {"hanzi", "kana"}, "zh": {"hanzi"}, "th": {"thai"}, "ar": {"arabic"}, "hi": {"devanagari"}, "bn": {"bengali"},
             "ta": {"tamil"}, "ru": {"cyrillic"}, "uk": {"cyrillic"}, "el": {"greek"}}
for _l in ("en", "vi", "id", "ms", "tr", "es", "fr", "de", "pt", "it", "pl", "nl", "cs", "sv"):
    SCRIPT_OF[_l] = {"latin"}
NON_LATIN = [k for k in SCRIPTS if k != "latin"]
STOP = {
    "en": " the and of to is in that it with for was are",
    "vi": " và của là trong cho với một không các",
    "id": " dan yang di dengan ini untuk tidak itu dari ada",
    "ms": " dan yang di dengan ini untuk tidak itu dari adalah",
    "tr": " ve bir bu için değil ile olan olarak",
    "es": " el la de que y en los las con por una para",
    "fr": " le la de les et est des une dans pour que sur",
    "de": " der die und das ist mit den für auf nicht ein",
    "pt": " o a que de do da não em para com os uma",
    "it": " il la che di e non per con una del gli sono",
    "nl": " de het een en van is dat op voor niet zijn",
    "pl": " nie jest do na się że to w i z oraz",
    "cs": " je na se v a že to do pro jsou není",
    "sv": " och att det som en på är för av med till",
}
STOP = {k: [" " + w + " " for w in v.split()] for k, v in STOP.items()}
KIN = {"id": {"id", "ms"}, "ms": {"id", "ms"}}
# how many characters a language takes for what English takes one for
CHARS = {"en": 1.0, "ko": 0.55, "ja": 0.8, "zh": 0.55, "th": 0.85, "vi": 1.15, "id": 0.95, "ms": 0.95, "hi": 0.95, "bn": 1.0, "ta": 1.25, "ar": 0.85,
         "tr": 1.05, "es": 1.1, "fr": 1.1, "de": 1.15, "pt": 1.1, "it": 1.1, "ru": 1.05, "pl": 1.15, "nl": 1.1, "cs": 1.1, "sv": 1.05, "el": 1.1, "uk": 1.05}

CASES = [
    ("encyclopedia", "an encyclopedia-style paragraph: neutral and factual, with dates, numbers and proper names", "about 70 words"),
    ("news", "a short news report paragraph: who, what, where and when, with one quotation", "about 80 words"),
    ("howto", "practical step-by-step instructions (a dish, a repair, a piece of software) in the imperative", "5 to 7 steps"),
    ("dialogue", "a casual conversation between two people, colloquial, one turn a line", "6 to 8 lines"),
    ("fiction", "a narrative passage with description and feeling, a literary tone", "about 90 words"),
    ("soundfx", "a scene from a comic, a light novel or a game: narration with sound effects and mimetic words, plus one or two lines of character speech",
     "about 70 words"),
    ("idiom", "text full of idioms, proverbs or slang, the kind that is translated by meaning and not word for word", "about 70 words"),
    ("ui", "user-interface strings of a game or an app (menu items, tooltips, system messages), one string a line; put a placeholder "
           "such as {player}, {n} or %d into three of the lines and a tag such as <color=red>...</color> into one", "7 lines, each under 60 characters"),
    ("technical", "a technical explanation from science, engineering or computing, with its terminology", "about 80 words"),
    ("multi", "two paragraphs on the topic, 3 to 4 sentences each, separated by one empty line", "about 120 words"),
    ("mixedsrc", "the source language with a few English words inside it, as really happens: a brand, a slogan, a technical term, a quoted title",
     "about 70 words"),
]
CASE_NO_NAMES = {"ui", "dialogue", "howto", "soundfx"}
MIXED = {
    "m1": lambda l: ("en", l, "ko", ["ui", "dialogue", "soundfx", "fiction", "idiom"]),
    "m2": lambda l: ("ko", "en", l, ["howto", "news", "encyclopedia", "technical", "multi"]),
    "m3": lambda l: (l, "ko" if l == "ja" else "ja", "en", ["dialogue", "ui", "soundfx", "idiom"]),
}

PROMPT = """You are writing one item of a translation training set. Make it something a real user could have asked and a real writer could have written.

Languages: the REQUEST is written in {r}. The SOURCE text is written in {s}. The TRANSLATION is written in {t}.
Kind of text: {case}
Length of the source: {length} (in the source language's own measure of that length).
Topic: {seed}
Use the topic only as a starting point; details may be invented, they need not be true.

Write exactly these four blocks and nothing else:
<request>
One or two sentences in {r}, in a user's own voice, asking for the source to be translated into {t}.{request_extra}
</request>
<source>
The source text in {s}.
</source>
<names>
For each proper name, technical term, idiom, sound effect or culture-bound item whose rendering in {t} needed a decision, one line "as written in the source: as written in the translation". Up to 10 lines.
</names>
<translation>
The translation in {t}: faithful in meaning, natural in {t}, in the register of the source, with the same paragraphs and lines{translation_extra}.
</translation>"""


def plan(seeds_dir, a):
    titles = {}

    def load(lang):
        if lang not in titles:
            import pyarrow.parquet as pq
            col = pq.read_table(os.path.join(seeds_dir, lang + ".parquet"), columns=["title"]).column("title").to_pylist()
            good = sorted({t for t in col if 3 <= len(t) <= 60 and "(" not in t and ":" not in t and not t.startswith("List") and not t.isdigit()})
            random.Random(zlib.crc32(lang.encode())).shuffle(good)
            titles[lang] = good
        return titles[lang]

    rows, used = [], Counter()

    def add(src, tgt, req, case, tag):
        pool = load(src)
        if not pool:
            return
        seed = pool[(used[src] * 7919) % len(pool)]
        used[src] += 1
        rows.append({"id": "%s-%s2%s-r%s-%s-%02d" % (tag, src, tgt, req, case, used[src]), "src": src, "tgt": tgt, "req": req, "case": case, "seed": seed})

    if a.directions:
        for lang in OTHER:
            for case, _c, _l in CASES:
                for _i in range(a.per_case):
                    add("en", lang, lang, case, "a")
                    add(lang, "en", "en", case, "a")
    if a.mixed:
        for lang in OTHER:
            for kind, spec in MIXED.items():
                r, s, t, cases = spec(lang)
                for case in cases:
                    for _i in range(a.per_mixed):
                        add(s, t, r, case, kind)
    return rows


def ask(content, temperature):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 8192, "reasoning_effort": "off",
            "temperature": temperature, "top_p": 0.95}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    return {"content": ch["message"].get("content") or "", "reasoning": ch["message"].get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "seconds": round(time.time() - t0, 1)}


def parse(content):
    """(request, source, names, translation): the four blocks; the closing tags may be left out"""
    out = []
    for name in ("request", "source", "names", "translation"):
        m = re.search(r"<%s>(.*?)(?:</%s>)" % (name, name), content, flags=re.S) or re.search(r"<%s>(.*?)\s*$" % name, content, flags=re.S)
        out.append(m.group(1).strip() if m else None)
    return out


def script_counts(text):
    return {k: len(rx.findall(text)) for k, rx in SCRIPT_RX.items()}


def lang_of(text):
    """the language a text is written in, told by its script and, in Latin script, by its stop words"""
    c = script_counts(text)
    letters = sum(c.values())
    if not letters:
        return None
    for k in ("hangul", "kana", "thai", "arabic", "devanagari", "bengali", "tamil", "cyrillic"):
        if c[k] >= 0.3 * letters:
            if k == "cyrillic":
                low_c = text.casefold()
                uk_n = sum(low_c.count(ch) for ch in "ґєїі")
                ru_n = sum(low_c.count(ch) for ch in "ёъыэ")
                if uk_n > 0 and uk_n >= ru_n:
                    return "uk"
                return "ru"
            return {"hangul": "ko", "kana": "ja", "thai": "th", "arabic": "ar", "devanagari": "hi", "bengali": "bn", "tamil": "ta"}[k]
    if c["hanzi"] >= 0.3 * letters:
        return "ja" if c["kana"] >= 0.05 * max(1, c["hanzi"]) else "zh"
    low = " " + re.sub(r"[^\w\s]", " ", text.lower()) + " "
    if len(re.findall(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", low)) >= 0.02 * letters:
        return "vi"
    best, hits = None, 0
    for l, words in STOP.items():
        h = sum(1 for w in words if w in low)
        if h > hits:
            best, hits = l, h
    return best


def in_language(text, lang):
    """whether a text can pass for `lang`: its script, and, when long enough, its words"""
    c = script_counts(text)
    letters = sum(c.values())
    if not letters:
        return False
    own = SCRIPT_OF[lang]
    if sum(c[k] for k in own) < 0.6 * letters:
        return False
    if len(text) >= (150 if own == {"latin"} else 80):     # a short Latin-script text has too few stop words to tell
        seen = lang_of(text)
        if seen and seen != lang and seen not in KIN.get(lang, ()):
            return False
    return True


def tidy_note(note, source, trans):
    kept = []
    for line in (note or "").splitlines():
        line = line.strip().lstrip("-•* ").strip()
        m = re.split(r"\s*[:：—–→=]\s*|\s+-\s+", line, maxsplit=1)
        if len(m) == 2 and m[0].strip() in source and m[1].strip() in trans and m[0].strip() != m[1].strip():
            kept.append("%s: %s" % (m[0].strip(), m[1].strip()))
    return "\n".join(dict.fromkeys(kept))


def check(row, request, source, trans, note):
    s, t, r, case = row["src"], row["tgt"], row["req"], row["case"]
    p = []
    for name, text, lang in (("request", request, r), ("source", source, s), ("translation", trans, t)):
        if not text:
            p.append("the %s block is missing or empty" % name)
        elif re.search(r"</?(request|source|names|translation)>", text):
            p.append("a block tag is left inside the %s" % name)
    if p:
        return p
    if len(request) > 700:
        p.append("the request is too long: it should be one or two sentences")
    if not in_language(request, r):
        p.append("the request is not written in %s" % NAME[r])
    if not in_language(source, s):
        p.append("the source is not written in %s" % NAME[s])
    if not in_language(trans, t):
        p.append("the translation is not written in %s" % NAME[t])
    if p:
        return p
    c = script_counts(trans)
    letters = max(1, sum(c.values()))
    own = SCRIPT_OF[t]
    other = sum(v for k, v in c.items() if k not in own and k != "latin")
    if other > 0.02 * letters or ("latin" not in own and c["latin"] > 0.25 * letters):
        p.append("the translation carries another script (%s)" % ", ".join(k for k, v in c.items() if k not in own and v))
    if s == "en" and t != "en" and "latin" not in own:
        left = [w for w in set(re.findall(r"[A-Za-z]{4,}", trans)) if w.islower() and w in source]
        if len(left) >= 3:
            p.append("English words are left in the translation: " + " ".join(sorted(left)[:6]))
    if s != "en" and "latin" not in SCRIPT_OF[s] and case not in ("mixedsrc", "ui"):
        eng = [w for w in set(re.findall(r"[A-Za-z]{4,}", source)) if w.islower()]
        if len(eng) >= 3:
            p.append("the source has English words in it: " + " ".join(sorted(eng)[:6]))
    if source.strip() == trans.strip():
        p.append("the translation is a copy of the source")
    ratio = len(trans) / max(1, len(source)) * CHARS[s] / CHARS[t]
    if not 0.45 <= ratio <= 2.2:
        p.append("the translation's length against the source's is off (ratio %.2f after the scripts' measure)" % ratio)
    if re.search(r"^\s*(sure|here is|here's|certainly|of course|translation:|translated:)", trans, flags=re.I):
        p.append("the translation opens with something said to the user")
    if case == "ui":
        marks = re.findall(r"\{[^}{}]+\}|%[ds]|<[^<>]+>", source)
        lost = [m for m in marks if m not in trans]
        if lost:
            p.append("placeholders or tags of the source are missing from the translation: " + " ".join(lost[:5]))
        if source.count("\n") + 1 != trans.count("\n") + 1:
            p.append("the translation has %d lines, the source %d" % (trans.count("\n") + 1, source.count("\n") + 1))
    if case == "multi" and source.count("\n\n") != trans.count("\n\n"):
        p.append("the translation does not have the source's two paragraphs")
    if case == "dialogue" and source.count("\n") + 1 != trans.count("\n") + 1:
        p.append("the turns of the dialogue are not one a line in the translation")
    return p


def work(row, a):
    case = next(c for c in CASES if c[0] == row["case"])
    problems, last = [], None
    t0 = time.time()
    for t in range(1, a.retries + 2):
        text = PROMPT.format(
            r=NAME[row["req"]], s=NAME[row["src"]], t=NAME[row["tgt"]], case=case[1], length=case[2], seed=row["seed"],
            request_extra=" Ask for the placeholders and the tags to be kept exactly and the line count unchanged." if row["case"] == "ui" else "",
            translation_extra="; keep every placeholder and tag exactly as it is" if row["case"] == "ui" else "")
        if t > 1:
            text += "\n\nYour last attempt had these problems; write the item again without them:\n" + "\n".join("- " + q for q in problems)
        try:
            last = ask(text, a.temperature)
        except urllib.error.HTTPError as e:
            return dict(row, request=None, source=None, note=None, translation=None, ok=False, problems=["HTTP %s" % e.code], tries=t, seconds=round(time.time() - t0, 1))
        except Exception as e:  # noqa: BLE001 - asked again next run
            return dict(row, request=None, source=None, note=None, translation=None, ok=False, problems=["error: %s" % str(e)[:160]], tries=t, seconds=round(time.time() - t0, 1))
        request, source, names, trans = parse(last["content"])
        request, source, trans = request or "", source or "", trans or ""
        problems = check(row, request, source, trans, names)
        if not problems:
            break
    ok = not problems
    note = tidy_note(names, source, trans) if ok else None
    return dict(row, request=request, source=source, note=note, translation=trans, ok=ok, problems=problems, tries=t,
                seconds=round(time.time() - t0, 1), finish=last["finish"] if last else None)


def qa(a):
    """a reading file: N tasks a (source, target) pair, the request, the source, the note and the translation"""
    rows = [json.loads(l) for l in open(a.a, encoding="utf-8") if l.strip()]
    ok = {}
    for r in rows:
        if r["ok"]:
            ok.setdefault((r["src"], r["tgt"]), {})[r["id"]] = r
    out = []
    for (s, t), items in sorted(ok.items()):
        for r in random.Random(3).sample(list(items.values()), min(a.n, len(items))):
            out.append("=" * 100)
            out.append("[%s] request in %s | %s > %s | %s | topic: %s | %d > %d chars | tries %d" % (
                r["id"], r["req"], s, t, r["case"], r["seed"], len(r["source"]), len(r["translation"]), r["tries"]))
            out.append("REQUEST : " + r["request"])
            out.append("SOURCE  : " + r["source"])
            out.append("NOTE    : " + (r["note"] or "").replace("\n", " ; "))
            out.append("TRANSL. : " + r["translation"])
    open(a.b, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("%d tasks written to %s" % (len(out) // 6, a.b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "qa"))
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("c", nargs="?")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import env_paths as EP
    ap.add_argument("--seeds", default=EP.WIKI_DIR)
    ap.add_argument("--per-case", type=int, default=6, help="tasks a case for English into a language and for it into English")
    ap.add_argument("--per-mixed", type=int, default=1, help="tasks a case for each of the three kinds of request in a third language")
    ap.add_argument("--directions", action="store_true", default=True)
    ap.add_argument("--mixed", action="store_true", default=True)
    ap.add_argument("--sample", type=int, help="only the first N tasks of the plan")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--n", type=int, default=4, help="qa: tasks a pair")
    a = ap.parse_args()
    if a.mode == "qa":
        qa(a)
        return
    rows = plan(a.seeds, a)
    print("plan: %d tasks (%s)" % (len(rows), ", ".join("%s %d" % kv for kv in sorted(Counter("%s>%s" % (r["src"], r["tgt"]) for r in rows).items()))), flush=True)
    if a.sample:
        random.Random(1).shuffle(rows)
        rows = rows[: a.sample]
    done = set()
    if os.path.isfile(a.b):
        for l in open(a.b, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                if d.get("ok"):
                    done.add(d["id"])
    todo = [r for r in rows if r["id"] not in done]
    print("%d to go" % len(todo), flush=True)
    lock = threading.Lock()
    stats = Counter()

    def run(row):
        out = work(row, a)
        with lock:
            with open(a.b, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            stats["ok" if out["ok"] else "failed"] += 1
            n = sum(stats.values())
            if n % 25 == 0 or not out["ok"]:
                print("%5d/%d  ok %d  failed %d  last %s>%s asked in %s %s %.0fs%s" % (
                    n, len(todo), stats["ok"], stats["failed"], out["src"], out["tgt"], out["req"], out["case"], out["seconds"],
                    "" if out["ok"] else "  <- " + "; ".join(out["problems"])[:170]), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, todo))
    print("done: %s" % dict(stats), flush=True)
    fails = Counter(re.sub(r"[:(].*", "", q) for l in open(a.b, encoding="utf-8") if l.strip() and not (json.loads(l)["ok"]) for q in json.loads(l)["problems"])
    for k, v in fails.most_common(15):
        print("  %4d  %s" % (v, k))


if __name__ == "__main__":
    main()
