"""p4_lang.py - the languages of an answer, for the fourth pilot's measure of mixing

    sentences(text)      [(a sentence, its language, how surely)] over the answer's sentences that have twenty letters
                         or more, the language told by lingua (n-gram models of the seventeen languages); code,
                         mathematics, addresses and quotations are out
    other_letters(...)   the letters of the sentences surely in a language that is not among the allowed ones, and all
                         their letters: under SURE the label is not held against the answer
    foreign_runs(text, tgt, user)  the letters of the scripts the target language is not written in, outside code,
                         mathematics and quotations, in runs of two letters or more that the user's own message
                         does not have (a name, a line of the source that the answer quotes is its own)
    foreign_where(...)   those runs"""
import json
import os
import re

from lingua import Language, LanguageDetectorBuilder

from gen_tasks import SCRIPTS, SCRIPT_OF

LANGS = {"en": Language.ENGLISH, "ko": Language.KOREAN, "ja": Language.JAPANESE, "zh": Language.CHINESE, "es": Language.SPANISH,
         "fr": Language.FRENCH, "de": Language.GERMAN, "pt": Language.PORTUGUESE, "it": Language.ITALIAN, "ru": Language.RUSSIAN,
         "ar": Language.ARABIC, "hi": Language.HINDI, "th": Language.THAI, "vi": Language.VIETNAMESE, "id": Language.INDONESIAN,
         "tr": Language.TURKISH, "ms": Language.MALAY,
         "nl": Language.DUTCH, "pl": Language.POLISH, "cs": Language.CZECH, "sv": Language.SWEDISH, "el": Language.GREEK, "uk": Language.UKRAINIAN}
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]{1,400}\$", re.S)
BARE_MATH = re.compile(r"\b[A-Za-z0-9]+_[α-ωΑ-Ω]{1,4}\b")
URL = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+")
QUOTED = re.compile(r"«[^»\n]*»|“[^”\n]*”|\"[^\"\n]*\"|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|《[^》\n]*》|〈[^〉\n]*〉")
PAREN_GLOSS = re.compile(r"\([^()\n]{1,36}\)|（[^（）\n]{1,36}）")
QUOTE = re.compile(QUOTED.pattern + r"|^>[^\n]*", re.M)     # quoted strings and line-start markdown blockquotes only (never `->` or `x > 0`!)
LETTER = re.compile(r"[^\W\d_]")
SENT = re.compile(r"\n+|(?<=[.!?。．！？;；:])\s+")
RUN = {k: re.compile("[" + v + "]{2,}") for k, v in SCRIPTS.items()}
SINGLE_CHAR = {k: re.compile("[" + v + "]") for k, v in SCRIPTS.items() if k not in ("latin", "greek")}
_det = None
_zh_simp_only = None


def _load_zh_simp_only():
    global _zh_simp_only
    if _zh_simp_only is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.normpath(os.path.join(here, "..", "..", "train", "assets", "zh_simplified_only.json"))
        if os.path.isfile(cand):
            with open(cand, encoding="utf-8") as fh:
                _zh_simp_only = frozenset(chr(int(cp)) for cp in json.load(fh))
        else:
            _zh_simp_only = frozenset()
    return _zh_simp_only


def detector():
    global _det
    if _det is None:
        _det = LanguageDetectorBuilder.from_languages(*LANGS.values()).build()
    return _det


def prose(text):
    """the answer without its code, mathematics (including bare Greek-indexed tensors like G_μν) and addresses"""
    return URL.sub(" ", BARE_MATH.sub(" ", MATH.sub(" ", CODE.sub(" ", text or ""))))


SURE = 0.9          # the confidence a sentence's language needs to be held against the answer: under it the close
                    # languages (Spanish and Portuguese, Italian and French, Indonesian and Malay) are told apart by guess


def sentences(text):
    """[(a sentence of the answer, its language, how surely)] over those with twenty letters or more"""
    sents = [s for s in SENT.split(QUOTED.sub(" ", prose(text))) if len(LETTER.findall(s)) >= 20]
    if not sents:
        return []
    return [(s, v[0].language.iso_code_639_1.name.lower(), v[0].value)
            for s, v in zip(sents, detector().compute_language_confidence_values_in_parallel(sents))]


def other_letters(text, keep, tgt=None):
    """(the letters of the answer's sentences surely in a language that is not among `keep`, all their letters).  A
    sentence too short for its language to be told surely is passed over - but where no sentence is surely in a kept
    language, an answer surely in another as a whole is held to the whole (the lines of an interface left in Turkish);
    and a letter the target's language does not write decides a sentence whatever lingua names it (lingua calls
    Ukrainian Russian with a confidence of one: a sentence with і, ї, є, ґ was not asked for in Russian)"""
    sents = sentences(text)
    body = QUOTED.sub(" ", prose(text))
    alien = CYRILLIC_ALPHABET.get(tgt)
    off = sum(len(LETTER.findall(s)) for s, c, v in sents if (v >= SURE and c not in keep)
              or (alien and sum(1 for ch in CYRILLIC.findall(s.casefold()) if ch not in alien) >= 2))
    total = sum(len(LETTER.findall(s)) for s, _, _ in sents)
    if not any(v >= SURE and c in keep for _, c, v in sents) and len(LETTER.findall(body)) >= 8:
        whole = detector().compute_language_confidence_values(body)[0]
        if whole.value >= WHOLE_SURE and whole.language.iso_code_639_1.name.lower() not in keep:
            return len(LETTER.findall(body)), len(LETTER.findall(body))
    return off, total


WHOLE_SURE = 0.95    # what the answer as a whole needs to be held to a language, where no sentence is told surely
CYRILLIC = re.compile("[\u0400-\u052f]")
CYRILLIC_ALPHABET = {"ru": "абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "uk": "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"}     # Cyrillic alphabets: flags Russian-only (ёъыэ) in uk and Ukrainian-only (ґєїі) in ru


def foreign_where(text, tgt, user="", allow=None):
    own = set(SCRIPT_OF.get(tgt, {"latin"}))
    if allow:
        own |= set(SCRIPT_OF.get(allow, {"latin"}))
    t = PAREN_GLOSS.sub(" ", QUOTE.sub(" ", prose(text)))
    user_s = user or ""
    out = []
    covered = set()
    for k, rx in RUN.items():
        if k == "latin" or k in own:
            continue
        for m in rx.finditer(t):
            if m.group(0) not in user_s:
                out.append(m.group(0))
                covered.update(range(m.start(), m.end()))
    # Also catch 1-char foreign script splices (both word-internal `サー가` and space/punct-separated `한국어 的 테스트`)
    for k, rx in SINGLE_CHAR.items():
        if k in own:
            continue
        for m in rx.finditer(t):
            i = m.start()
            if i in covered:
                continue
            ch = m.group(0)
            if ch in user_s:
                continue
            out.append(ch)
            covered.add(i)
    # Catch Simplified-Chinese-only Hanzi inside Japanese targets (unless Chinese is explicitly allowed)
    if tgt == "ja" and allow != "zh":
        simp = _load_zh_simp_only()
        if simp:
            for ch in t:
                if ch in simp and ch not in user_s:
                    out.append(ch)
    return out


def foreign_runs(text, tgt, user="", allow=None):
    return sum(len(r) for r in foreign_where(text, tgt, user, allow=allow))
