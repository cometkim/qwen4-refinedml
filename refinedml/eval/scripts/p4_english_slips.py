"""p4_english_slips.py TAG[,TAG ...] - English left in answers that are not to be in English, what the measure of the
other scripts' letters does not see (a language not written in Latin script keeps its Latin letters: names, brands,
code).  Over the held-out tasks (seed 0) whose target is written in a script other than Latin (ko, ja, zh, th, ar, hi,
ru), the prose tasks alone (the everyday, explanation, plan, writing and long-form requests, the translations, the
instruction-bound translations and the long documents; code and mathematics have English names of their own), and over
the turns of the conversations whose target is such a language:
  a word      lowercase Latin letters, four or more, outside code, mathematics and addresses, that the user's message
              does not have (a name, a line of the source quoted is its own)
  a function word   one of the English words that carry a sentence (that, also, actually, there, with, this, ...):
              an English phrase begun in the middle of the answer, not a term kept in English
  a mixed word      in a language whose words are set off by spaces (ko, ar, hi, ru): a word with Latin letters and
              letters of its own script together (epidemий, هيدروكarbonية): the script changed inside a word
  a stray tag       "</think>" inside an answer: the reasoning's end written out in the answer
A line a tag: the answers with a word / with a function word / with a mixed word / with a stray tag, of how many;
then the languages one by one, and the words most often"""
import collections
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join("scripts"))
from p4_eval import answer_of, user_text  # noqa: E402
from p4_lang import CODE, MATH, URL  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402

NOT_LATIN = ("ko", "ja", "zh", "th", "ar", "hi", "ru")
SPACED = {"ko": "\uac00-\ud7af", "ar": "\u0621-\u064a\u0671-\u06d3", "hi": "\u0900-\u097f", "ru": "\u0400-\u052f"}
PROSE = ("general", "trans", "instr", "ldoc")
WORD = re.compile(r"[A-Za-z\u00c0-\u024f]{4,}")
TAG = re.compile(r"<[^<>\n]{1,60}>")
FUNCTION = {"that", "also", "actually", "there", "with", "this", "the", "and", "for", "you", "your", "have", "been", "were", "which", "would", "could",
            "should", "about", "because", "very", "really", "then", "than", "when", "where", "their", "these", "those", "other", "more", "most", "some",
            "only", "just", "like", "into", "them", "they", "what", "will", "here", "such", "both", "each", "while", "after", "before", "under", "over"}


def bare(text):
    return TAG.sub(" ", MATH.sub(" ", URL.sub(" ", CODE.sub(" ", text or ""))))


def words_of(text, user):
    return {w.lower() for w in WORD.findall(bare(text)) if w.islower()} - user


PARTICLES_KO = {"은", "는", "이", "가", "의", "을", "를", "에", "로", "와", "과", "도", "만", "으로", "에서", "부터", "까지",
                "마다", "조차", "마저", "이나", "대로", "뿐", "라는", "에게", "처럼", "보다", "밖에", "이라"}


def mixed_words(text, tgt):
    """a word with Latin letters and letters of the target's script together, the way a language writes set aside:
    in Korean a particle on an English word (LLM이, LLM마다), in Arabic its one-letter words before one (وNADPH),
    HTML/UI tags (<color=red>), Arabic punctuation (،/؟), and hyphenated technical compounds (HTTP-сервера)."""
    own = re.compile("[" + SPACED[tgt] + "]+")
    out = []
    for raw_tok in re.findall(r"[^\s{}()\"'“”«»*/·|]+", bare(text)):
        if raw_tok.startswith("#"):
            continue
        for tok in re.split(r"[-–—]+", raw_tok):
            if not tok:
                continue
            parts = own.findall(tok)
            if not parts or not re.search("[A-Za-z]{2,}", tok):
                continue
            if tgt == "ko" and all(p in PARTICLES_KO for p in parts):
                continue
            if tgt == "ar" and all(p in ("و", "ب", "ل", "ال") for p in parts):
                continue
            out.append(tok)
    return out


def main():
    tags = sys.argv[1].split(",")
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    first = {}
    for r in jsonl(os.path.join(P4, "runs.jsonl")):
        if r.get("ok"):
            first.setdefault((r["tag"], r["id"]), r)
    print("answers not to be in English (held-out tasks, seed 0): with an English word / an English function word / a mixed word / a stray </think>, of how many")
    for tag in tags:
        n = collections.Counter()
        hit = collections.Counter()
        seen = collections.Counter()
        by = collections.defaultdict(collections.Counter)
        for (t, i), d in sorted(first.items()):
            if t != tag or i not in tasks:
                continue
            task = tasks[i]
            k = task["kind"]
            if k == "multi":
                pieces = [(x["answer"], task["turn_meta"][j].get("tgt") if j < len(task.get("turn_meta") or []) else task["tgt"])
                          for j, x in enumerate(y for y in d["turns"] if y["role"] == "assistant")]
            elif k in PROSE and not (k == "general" and task.get("case") == "coding"):
                pieces = [(answer_of(d)[0], task["tgt"])]
            else:
                continue
            for text, tgt in pieces:
                if tgt not in NOT_LATIN or not (text or "").strip():
                    continue
                ws = words_of(text, {w.lower() for w in WORD.findall(user_text(d))})
                fw = ws & FUNCTION
                mx = mixed_words(text, tgt) if tgt in SPACED else []
                tag_ = "</think>" in text
                n[tgt] += 1
                n["all"] += 1
                for key, yes in (("word", ws), ("function", fw), ("mixed", mx), ("tag", tag_)):
                    if yes:
                        hit[key] += 1
                        by[key][tgt] += 1
                        if key in ("function", "mixed"):
                            seen[key == "mixed" and "mixed: %s" % yes[0] or "function: %s" % sorted(fw)[0]] += 1
                seen.update(ws)
        if not n["all"]:
            print("  %-16s no runs" % tag)
            continue
        print("  %-16s %d of %d (%.1f %%)  function %d  mixed %d  stray tag %d      n %d" % (
            tag, hit["word"], n["all"], 100.0 * hit["word"] / n["all"], hit["function"], hit["mixed"], hit["tag"], n["all"]))
        print("      by language: " + "  ".join("%s %d/%d" % (l, by["word"][l], n[l]) for l in sorted(n) if l != "all"))
        print("      the words most often: " + ", ".join("%s (%d)" % (w, c) for w, c in seen.most_common(24) if ": " not in w))
        print("      the function words and the mixed words: " + ", ".join(w for w, c in seen.most_common(400) if ": " in w)[:900])


if __name__ == "__main__":
    main()
