"""p4_review.py --tag TAG [--workers 4] [--kinds trans,instr,...] [--limit N] [--tasks FILE] [--drafts FILE] [--out FILE]

The teacher's review of the student's drafts (pilot/p4/drafts of the tag) against the training tasks, in two steps:
  the answer   kept as it is wherever it is acceptable, corrected where something is wrong or against the request
               (a school problem only stands when the corrected answer ends in the right number); a batch gets a list
               of edits by string, applied to the model's JSON (the file it wrote with the Write tool included); and every
               place changed is named: the model's words quoted, the kind of fault, the words put right (the issues)
  the thought  the student's own reasoning where it is short enough, English only and no loop; else the teacher's
               condensation of it, as the assistant's own thinking before answering (a reviewer's voice is refused)
-> pilot/p4/reviews.jsonl, a line a task: {"id", "tag", "think", "answer", "fresh", "changed",
   "issues" (what the teacher named in the model's text, a place she changed: [{"quote", "kind", "at", "fix", "why"}] - the
   quote stands in the model's answer at "at" [from, to] of its spacing-collapsed text; the kinds: script, language, word,
   grammar, meaning, style, form), "dropped" (the issues left out, and why),
   "edits" (batch), "turns" (multi), "think_from": "own" | "teacher", "ok", "why"}"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import chrf  # noqa: E402
from p4_lib import NAME, P4, ask_json, boxed_ok, clip, deloop, foreign, jsonl, log, non_english_in_think, poolmap, repeated, script_ok, teacher  # noqa: E402

MEANING = {"translate": "a translation of the text into {tgt}", "translate-same": "a translation of the same text into {tgt}",
           "register": "the last translation redone in the other register, in {tgt}", "explain": "an explanation, written in the language of the request",
           "fix-name": "the {tgt} translation with the name put right", "summarize": "a summary in two sentences, in the language of the request",
           "translate-third": "a translation of the original text into {tgt}",
           "transliterate": "how the names are read, the request's language with the names in {tgt} script",
           "answer-question": "an answer about the text, written in the language of the request"}
INSTRUCTION = {
    "literal": "a translation word for word, as close to the original as the grammar allows", "free": "a free translation that keeps the sense, not the words",
    "names-original": "names and places written by their original pronunciation", "names-conv": "names and places in their conventional renderings",
    "polite": "the polite, formal register", "casual": "the casual register of close friends", "soundfx": "every sound effect as an onomatopoeia of the target language",
    "speaker-old": "the words and tone of an old fisherman narrating", "speaker-teen": "the words and tone of a teenager narrating",
    "glossary": "exactly the renderings the request gives", "keep-english": "English brand and product names kept in Latin letters",
    "note": "the translation followed by a short note (two or three sentences) in the language of the request",
    "summarize": "no translation: the content in two sentences"}
REVIEWER = re.compile(r"\b(the model|model'?s|the original answer|the previous answer|the assistant'?s (?:answer|response|translation)|the reference|"
                      r"I will (?:replace|remove|correct|fix)|I (?:replaced|removed|corrected|fixed)|needs? to be (?:replaced|corrected|removed)|"
                      r"the (?:model'?s |original |previous )?(?:answer|translation|response) (?:contains|contained|had|has|is written|was written|includes)|"
                      r"no changes|as requested I)\b", re.I)

# what the teacher names in the model's text (the review's JSON), a kind a fault:
KINDS = ("script", "language", "word", "grammar", "meaning", "style", "form", "other")
KIND_ALIASES = {"mistranslation": "meaning", "omission": "meaning", "addition": "meaning", "error": "meaning", "fact": "meaning", "factual": "meaning",
                "register": "style", "tone": "style", "naturalness": "style", "phrasing": "style", "awkward": "style", "idiom": "word", "name": "word",
                "naming": "word", "terminology": "word", "term": "word", "typo": "grammar", "spelling": "grammar", "punctuation": "grammar",
                "preamble": "form", "title": "form", "heading": "form", "note": "form", "repetition": "form", "loop": "form", "broken": "form",
                "format": "form", "instruction": "form", "layout": "form", "letters": "script", "character": "script", "characters": "script"}
SEVERITY = ('"severity" - "major" where a reader of the language stumbles or is misled (a wrong fact, a wrong word, a word of another language '
            'or script, something the request asked for and did not get), "minor" for a small blemish, "preference" where the text was correct '
            'and natural as it stood and you only put it another way - not a fault')
SEVERITIES = ("major", "minor", "preference")
ISSUES = ('"issues": one for every place you changed the model\'s text. In each: "quote" - the model\'s words there, copied character for '
          'character and as short as the fault (a word, a few words); "kind" - script (letters of another script in a word: Chinese characters in '
          'Korean, Latin letters inside an Arabic word), language (a word or a phrase of another language in the right script: an English word left in a '
          'Korean sentence), word (a wrong or unidiomatic word, a name written or read wrongly), grammar, meaning (a mistranslation, an error, something '
          'left out or added), style (a tone or register against the request, a phrasing a reader of the language finds unnatural), form (a preamble, a '
          'title or a note not asked for, a passage that repeats itself or breaks off); ' + SEVERITY + '; "fix" - your words there; "why" - a few words.')
ISSUE_JSON = '{"quote": "...", "kind": "...", "severity": "...", "fix": "...", "why": "..."}'


def norm(text):
    return " ".join((text or "").split())


def parse_issues(items, draft):
    """the teacher's issues as the lines and the measures take them - (the issues, how many were left out and why): a
    kind among KINDS, a quote that stands in the model's answer (spacing and case apart; a long one by its first forty
    letters) and so where it is, the teacher's fix and why"""
    flat, low = norm(draft), norm(draft).lower()
    out, dropped, at = [], collections.Counter(), 0
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            dropped["not an object"] += 1
            continue
        kind = str(it.get("kind") or "").strip().lower()
        if kind not in KINDS:
            kind = KIND_ALIASES.get(kind) or KIND_ALIASES.get(kind.split()[0] if kind.split() else "", "") or ("other" if kind else "")
        quote = norm(as_text(it.get("quote")))[:400]
        where = None
        if quote:
            for q in (quote, quote[:40]) if len(quote) > 40 else (quote,):
                for hay, needle in ((flat, q), (low, q.lower())):
                    k = hay.find(needle, at)
                    if k < 0:
                        k = hay.find(needle)
                    if k >= 0:
                        where, quote, at = [k, k + len(q)], q if hay is flat else flat[k:k + len(q)], k + len(q)
                        break
                if where:
                    break
        if quote and not where:
            dropped["quote not in the answer"] += 1
            continue
        sev = str(it.get("severity") or "").strip().lower()[:10]
        out.append({"quote": quote, "kind": kind, "at": where, "fix": norm(as_text(it.get("fix")))[:300], "why": norm(as_text(it.get("why")))[:200],
                    "severity": sev if sev in SEVERITIES else ""})
    return out, dict(dropped)


def issues_of(out, draft, content):
    """the teacher's issues out of her JSON, asked once more where quotes were not found in the model's text"""
    issues, dropped = parse_issues(out.get("issues"), draft)
    lost = [norm(as_text(it.get("quote")))[:120] for it in out.get("issues") or [] if isinstance(it, dict)]
    if dropped.get("quote not in the answer") and isinstance(out.get("issues"), list):
        again = ask_json(content[:content.rfind("Return JSON only")] +
                         "The model's text again, with the quotes that were not found in it character for character: %s\n"
                         "Copy each from the model's text exactly as it stands (spacing apart), or leave it out. Give the list of the issues and nothing else.\n"
                         "Return JSON only: {\"issues\": [...]}" % json.dumps(lost[:30], ensure_ascii=False) + "\n\n" + block("the model's text", clip(draft, 20000, 8000)), max_tokens=4000)
        if isinstance(again, dict):
            more, _ = parse_issues(again.get("issues"), draft)
            if len(more) > len(issues):
                return more, {"found on the second ask": len(more) - len(issues)}
    return issues, dropped


def block(name, text):
    return "<%s>\n%s\n</%s>\n" % (name, (text or "").strip(), name)


def as_text(x):
    """a text the teacher gave as a string, or as an object with the text in it, or as a list of lines"""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        for k in ("answer", "translation", "text", "content", "think", "reasoning", "dest"):
            if isinstance(x.get(k), str):
                return x[k]
        vals = [v for v in x.values() if isinstance(v, str)]
        return vals[0] if len(vals) == 1 else json.dumps(x, ensure_ascii=False)
    if isinstance(x, list):
        return "\n".join(str(v) for v in x)
    return "" if x is None else str(x)


def own_think_ok(think, limit):
    return bool(think.strip()) and not repeated(think) and non_english_in_think(think) <= 3 and len(think.split()) <= limit * 1.3


def condense(request, reasoning, limit):
    """the student's reasoning in at most `limit` words, as the assistant's own thinking before answering"""
    content = (
        "Below is a request a user made, and the reasoning an assistant wrote in its head, in English, before answering it.\n"
        "Rewrite the reasoning in at most %d words, in English only, in the first person: the assistant's thinking before it answers. "
        "Keep its points and their order: what the request wants, the facts of the text or the problem that matter, the steps, the "
        "choices of wording or of names. Cut what is repeated, useless or wrong. It is a plan, not the answer: it does not contain the "
        "answer beyond what the thinking needs. It never speaks of a model, an answer that was given, an error or a correction, and "
        "nothing of a preamble, a title or notes unless the request asks for them. A word "
        "of the user's text may stay in its language inside quotation marks.\n\n%s%s\n"
        "Return JSON only: {\"think\": \"...\"}" % (limit, block("request", clip(request, 6000, 1000)), block("reasoning", clip(deloop(reasoning), 9000, 2500))))
    plain = content[:content.rfind("Return JSON only")] + "Return the rewritten reasoning as plain text, nothing else: no title, no quotes, no commentary."
    for i in range(4):                         # JSON first; when that comes back empty, the same asked as plain text
        if i % 2 == 0:
            out = ask_json(content)
            think = as_text(out.get("think") if isinstance(out, dict) else out).strip() if out is not None else ""
        else:
            think = teacher(plain, max_tokens=4000).strip().strip('"').strip()
        words = think.split()
        if len(words) > limit:
            think = " ".join(words[:limit])      # cut at the limit, the last word closed
        if think and not repeated(think) and non_english_in_think(think) <= 3 and not REVIEWER.search(think):
            return think
    return None


def think_for(d, t, limit, request):
    """the training thought: the student's own, or the teacher's condensation of it (think_from says which); (None, why)"""
    own = deloop(d.get("think") or "").strip()
    if own_think_ok(own, limit):
        return own, "own"
    got = condense(request, d.get("think") or "", limit)
    return (got, "teacher") if got else (None, "the reasoning could not be condensed")


def json_in(text):
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", t, re.S)
    for cand in ([m.group(1)] if m else []) + [t[t.find("["): t.rfind("]") + 1] if "[" in t else t[t.find("{"): t.rfind("}") + 1]]:
        try:
            return json.loads(cand)
        except (ValueError, TypeError):
            continue
    return None


def dests_of(obj, fmt):
    if obj is None:
        return None
    if fmt == "A":
        return [x.get("dest") if isinstance(x, dict) else None for x in obj] if isinstance(obj, list) else None
    if fmt == "B":
        return list(obj.values()) if isinstance(obj, dict) else None
    return list(obj) if isinstance(obj, list) else None


def reviewed(out, draft_answer, content):
    """the teacher's review of an answer as the records keep it: the corrected answer, whether it was written anew, the
    issues she named in the model's text (issues_of), how many - None when her JSON never parsed"""
    if not isinstance(out, dict):
        return None
    issues, dropped = issues_of(out, draft_answer, content)
    return {"answer": as_text(out.get("answer")).strip(), "fresh": bool(out.get("fresh")), "issues": issues, "dropped": dropped,
            "changed": len(issues) if "issues" in out else len(out.get("changed") or [])}


def answer_review(t, d):
    """the teacher's corrected answer of a single-turn task (None when it never parses)"""
    k = t["kind"]
    if k in ("trans", "instr", "ldoc"):
        note = " The reference is a plain translation of the source: a help for the meaning, not the form the request asks for." if k == "instr" else ""
        inst = (" The request's instruction, which the answer must follow: %s." % INSTRUCTION.get(t["case"], "")) if k == "instr" else ""
        terms_note = ""
        if (t.get("ref") or {}).get("terms"):
            pairs = ", ".join(f"{s} -> {tgt}" for s, tgt in t["ref"]["terms"])
            terms_note = f" Pay special attention to accurate phonetic transliteration of loanwords and proper names (standard renderings: {pairs}); fix any phonetic misreadings."
        content = (
            "You review another model's translation. Below: the request, the source text (%s), a reference translation made independently (%s), "
            "and the model's translation.%s%s%s\n\n"
            "Keep the model's translation wherever it is acceptable: its sentence structure and its words. Change only what is wrong or goes "
            "against the request: a letter or a word of the wrong language or script (Chinese characters inside Korean, an English word left "
            "as it is, ...), a mistranslation, an omission, an addition, a name read wrongly, a register or a tone that goes against the "
            "request, an instruction not followed.\n"
            "The reference shows the meaning; where the model's version is as good, keep the model's.\n"
            "Unless the request asks for a note, an explanation or a summary, the answer is the translation alone: take out any preamble, "
            "title, heading, glossary or note around it.\n"
            "If the translation cannot be repaired (wrong language, empty, broken off), write the meaning of the reference in a natural %s, in "
            "the form the request asks for, and set \"fresh\": true.\n\n%s%s%s%s\n"
            "Return JSON only: {\"answer\": \"...\", \"fresh\": false, \"issues\": [%s]}\n%s" % (
                NAME[t["src"]], NAME[t["tgt"]], note, inst, terms_note, NAME[t["tgt"]], block("request", t["turns"][0]["content"].split("\n\n")[0]),
                block("source", t["turns"][0]["content"].split("\n\n", 1)[1] if "\n\n" in t["turns"][0]["content"] else ""),
                block("reference", t["ref"]["answer"]), block("translation", d["answer"]), ISSUE_JSON, ISSUES))
    else:
        kind = t["case"]
        check = ""
        if kind == "math":
            check = " The problem's correct final answer is %s: the corrected answer must end with it." % t["ref"]["gold"]
        elif kind == "logic":
            check = " The correct final answer is \"%s\": the corrected answer must end with it." % t["ref"]["answer"]
        elif kind == "hmath":
            check = (" The correct final answer is %s: the corrected answer must end with the final answer inside " + chr(92) + "boxed{}.") % t["ref"]["answer"]
        elif kind == "hcode":
            check = " The code must do exactly what the statement asks; correct it where it does not, and the words around it where they are wrong."
        elif kind == "coding":
            check = " The code stays as it is unless it is wrong; the words around it are what you correct."
        if (t.get("ref") or {}).get("terms"):
            pairs = ", ".join(f"{s} -> {tgt}" for s, tgt in t["ref"]["terms"])
            check += f" Pay special attention to accurate phonetic transliteration of loanwords and proper names (standard renderings: {pairs}); fix any misread transliterations."
        content = (
            "You review another model's answer to a user. The user wrote in %s: the answer must be entirely in %s (code, identifiers, product "
            "names and quotations excepted).%s\n\n"
            "Keep the model's answer wherever it is acceptable: its structure, its examples, its wording. Change only: letters or words of "
            "another language mixed in, grammar and word errors, factual, logical or calculation errors, a result that does not match, a "
            "passage that repeats itself or breaks off.\n"
            "If the answer cannot be repaired (wrong language, empty, broken off), write a good answer yourself in %s and set \"fresh\": true.\n\n"
            "%s%s\n"
            "Return JSON only: {\"answer\": \"...\", \"fresh\": false, \"issues\": [%s]}\n%s" % (
                NAME[t["tgt"]], NAME[t["tgt"]], check, NAME[t["tgt"]], block("request", t["turns"][0]["content"]),
                block("answer", clip(d["answer"], 12000, 4000)), ISSUE_JSON, ISSUES))
    return reviewed(ask_json(content, max_tokens=8000), d["answer"], content)


QUOTED = re.compile(r'"[^"\n]{1,200}"|“[^”\n]{1,200}”|‘[^’\n]{1,200}’|`[^`\n]{1,400}`|「[^」\n]{1,200}」|『[^』\n]{1,200}』|\'[^\'\n]{1,60}\'')


def quoted_out(text):
    """the text with what is in quotation marks or code out: a word of the source quoted in a translation is no mixing"""
    return QUOTED.sub(" ", text)


def check_answer(t, draft_answer, res):
    """the corrected answer as the training line takes it, or None"""
    if not res or not res["answer"] or len(res["answer"]) > 40000:
        return None
    if not t.get("lenient") and foreign(quoted_out(res["answer"]), t["tgt"]) > 0 or not script_ok(res["answer"], t["tgt"]):
        return None                                   # lenient: a turn about pronunciation or a word shows the original script
    if t["kind"] == "hmath" and t["ref"].get("answer") and not boxed_ok(res["answer"], t["ref"]["answer"]):
        return None
    if t["kind"] == "math" and t["ref"].get("gold"):
        last = re.findall(r"-?\d[\d,]*\.?\d*", res["answer"].replace(",", ""))
        try:
            if not last or abs(float(last[-1]) - float(t["ref"]["gold"])) > 1e-6:
                return None
        except ValueError:
            return None
    res["kept"] = round(chrf(res["answer"], draft_answer), 1)
    return res


def accepted(t, draft_answer, ask, tries=3):
    """a corrected answer that stands, and that is still the model's own unless it was written anew: one that keeps too
    little of the draft without saying it is fresh (a report about the answer, a paraphrase) is asked for again"""
    floor = 12 if t.get("kind") == "multi" else 25          # a turn of a conversation is reworded more freely than a translation
    best = None
    for _ in range(tries):
        one = check_answer(t, draft_answer, ask())
        if one and (one["fresh"] or one["kept"] >= floor):
            return one
        best = one or best
    return best if best and best["kept"] >= floor else None


def review_batch(t, d):
    """the edits of the strings, in the file the model wrote or in its answer"""
    call = next((c for x in d["turns"] if x["role"] == "assistant" for c in x.get("tool_calls") or []), None)
    text = call["arguments"].get("content", "") if call else d["answer"]
    dests = dests_of(json_in(text), t["ref"]["format"])
    ref = t["ref"]["items"]
    if dests is None or len(dests) != len(ref):
        return None, "the model's JSON is not the format (%d strings wanted)" % len(ref)
    lines = ["%d. %s: %s\n   MODEL: %s\n   REFERENCE: %s" % (i + 1, NAME[t["src"]], it["src"], "" if not dests[i] else dests[i], it["dest"])
             for i, it in enumerate(ref)]
    content = (
        "You review another model's translation of a batch of strings. Below: the request (%s), then every string with the model's "
        "translation and a reference translation made independently.\n\n"
        "Keep the model's translations wherever they are acceptable. Give an edit only where something is wrong: a wrong language or "
        "script, a mistranslation, a placeholder, tag, id or key changed, a string left out or left untranslated, a register or a naming "
        "rule of the request not followed. A string left out gets its translation. Where the model's version is as good as the reference, "
        "keep it.\n\n%s\n\n%s\n"
        "Return JSON only: {\"edits\": [{\"i\": the string's number, \"dest\": \"...\", \"why\": \"...\"}]}" % (
            NAME[t["req"]], block("request", t["turns"][0]["content"].split("\n\n")[0]), "\n".join(lines[:200])))
    out = ask_json(content, max_tokens=8000)
    if not isinstance(out, dict) or not isinstance(out.get("edits"), list):
        return None, "the review did not parse"
    edits = {}
    for e in out["edits"]:
        try:
            i, dest = int(e["i"]) - 1, as_text(e.get("dest")).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < len(ref) and dest and foreign(dest, t["tgt"]) == 0:
            edits[i] = dest
    return edits, None


def review_turn(t, u, a, before, m):
    """one assistant turn of a conversation: the corrected answer"""
    content = (
        "You review one answer of another model in a conversation. The user writes in a different language from turn to turn; this "
        "request wants %s. The answer must be entirely in that language (code, identifiers and quotations excepted).\n\n"
        "Keep the model's answer wherever it is acceptable: its structure and its words. Change only: a wrong language or script, "
        "letters or words of another language mixed in, errors, an instruction not followed, a passage that repeats or breaks off.\n"
        "%s"
        "If the answer cannot be repaired (wrong language, empty, broken off), write a good answer yourself in the language the "
        "request asks for and set \"fresh\": true.\n\n%s%s%s\n"
        "Return JSON only: {\"answer\": \"...\", \"fresh\": false, \"issues\": [%s]}\n%s" % (
            MEANING.get(m["intent"], "an answer") % {"tgt": NAME[m["tgt"]]},
            "Where the request is for a translation, the answer is the translation alone: take out any preamble, title or note, unless "
            "the request asks for them.\n" if m["intent"] in ("translate", "translate-same", "translate-third", "register", "fix-name") else "",
            block("the conversation before", before), block("this request", u["content"]), block("answer", clip(a["answer"], 9000, 3000)), ISSUE_JSON, ISSUES))
    return reviewed(ask_json(content, max_tokens=8000), a["answer"], content)


def review(task, draft):
    kind = task["kind"]
    a0 = next((x for x in draft["turns"] if x["role"] == "assistant"), {})
    d = dict(draft, think=a0.get("think") or "", answer=a0.get("answer") or "")
    rec = {"id": task["id"], "ok": False}
    try:
        if kind == "batch":
            edits, why = review_batch(task, d)
            if edits is None:
                rec["why"] = why
                return rec
            think, src = think_for(d, task, task["limit_words"], task["turns"][0]["content"])
            if not think:
                rec["why"] = src
                return rec
            rec.update(ok=True, think=think, think_from=src, edits=sorted(edits.items()), changed=len(edits))
            return rec
        if kind == "multi":
            users = [x for x in draft["turns"] if x["role"] == "user"]
            assistants = [x for x in draft["turns"] if x["role"] == "assistant"]
            if len(users) != len(task["turns"]) or len(assistants) != len(users):
                rec["why"] = "the run does not have every turn"
                return rec
            turns, before = [], ""
            for k, (u, a) in enumerate(zip(users, assistants)):
                m = task["turn_meta"][k]
                one = accepted({"kind": "multi", "tgt": m["tgt"], "ref": {},
                                "lenient": m["intent"] in ("transliterate", "explain", "answer-question")},
                               a["answer"], lambda: review_turn(task, u, a, before, m))
                think, src = think_for(a, task, m["limit_words"], u["content"])
                if one is None or not think:
                    rec["why"] = "turn %d: %s" % (k + 1, "the review failed the checks" if one is None else src)
                    return rec
                turns.append(dict(one, think=think, think_from=src))
                before += "USER: %s\nASSISTANT: %s\n\n" % (u["content"].strip()[:700], clip(one["answer"], 1200, 300))
            rec.update(ok=True, turns=turns)
            return rec
        if draft["effort"] == "off":                       # no thought is learned: the answer only
            one = accepted(task, d["answer"], lambda: answer_review(task, d))
            if one is None:
                rec["why"] = "the review did not parse or failed the checks"
                return rec
            rec.update(one, ok=True, think="", think_from="none")
            return rec
        one = accepted(task, d["answer"], lambda: answer_review(task, d))
        if one is None:
            rec["why"] = "the review did not parse or failed the checks"
            return rec
        think, src = think_for(d, task, task["limit_words"], task["turns"][0]["content"])
        if not think:
            rec["why"] = src
            return rec
        rec.update(one, ok=True, think=think, think_from=src)
        return rec
    except Exception as e:  # noqa: BLE001 - left out, asked again next run
        rec["why"] = "stopped on %r" % (e,)
        return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="stock")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kinds", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--drafts", default=os.path.join(P4, "drafts.jsonl"))
    ap.add_argument("--tasks", default=os.path.join(P4, "tasks_train.jsonl"))
    ap.add_argument("--out", default=os.path.join(P4, "reviews.jsonl"))
    a = ap.parse_args()
    tasks = {r["id"]: r for r in jsonl(a.tasks) if r["kind"] != "anchor"}

    def asked(x):
        return [y["content"] for y in x["turns"] if y["role"] == "user"]

    # a draft made of an earlier form of its task (the task changed since) is not reviewed
    drafts = {r["id"]: r for r in jsonl(a.drafts) if r.get("tag") == a.tag and r.get("ok") and r["id"] in tasks and asked(r) == asked(tasks[r["id"]])}
    done = {r["id"] for r in jsonl(a.out) if r.get("tag") == a.tag and r.get("ok")}
    kinds = [k for k in a.kinds.split(",") if k]
    todo = [tasks[i] for i in tasks if i in drafts and i not in done and (not kinds or tasks[i]["kind"] in kinds)]
    if a.limit:
        todo = todo[: a.limit]
    log("review: %d drafts to review" % len(todo))
    n = [0]
    for rec in poolmap(lambda t: review(t, drafts[t["id"]]), todo, a.workers):
        if rec:
            rec["tag"] = a.tag
            jsonl(a.out, [rec])
            n[0] += 1
            if n[0] % 50 == 0:
                log("  %d/%d" % (n[0], len(todo)))
    rows = [r for r in jsonl(a.out) if r.get("tag") == a.tag]
    log("review: %d of %d stand (%s)" % (sum(bool(r.get("ok")) for r in rows), len(rows),
                                       dict(collections.Counter(str(r.get("why") or "ok")[:60] for r in rows).most_common(5))))


if __name__ == "__main__":
    main()
