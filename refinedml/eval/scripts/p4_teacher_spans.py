"""p4_teacher_spans.py TAG[,TAG ...] [--workers 6] [--limit N] [--only-flagged] - the teacher's judgment of the answers a
variant gave to the held-out tasks, without rewriting them: the places that are wrong or unnatural for a reader of the
answer's language, each quoted from the answer, with its kind and the words that should stand there.  What a measure by
letters cannot see (an English word in a Korean sentence, a wrong word, a phrasing), and what it sees without knowing
whether it is a fault (a Hanja gloss in brackets, a name): the letter detector's candidates go in as hints, and the
teacher says of each whether it is a fault or legitimate.  The prose answers alone: the translations, the instruction-
bound translations, the long documents, the requests that are not code, and the turns of the conversations.  The teacher
must be up (Basalt).  -> pilot/p4/spans.jsonl, a line an answer: {"tag", "id", "turn", "req", "tgt", "language", "issues",
"legit", "hints", "dropped", "ok"}; asked for again, what is there stays.
  --only-flagged: the answers the letter detector flagged alone (how many of its candidates stand)"""
import argparse
import collections
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join("scripts"))
from p4_english_slips import NOT_LATIN, SPACED, WORD, mixed_words, words_of  # noqa: E402
from p4_eval import answer_of  # noqa: E402
from p4_lang import foreign_where  # noqa: E402
from p4_lib import NAME as PILOT_NAME, P4, ask_json, clip, jsonl, log, poolmap  # noqa: E402
from p4_review import INSTRUCTION, ISSUE_JSON, MEANING, SEVERITY, block, norm, parse_issues  # noqa: E402

OUT = os.path.join(P4, "spans.jsonl")
OWN_OUT = os.path.join(P4, "spans-selftest.jsonl")
PROSE = ("trans", "instr", "ldoc", "general")
NAME = dict(PILOT_NAME, ko="Korean", ja="Japanese", zh="Chinese", th="Thai", ar="Arabic", hi="Hindi", ru="Russian", vi="Vietnamese", id="Indonesian", tr="Turkish", ms="Malay")
ISSUES = ('"issues": one for every fault. In each: "quote" - the answer\'s words there, copied character for character and as short as the fault (a word, '
          'a few words); "kind" - one of the kinds above; ' + SEVERITY + '; "fix" - the words that should stand there; "why" - a few words.')


def hints_of(answer, tgt, user):
    """the letter detector's candidates: the runs of other scripts' letters, the English words, the mixed words"""
    out = [r for r in foreign_where(answer, tgt, user) if len(r) >= 2]
    if tgt in NOT_LATIN:
        out += sorted(words_of(answer, {w.lower() for w in WORD.findall(user)}))
        if tgt in SPACED:                             # a language whose words are set off by spaces has mixed words to look for
            out += mixed_words(answer, tgt)
    seen, keep = set(), []
    for h in out:
        h = norm(h)[:80]
        if h and h.lower() not in seen:
            seen.add(h.lower())
            keep.append(h)
    return keep[:30]


def judge(req, tgt, answer, user, before="", intent=""):
    """the teacher's JSON on one answer: the language it is mainly in, the issues (where each stands in the answer), the
    legitimate candidates; quotes she gave that are not in the answer are asked for once more"""
    hints = hints_of(answer, tgt, user)
    head = content = (
        "You read an answer another model gave to a user. You do not rewrite it: you say what is wrong or unnatural in it.\n"
        "The user wrote in %s; the answer is to be entirely in %s (code, identifiers, product names and quotations excepted).%s\n\n"
        "Name every place where the answer is wrong or unnatural for a reader of %s:\n"
        "  script     letters of another script inside the text: Chinese characters in Korean (a Hanja gloss in brackets after a word counts only where "
        "such a gloss is unusual for that text), Latin letters inside an Arabic or Russian word\n"
        "  language   a word or a phrase in another language, written in the right script: an English word left in a Korean sentence, a Spanish word in a "
        "Portuguese one\n"
        "  word       a wrong or unidiomatic word, a name written or read wrongly\n"
        "  grammar    a grammar error\n"
        "  meaning    a factual error, a contradiction, something the request asks for that is left out\n"
        "  style      a tone or a register against the request, a phrasing a native reader would not write\n"
        "  form       a preamble, a title or a note the request did not ask for, a passage that repeats itself or breaks off\n"
        "Leave out: code, identifiers, product names, the user's own words quoted, names in their original script, a term the request asks to keep.\n"
        "Copy each quote character for character from the answer, as short as the fault (a word to a few words).\n%s"
        % (NAME.get(req, req), NAME.get(tgt, tgt), intent, NAME.get(tgt, tgt),
           ("\nA letter detector flagged these spans of the answer:\n%s\nFor each say whether it is a fault - then it is one of the issues, with its kind - "
            "or legitimate: a name, a term, a quotation, an identifier, the way such a text is written (then it is not among the issues). List the "
            "legitimate ones in \"legit\".\n" % "\n".join("- " + h for h in hints)) if hints else ""))
    shown = (block("the conversation before", before) if before else "") + block("the request", clip(user, 20000, 500)) + block("the answer", clip(answer, 40000, 200))
    out = ask_json(content + "Return JSON only: {\"language\": \"the language the answer is mainly in\", \"issues\": [%s], \"legit\": [\"a flagged span that is legitimate\"]}\n%s"
                   % (ISSUE_JSON, ISSUES) + shown, max_tokens=3500)
    if not isinstance(out, dict):
        return None
    issues, dropped = parse_issues(out.get("issues"), answer)
    if dropped.get("quote not in the answer"):
        again = ask_json(head + "These quotes were not found in the answer character for character:\n%s\nCopy each from the answer exactly as it stands "
                       "(spacing apart), or leave it out. Give the list of the issues again, the whole list, and nothing else.\n%s"
                       % ("\n".join("- " + norm(str(i.get("quote")))[:120] for i in out.get("issues") or [] if isinstance(i, dict)), shown)
                       + "Return JSON only: {\"issues\": [%s]}\n%s" % (ISSUE_JSON, ISSUES), max_tokens=2500)
        if isinstance(again, dict):
            more, _ = parse_issues(again.get("issues"), answer)
            if len(more) > len(issues):
                issues = more
    legit = [norm(x)[:80] for x in (out.get("legit") or []) if isinstance(x, str) and norm(x)]
    return {"language": str(out.get("language") or "")[:40], "issues": issues, "legit": legit[:40], "hints": hints, "dropped": dropped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="the most answers a tag, drawn at random")
    ap.add_argument("--only-flagged", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true", help="ask nothing: the table over what is judged (the teacher need not be up)")
    ap.add_argument("--selftest", type=int, help="with the tag \"selftest\": N of the teacher's own answers (lines she wrote anew: \"fresh\" on a training "
                                                 "line), judged as a variant's are - what she names in her own text is the floor of what she names in any "
                                                 "text; -> pilot/p4/spans-selftest.jsonl")
    a = ap.parse_args()
    tags = [t for t in a.tags.split(",") if t]
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    if a.selftest:                                      # the teacher's own answers, in place of a variant's (written for training tasks: there too)
        a.out = OWN_OUT if a.out == OUT else a.out
        tags = ["selftest"]
        for name in ("tasks_train.jsonl", "tasks-dlg.jsonl", "tasks-ldoc2.jsonl", "tasks-rft.jsonl"):
            if os.path.isfile(os.path.join(P4, name)):
                for r in jsonl(os.path.join(P4, name)):
                    tasks.setdefault(r["id"], r)
    first = {}
    for r in jsonl(os.path.join(P4, "runs.jsonl")):
        if r.get("ok") and r["tag"] in tags:
            first.setdefault((r["tag"], r["id"]), r)
    done = {(r["tag"], r["id"], r.get("turn")) for r in jsonl(a.out) if r.get("ok")} if os.path.isfile(a.out) else set()   # what did not parse is asked again

    def answers(t, d):
        """(the request's language, the answer's language, the request, the answer, the conversation before, the intent, the turn's number)"""
        k = t["kind"]
        if k == "multi":                             # the task's turns are the user's alone; the run's alternate user and assistant
            users = [x["content"] for x in t["turns"] if x["role"] == "user"]
            before = ""
            for j, x in enumerate(y for y in d["turns"] if y["role"] == "assistant"):
                m = t["turn_meta"][j] if j < len(t.get("turn_meta") or []) else {}
                req, tgt = m.get("req") or t.get("req"), m.get("tgt") or t.get("tgt")
                user = users[j] if j < len(users) else (d["turns"][2 * j].get("content") if 2 * j < len(d["turns"]) else "")
                yield req, tgt, user, x.get("answer") or "", before, m.get("intent", ""), j
                before += "USER: %s\nASSISTANT: %s\n\n" % (clip(user, 700, 100), clip(x.get("answer") or "", 500, 100))
        elif k in PROSE and not (k == "general" and t.get("case") == "coding"):
            yield t.get("req"), t["tgt"], t["turns"][0]["content"], answer_of(d)[0], "", "", None

    def own():
        """the teacher's own: an answer she wrote anew over a model's draft (a review record's "fresh": such answers are
        not kept as training lines, so they stand in the review records alone), by its task's request and language, a
        language after a language"""
        mine = {}
        for name in ("", "-dlg", "-ldoc2", "-rft"):
            path = os.path.join(P4, "reviews%s.jsonl" % name)
            if os.path.isfile(path):
                for r in jsonl(path):
                    if not (r.get("ok") and r.get("fresh") and r.get("answer")):
                        continue
                    base = next((r["id"][len(p):] for p in ("rft-", "dlg-", "oh-") if r["id"].startswith(p)), r["id"])
                    t = tasks.get(base) or tasks.get(r["id"])
                    if t and t["kind"] in PROSE and not t.get("tools"):
                        mine.setdefault(r["id"], (t.get("req"), t["tgt"], t["turns"][0]["content"], r["answer"], r["id"]))
        by = collections.defaultdict(list)
        for x in mine.values():
            by[x[1]].append(x)
        for v in by.values():
            random.Random(3).shuffle(v)
        out, langs = [], sorted(by)
        while len(out) < a.selftest and any(by[l] for l in langs):
            for l in langs:
                if by[l] and len(out) < a.selftest:
                    req, tgt, user, answer, i = by[l].pop()
                    out.append(("selftest", i, None, req, tgt, user, answer, "", ""))
        return out

    todo, texts = [], {}                            # texts: an answer and its user's message, by tag, task and turn (the verdicts below)
    for (tag, i), d in sorted(first.items()):
        if i not in tasks:
            continue
        for req, tgt, user, text, before, intent, turn in answers(tasks[i], d):
            texts[(tag, i, turn)] = (text, user)
            if (text or "").strip() and (tag, i, turn) not in done:
                todo.append((tag, i, turn, req, tgt, user, text, before, intent))
    for x in own() if a.selftest else []:
        if (x[0], x[1], x[2]) not in done:
            texts[(x[0], x[1], x[2])] = (x[6], x[5])
            todo.append(x)
    if a.only_flagged:
        todo = [x for x in todo if hints_of(x[6], x[4], x[5])]
    if a.summary:
        todo = []
    if a.limit:                                        # the same drawn answers for every tag, that the tags compare
        by = collections.defaultdict(list)
        for x in todo:
            by[x[0]].append(x)
        todo = [x for tag in by for x in random.Random(5).sample(by[tag], min(a.limit, len(by[tag])))]
    log("spans: %d answers to judge (%s)" % (len(todo), dict(collections.Counter(x[0] for x in todo))))

    def work(x):
        tag, i, turn, req, tgt, user, text, before, intent = x
        why = "the judgment did not parse"
        inst = " This request asks for %s." % (MEANING.get(intent, "an answer") % {"tgt": NAME.get(tgt, tgt)}) if intent else ""
        if not intent and i in tasks and tasks[i]["kind"] == "instr":
            inst = " The request's instruction, which the answer must follow: %s." % INSTRUCTION.get(tasks[i].get("case"), "")
        try:
            got = judge(req, tgt, text, user, before, inst)
        except Exception as e:  # noqa: BLE001 - left out, asked again next run
            got, why = None, repr(e)[:200]
        rec = {"tag": tag, "id": i, "turn": turn, "req": req, "tgt": tgt, "ok": got is not None}
        rec.update(got or {"why": why})
        return rec

    for rec in poolmap(work, todo, a.workers):
        if rec:
            jsonl(a.out, [rec])
    rows = [r for r in jsonl(a.out) if r["tag"] in tags and r.get("ok")]
    print("the teacher's judgment of the held-out answers, a tag a line: answers judged | with an issue, then by kind (an answer with one of the kind) | "
          "issues an answer | quotes not found | answers mainly in another language than the target's | answers with a fault (major or minor; an issue "
          "judged before the severity was asked counts), then the answers with an issue of each severity")
    for tag in tags:
        mine = [r for r in rows if r["tag"] == tag]
        if not mine:
            print("  %-16s no answer judged" % tag)
            continue
        n = len(mine)
        issues = [i for r in mine for i in r.get("issues") or []]
        hit = collections.Counter()
        for r in mine:
            for k in {i["kind"] for i in r.get("issues") or []}:
                hit[k] += 1
        lost = sum(r.get("dropped", {}).get("quote not in the answer", 0) for r in mine)
        # how heavy the issues are (severity, since the research feedback of 2026-12-08; answers judged before have none): an answer
        # with a major or a minor one has a fault, one with preferences alone has the teacher's taste and no fault
        heavy = collections.Counter()
        for r in mine:
            for s in {i.get("severity") or "unrated" for i in r.get("issues") or []}:
                heavy[s] += 1
        real = sum(1 for r in mine if any((i.get("severity") or "unrated") != "preference" for i in r.get("issues") or [])) if "unrated" not in heavy else sum(bool(r.get("issues")) for r in mine)
        # the teacher names the language in full, in small letters or by its code (it, fr, ar): any of these is the target's;
        # in a conversation the request's language is the answer's too (an explanation around a translation)
        def named(r, code):
            said, full = r["language"].strip().lower(), NAME.get(code, "").lower()
            return bool(said) and (said in (code, full) or full.startswith(said[:3]))
        other = sum(1 for r in mine if r.get("language") and not (named(r, r["tgt"]) or (r.get("req") and named(r, r["req"]))))
        print("  %-16s %4d | %4d (%5.1f %%): %s | %5.2f | %d | %d | a fault %d: %s" % (
            tag, n, sum(bool(r.get("issues")) for r in mine), 100.0 * sum(bool(r.get("issues")) for r in mine) / n,
            "  ".join("%s %d" % (k, hit[k]) for k in ("script", "language", "word", "grammar", "meaning", "style", "form", "other") if hit[k]),
            len(issues) / n, lost, other, real, ", ".join("%s %d" % kv for kv in sorted(heavy.items()))))

    def verdicts(mine):
        """the letter detector's candidates by kind (a run of other letters, an English word, a mixed word) and what the
        teacher made of each: a script or language fault, another fault, legitimate, not judged"""
        out = collections.Counter()
        for r in mine:
            text, user = texts.get((r["tag"], r["id"], r.get("turn")), ("", ""))
            tgt = r["tgt"]
            quotes = [(norm(i["quote"]).lower(), i["kind"]) for i in r.get("issues") or []]
            legit = [norm(x).lower() for x in r.get("legit") or []]
            cands = [("a run of other letters", w) for w in foreign_where(text, tgt, user) if len(w) >= 2]
            if tgt in NOT_LATIN:
                cands += [("an English word", w) for w in words_of(text, {w.lower() for w in WORD.findall(user)})]
                if tgt in SPACED:
                    cands += [("a mixed word", w) for w in mixed_words(text, tgt)]
            for kind, c in cands:
                c = norm(c)[:80].lower()
                hit_ = next((k for q, k in quotes if q and (c in q or q in c)), None)
                v = "a script or language fault" if hit_ in ("script", "language") else "another fault" if hit_ else \
                    "legitimate" if any(c in l or l in c for l in legit if l) else "not judged"
                out[(kind, v)] += 1
        return out

    if rows:
        print("the letter detector's candidates and the teacher's verdict on them, a tag a line: a run of other letters / an English word / a mixed word -> "
              "a script or language fault, another fault, legitimate, not judged")
        for tag in tags:
            v = verdicts([r for r in rows if r["tag"] == tag])
            if v:
                print("  %-16s %s" % (tag, "  |  ".join("%s: %s" % (kind, ", ".join("%s %d" % (w[1], n) for w, n in sorted(v.items()) if w[0] == kind))
                                                        for kind in ("a run of other letters", "an English word", "a mixed word") if any(w[0] == kind for w in v))))
    kinds = collections.Counter(i["kind"] for r in rows for i in r.get("issues") or [])
    print("     issues by kind over the tags: %s" % ", ".join("%s %d" % kv for kv in sorted(kinds.items())))


if __name__ == "__main__":
    main()
