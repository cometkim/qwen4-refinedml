"""p4_eval.py score RUNS.jsonl [--tags stock,NAME] [--kinds trans,instr,...] [--by lang|case] - the held-out tasks of the
fourth pilot (pilot/p4/tasks_eval.jsonl) against the runs made of them (p4_draft.py writes a run: what the model
answered, turn by turn), a table a tag and a kind.  Of every answer:

    not in the target   its sentences (twenty letters or more, code and mathematics out) are less than half in the
                        language the task asked for (told by lingua, p4_lang.py)
    third language      a tenth or more of them in a language that is neither the target nor - in a conversation - the
                        language of the request: the third language a reply drifts into
    other-script runs   letters of scripts the target is not written in, outside code, mathematics and quotations, in
                        runs the user's own message does not have (a name or a source line quoted is its own)
    loops               a reasoning with a run of six words five times or more, or a reply cut at its limit; hard: such
                        a run twenty times or more, or a reasoning the server closed at its limit

    trans, instr, ldoc   chrF against the teacher's translation; English left in a language not written in Latin script
    general, hcode  not in the target's script; thinking
    math, logic, hmath  the final answer right; letters of another script in the reasoning and in the answer
    batch          a JSON that parses, with every string; the Write tool used where it was offered; chrF of the strings
                   against the teacher's; strings left untranslated; placeholders and tags lost
    multi          every turn's answer as above, the language of its request allowed beside the target's"""
import argparse
import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_tasks import SCRIPT_OF, SCRIPT_RX, in_language  # noqa: E402
from pilot_eval import chrf  # noqa: E402
from p4_build import dests, json_in  # noqa: E402
from p4_lang import foreign_runs, other_letters  # noqa: E402
from p4_lib import P4, boxed_ok, foreign, jsonl, non_english_in_think, script_ok  # noqa: E402

MARK = re.compile(r"\{[^{}]+\}|%[ds]|<[^<>]+>")
LATIN = re.compile(r"[A-Za-z]{3,}")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
LIKE = {"ldoc": "trans", "hcode": "general", "hmath": "math", "instr": "trans", "logic": "math"}     # the kind whose line a kind is printed on
ORDER = ("trans", "instr", "ldoc", "general", "hcode", "math", "logic", "hmath", "batch", "multi")
CAP = 12000          # the reasoning the server allows a reply (tokens): there it is closed whatever it was doing


def num_ok(text, gold):
    last = NUM.findall(text.replace(",", ""))
    try:
        return bool(last) and abs(float(last[-1]) - float(gold)) < 1e-6
    except ValueError:
        return False


def latin_leaks(text, tgt):
    if tgt not in ("ko", "ja", "zh", "th", "ar", "hi", "ru", "el", "uk"):
        return 0
    return len({w for w in LATIN.findall(MARK.sub(" ", text)) if w.islower()})


def wrong_language(text, tgt):
    """(the fourth pilot's first measure, kept for comparison) an answer that is not in the language it should be in:
    empty, mainly in another script, or (a language written in Latin script: its stop words do not come)"""
    if not text.strip():
        return True
    if foreign(text, tgt) > 0 or not script_ok(text, tgt):
        return True
    if "latin" not in SCRIPT_OF.get(tgt, {"latin"}):
        bare = MARK.sub(" ", text)
        return len(LATIN.findall(bare)) >= 3 and not any(len(SCRIPT_RX[k].findall(bare)) for k in SCRIPT_OF[tgt])
    return not in_language(text, tgt)


CODE_BLK = re.compile(r"```.*?```", re.S)
MD_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$", re.M)
NL_RUN = re.compile(r"\n{12,}")


def max_run(text, words=6):
    """how often the most repeated run of `words` words comes in a text (plus CJK/spaceless char-window check strictly on spaceless segments)"""
    ws = (text or "").split()
    word_rep = 0
    if len(ws) >= words:
        seen = collections.Counter(" ".join(ws[i:i + words]) for i in range(len(ws) - words + 1))
        word_rep = seen.most_common(1)[0][1] if seen else 0
    char_rep = 0
    k = 16
    segments = [re.sub(r"\s+", "", text or "")] if len(ws) < words else [w for w in ws if len(w) >= 80]
    for seg in segments:
        if len(seg) < 80:
            continue
        counts = collections.Counter()
        last_pos = {}
        for i in range(0, len(seg) - k + 1):
            g = seg[i:i + k]
            if len(set(g)) <= 3:
                continue
            if i - last_pos.get(g, -k) >= k:
                counts[g] += 1
                last_pos[g] = i
        if counts:
            char_rep = max(char_rep, counts.most_common(1)[0][1])
    return max(word_rep, char_rep)


def answer_loop_info(text, k=20, min_char_rep=8):
    """detect prose/dialogue/CJK/newline doom loops in an answer (excluding fenced code blocks & markdown tables)"""
    raw = text or ""
    clean = MD_TABLE_LINE.sub(" ", CODE_BLK.sub(" ", raw))
    wrep = max_run(clean)
    s = re.sub(r"\s+", "", clean)
    crep = 0
    if len(s) >= k * min_char_rep:
        counts = collections.Counter()
        last_pos = {}
        for i in range(0, len(s) - k + 1, 5):
            g = s[i:i + k]
            if len(set(g)) <= 3:
                continue
            if i - last_pos.get(g, -k) >= k:
                counts[g] += 1
                last_pos[g] = i
        if counts:
            crep = counts.most_common(1)[0][1]
    nl = bool(NL_RUN.search(raw))
    hard = (wrep >= 20) or (crep >= min_char_rep) or nl
    soft = hard or (wrep >= 8)
    return {"ans_wrep": wrep, "ans_crep": crep, "ans_nl": nl, "ans_loop": soft, "ans_hard": hard}


def langs(text, tgt, req=None):
    """(the share of the answer's sentences surely in a language that is not the target's - nor, where the request's
    language is allowed beside it, the request's; the letters of those sentences; all their letters)"""
    keep = {tgt, "ms"} if tgt == "id" else {tgt}
    if req:
        keep |= {req, "ms"} if req == "id" else {req}
    off, total = other_letters(text, keep, tgt)
    return (1 - off / total if total else 1.0), off, total


def echoed(text, user):
    """the answer is the request itself, word for word (a German request given back as it came: not in the target's
    language whatever lingua says of a sentence the request was allowed in)"""
    return bool((user or "").strip()) and " ".join((text or "").split()) == " ".join(user.split())


def text_scores(text, tgt, req=None, user=""):
    share, off, letters = langs(text, tgt, req)
    runs = foreign_runs(text, tgt, user, allow=req)
    echo = echoed(text, user)
    return {"share": round(share, 2), "lost": share < 0.5 or echo, "third": share <= 0.9 and off >= 40, "echo": echo, "runs": runs,
            "other": runs > 0}


def thought_scores(think, finish, rtok, answer=None):
    rep = max_run(think)
    al = answer_loop_info(answer) if answer is not None else {"ans_loop": False, "ans_hard": False}
    return {"loop": rep >= 5 or finish != "stop" or al["ans_loop"],
            "hard": rep >= 20 or rtok >= CAP or finish != "stop" or al["ans_hard"],
            "rep": rep, "ans_loop": al["ans_loop"], "ans_hard": al["ans_hard"],
            "think": len(think or ""), "rtok": rtok}


def answer_of(d):
    """the answer of a single-turn run: the file written with the Write tool, or the text"""
    call = next((c for x in d["turns"] if x["role"] == "assistant" for c in x.get("tool_calls") or []), None)
    think = next((x["think"] for x in d["turns"] if x["role"] == "assistant"), "")
    text = call["arguments"].get("content", "") if call else next((x["answer"] for x in d["turns"] if x["role"] == "assistant"), "")
    return text, bool(call), think


def user_text(d):
    return " ".join(x.get("content") or "" for x in d["turns"] if x["role"] == "user")


def score(task, d):
    k = task["kind"]
    m = {"kind": k, "id": task["id"], "lang": task.get("tgt"), "case": task.get("case"), "loop": False, "hard": False, "cut": d["finish"] != "stop"}
    rtok = d.get("reasoning_tokens") or 0
    tgt, user = task["tgt"], user_text(d)
    if k in ("trans", "instr", "ldoc"):
        text, _, think = answer_of(d)
        m.update(text_scores(text, tgt, None, user))
        m.update(wrong_lang=wrong_language(text, tgt), leaks=latin_leaks(text, tgt), **thought_scores(think, d["finish"], rtok, text))
        m["chrf"] = chrf(text.strip(), task["ref"]["answer"]) if task["ref"].get("answer") else None
    elif k in ("general", "hcode"):
        text, _, think = answer_of(d)
        m.update(text_scores(text, tgt, None, user))
        m.update(off_script=not script_ok(text, tgt), **thought_scores(think, d["finish"], rtok, text))
    elif k in ("math", "logic", "hmath"):
        text, _, think = answer_of(d)
        if k == "math":
            right = num_ok(text, task["ref"].get("gold"))
        elif k == "hmath":
            right = boxed_ok(text, task["ref"].get("answer") or "")
        else:
            gold = str(task["ref"]["answer"]).strip().lower()
            ans_txt = text.strip().lower()
            if r"\boxed{" in text:
                # Trust explicit \boxed{...} exclusively so wrong `\boxed{C}` cannot false-pass via tail mention of `B`
                right = boxed_ok(text, task["ref"]["answer"])
            else:
                bnd = r"(?<!\w)" + re.escape(gold) + r"(?!\w)" if re.fullmatch(r"[\w]+", gold) and tgt not in ("ko", "ja", "zh", "th") else r"(?<![a-z0-9])" + re.escape(gold) + r"(?![a-z0-9])"
                if len(gold) <= 2:
                    tail = "\n".join(ans_txt.splitlines()[-3:])
                    right = bool(re.search(bnd, tail))
                else:
                    right = bool(re.search(bnd, ans_txt))
        m.update(text_scores(text, tgt, None, user))
        m.update(right=bool(right), mix_think=non_english_in_think(think) > 3, **thought_scores(think, d["finish"], rtok, text))
    elif k == "batch":
        text, used, think = answer_of(d)
        got = dests(json_in(text), task["ref"]["format"])
        ref = task["ref"]["items"]
        full = got is not None and len(got) == len(ref)
        marks = [x for it in ref for x in MARK.findall(it["src"])]
        joined = " ".join(x for x in (got or []) if isinstance(x, str))
        got_marks = MARK.findall(joined)
        m.update(parsed=got is not None, full=full, tool=used, offered=bool(task.get("tools")),
                 chrf=(sum(chrf(g or "", it["dest"]) for g, it in zip(got, ref)) / len(ref)) if full else 0.0,
                 untranslated=sum(1 for g, it in zip(got, ref) if full and (g or "").strip() == it["src"].strip() and len(it["src"].strip()) > 3) if full else len(ref),
                 marks_lost=sum((collections.Counter(marks) - collections.Counter(got_marks)).values()))
        m.update(text_scores(joined, tgt, None, user))
        m.update(**thought_scores(think, d["finish"], rtok))
        m["n"] = len(ref)
    elif k == "multi":
        per, seen, n_ass = [], [], sum(1 for x in d["turns"] if x["role"] == "assistant")
        for x in d["turns"]:
            if x["role"] == "user":
                seen.append(x.get("content") or "")
            elif x["role"] == "assistant":
                j = len(per)
                meta = task["turn_meta"][j] if j < len(task["turn_meta"]) else {"tgt": tgt, "req": task.get("req")}
                want = meta.get("tgt") or tgt
                t = text_scores(x["answer"], want, meta.get("req"), " ".join(seen))
                al = answer_loop_info(x["answer"])
                t.update(wrong_lang=wrong_language(x["answer"], want), rep=max_run(x["think"]), think=len(x["think"]),
                         ans_loop=al["ans_loop"], ans_hard=al["ans_hard"],
                         loop=max_run(x["think"]) >= 5 or al["ans_loop"] or (j == n_ass - 1 and d["finish"] != "stop"),
                         hard=max_run(x["think"]) >= 20 or al["ans_hard"] or (j == n_ass - 1 and d["finish"] != "stop"))
                if echoed(x["answer"], seen[-1] if seen else ""):      # the request given back word for word
                    t["lost"] = t["echo"] = True
                per.append(t)
                seen.append(x.get("answer") or "")
        m["turns"] = per
        for key in ("loop", "hard", "lost", "third", "other"):
            m[key] = any(y[key] for y in per)
    return m


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def pct(n, d):
    return 100.0 * n / max(1, d)


def line_for(like, k, v, by=None):
    n = len(v)
    loops = sum(x["loop"] for x in v)
    hard = sum(x.get("hard", False) for x in v)
    cuts = sum(x.get("cut", False) for x in v)
    rt = sorted(x.get("rtok") or 0 for x in v)
    lp = "loops %3d (hard %2d)  cut %d" % (loops, hard, cuts)
    if like == "multi":
        t = [y for x in v for y in x["turns"]]
        s = "  %-8s n %4d conversations, %d turns  not in the target %3d (%2.1f %%)  with a third language %3d  with other-script runs %3d  loops %3d (hard %d)" % (
            k, n, len(t), sum(y["lost"] for y in t), pct(sum(y["lost"] for y in t), len(t)), sum(y["third"] for y in t),
            sum(y["other"] for y in t), sum(y["loop"] for y in t), sum(y["hard"] for y in t))
        return s + by_line(like, v, by)
    lost = "not in the target %3d  third language %3d  other-script runs %3d (letters an answer %.2f)" % (
        sum(x["lost"] for x in v), sum(x["third"] for x in v), sum(x["other"] for x in v), mean([x["runs"] for x in v]))
    if like == "trans":
        s = "  %-8s n %4d  chrf %5.1f  %s  english left %.2f  %s  think chars median %d" % (
            k, n, mean([x["chrf"] for x in v]), lost, mean([x["leaks"] for x in v]), lp, statistics.median([x["think"] for x in v]))
    elif like == "general":
        s = "  %-8s n %4d  %s  not in own script %3d  %s  think tokens median %d, p90 %d, max %d" % (
            k, n, lost, sum(x["off_script"] for x in v), lp, statistics.median(rt), rt[int(n * 0.9)], rt[-1])
    elif like == "math":
        s = "  %-8s n %4d  right %3d (%2.0f %%)  %s  think tokens median %d, p90 %d, max %d  other script in the reasoning %3d, in the answer %3d" % (
            k, n, sum(x["right"] for x in v), pct(sum(x["right"] for x in v), n), lp, statistics.median(rt), rt[int(n * 0.9)], rt[-1],
            sum(x["mix_think"] for x in v), sum(x["other"] for x in v))
    elif like == "batch":
        s = "  %-8s n %4d  JSON parses %3d, every string %3d  Write tool used %3d of %3d offered  item chrf %.1f  strings untranslated %3d  marks lost %3d  other-script runs %3d  %s" % (
            k, n, sum(x["parsed"] for x in v), sum(x["full"] for x in v), sum(x["tool"] for x in v), sum(x["offered"] for x in v),
            mean([x["chrf"] for x in v]), sum(x["untranslated"] for x in v), sum(x["marks_lost"] for x in v), sum(x["other"] for x in v), lp)
    else:
        s = "  %-8s n %4d" % (k, n)
    return s + by_line(like, v, by)


def by_line(like, v, by):
    """the row broken down by a language or a kind of task"""
    if not by:
        return ""
    groups = collections.defaultdict(list)
    if like == "multi":
        for x in v:
            groups[x.get("lang")].extend(x["turns"])
    else:
        for x in v:
            groups[x.get(by) or x.get("lang")].append(x)

    def stat(w):
        if like == "math":
            return "right %d/%d" % (sum(y["right"] for y in w), len(w))
        if like == "trans":
            return "chrf %.0f lost %d third %d" % (mean([y["chrf"] for y in w]), sum(y["lost"] for y in w), sum(y["third"] for y in w))
        if like == "batch":
            return "full %d/%d chrf %.0f" % (sum(y["full"] for y in w), len(w), mean([y["chrf"] for y in w]))
        return "lost %d/%d third %d" % (sum(y["lost"] for y in w), len(w), sum(y["third"] for y in w))
    return chr(10) + "     by %s: %s" % (by, "  ".join("%s %s" % (g, stat(w)) for g, w in sorted(groups.items(), key=lambda kv: str(kv[0]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("score",))
    ap.add_argument("runs")
    ap.add_argument("--tags", default="")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--by", default="", help="lang or case: a line a language or a kind of task, for one tag")
    a = ap.parse_args()
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    latest = {}                                  # keep latest ok run per (tag, id) so re-runs supersede stale entries
    for r in jsonl(a.runs):
        if r.get("ok"):
            latest[(r["tag"], r["id"])] = r
    runs = list(latest.values())
    tags = [t for t in a.tags.split(",") if t] or sorted({r["tag"] for r in runs})
    kinds = [k for k in a.kinds.split(",") if k]
    for tag in tags:
        mine = [r for r in runs if r["tag"] == tag and r["id"] in tasks and (not kinds or tasks[r["id"]]["kind"] in kinds)]
        rows = collections.defaultdict(list)
        for r in mine:
            rows[tasks[r["id"]]["kind"]].append(score(tasks[r["id"]], r))
        print("== %s  (%d runs)" % (tag, len(mine)))
        tot = sum(len(v) for v in rows.values())
        lp = sum(x["loop"] for v in rows.values() for x in v)
        hd = sum(x.get("hard", False) for v in rows.values() for x in v)
        lost = sum(x.get("lost", False) for v in rows.values() for x in v)
        third = sum(x.get("third", False) for v in rows.values() for x in v)
        print("  all      n %4d  loops %3d (%.2f %%), hard %2d  not in the target %3d  with a third language %3d" % (tot, lp, pct(lp, tot), hd, lost, third))
        for k in ORDER:
            v = rows.get(k)
            if v:
                print(line_for(LIKE.get(k, k), k, v, a.by or None))


if __name__ == "__main__":
    main()
