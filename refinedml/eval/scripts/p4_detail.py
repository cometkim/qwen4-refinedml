"""p4_detail.py OUT.txt [--tags stock,NAME] [--kinds hmath,batch,multi,trans] [--why lost,third,other,loop] - what is
behind p4_eval.py's table, a text file to read: every run the table counts against a tag, with what makes it count

    lost    the languages of the answer's sentences and the first 220 characters
    third   its sentences in a language that is neither the target's nor the request's, the first three
    other   the runs of another script the user's message does not have, the first six
    loop    how often the most repeated run of six words comes, that run, the most repeated line, the reasoning's
            tokens, the finish"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_eval import answer_of, score  # noqa: E402
from p4_lang import SURE, foreign_where, sentences  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402


def max_line(text):
    lines = [l.strip() for l in (text or "").split("\n") if len(l.strip()) > 20]
    seen = collections.Counter(lines)
    return seen.most_common(1)[0] if seen else ("", 0)


def max_run(text, words=6):
    ws = (text or "").split()
    seen = collections.Counter(" ".join(ws[i:i + words]) for i in range(max(0, len(ws) - words)))
    return seen.most_common(1)[0] if seen else ("", 0)


def clip(s, n=160):
    s = " ".join((s or "").split())
    return s[:n] + ("..." if len(s) > n else "")


def shares(text):
    """the languages of the answer's surely told sentences, and how many sentences were not surely told"""
    sh = collections.Counter()
    unsure = 0
    for s, c, v in sentences(text):
        if v >= SURE:
            sh[c] += len(s)
        else:
            unsure += 1
    tot = sum(sh.values()) or 1
    return " ".join("%s %d%%" % (c, round(100 * n / tot)) for c, n in sh.most_common(4)) + ("  (%d sentences not surely told)" % unsure if unsure else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--tags", default="stock")
    ap.add_argument("--kinds", default="hmath,math,logic,trans,instr,ldoc,general,hcode,batch,multi")
    ap.add_argument("--why", default="lost,third,other,loop")
    a = ap.parse_args()
    tags, kinds, why = a.tags.split(","), set(a.kinds.split(",")), set(a.why.split(","))
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    runs = collections.defaultdict(dict)
    for d in jsonl(os.path.join(P4, "runs.jsonl")):
        if d["tag"] in tags and d["id"] in tasks and tasks[d["id"]]["kind"] in kinds and d.get("ok"):
            runs[d["tag"]][d["id"]] = d          # (a task asked twice under a tag: the last run stands)
    out = open(a.out, "w", encoding="utf-8")

    def w(s=""):
        out.write(s + "\n")

    def loop_lines(think, d, pad="    "):
        r6, c6 = max_run(think)
        rl, cl = max_line(think)
        w("%sloop: six words x%d: %s | line x%d: %s | %s reasoning tokens, finish %s" % (
            pad, c6, clip(r6, 80), cl, clip(rl, 80), d.get("reasoning_tokens"), d["finish"]))

    def body(text, tgt, req, user, y):
        w("    languages: %s" % shares(text))
        w("    head    : %s" % clip(text, 220))
        if y["third"] or y["lost"]:
            for s, c, v in sentences(text):
                if v >= SURE and c not in (tgt, req, "ms"):
                    w("    %s sentence: %s" % (c, clip(s, 150)))
        if y["runs"]:
            for run in foreign_where(text, tgt, user)[:6]:
                w("    run     : %s" % clip(run, 80))

    for tag in tags:
        w("=" * 20 + " " + tag)
        by_kind = collections.defaultdict(list)
        for i, d in runs[tag].items():
            by_kind[tasks[i]["kind"]].append((i, d))
        for k in ("hmath", "math", "logic", "trans", "instr", "ldoc", "general", "hcode", "batch", "multi"):
            if k not in by_kind or k not in kinds:
                continue
            w("--- %s: %d runs" % (k, len(by_kind[k])))
            for i, d in sorted(by_kind[k]):
                t = tasks[i]
                m = score(t, d)
                user = " ".join(x.get("content") or "" for x in d["turns"] if x["role"] == "user")
                if k == "multi":
                    ass = [x for x in d["turns"] if x["role"] == "assistant"]
                    seen, shown = [], False
                    for x in d["turns"]:
                        if x["role"] == "user":
                            seen.append(x.get("content") or "")
                    for j, (x, y) in enumerate(zip(ass, m["turns"])):
                        meta = t["turn_meta"][j] if j < len(t["turn_meta"]) else {"req": t.get("req"), "tgt": t["tgt"]}
                        if not any(y[z] for z in why if z in y):
                            continue
                        if not shown:
                            w("%s  %d turns  finish %s" % (i, len(ass), d["finish"]))
                            shown = True
                        w("    turn %d  request %s, target %s, %s  lost %s third %s other-runs %d loop %s hard %s  think %d chars" % (
                            j + 1, meta.get("req"), meta.get("tgt"), meta.get("intent"), y["lost"], y["third"], y["runs"],
                            y["loop"], y["hard"], y["think"]))
                        if y["lost"] or y["third"] or y["runs"]:
                            body(x["answer"], meta.get("tgt") or t["tgt"], meta.get("req"), " ".join(seen), y)
                        if y["loop"] and "loop" in why:
                            loop_lines(x["think"], d, pad="      ")
                    continue
                if not any(m[z] for z in why if z in m):
                    continue
                text, _, think = answer_of(d)
                w("%s  lang %s  case %s  lost %s third %s other-runs %d loop %s hard %s  %s reasoning tokens, finish %s%s" % (
                    i, t.get("tgt"), t.get("case"), m["lost"], m["third"], m["runs"], m["loop"], m["hard"],
                    d.get("reasoning_tokens"), d["finish"], ("  chrf %.1f" % m["chrf"]) if m.get("chrf") is not None else ""))
                if m["lost"] or m["third"] or m["runs"]:
                    body(text, t["tgt"], None, user, m)
                if m["loop"] and "loop" in why:
                    loop_lines(think, d)
    out.close()
    print("written %s" % a.out)


if __name__ == "__main__":
    main()
