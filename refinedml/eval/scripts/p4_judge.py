"""p4_judge.py RUNS.jsonl --tags stock,NAME [--kinds instr,general] [--limit N] [--workers 4]

The teacher as a judge on the held-out tasks that have no reference answer: the instruction tasks (does the translation
do what the request asks: word for word, freely, the register, the names, the sound effects, a note, a summary) and
the general ones (is the answer right and useful, in its own language only).  Every task's answers under the tags are
shown together, in a shuffled order, the order swapped in a second asking; each answer gets 1 to 5 on
  follows   doing what the request asks (the instruction, the format, the length)
  content   right, complete, useful; for code: would it work and answer the question
  language  entirely in the language it should be in, natural, no other language mixed in
-> pilot/p4/judge.json: {"id", "kind", "scores": {tag: {"follows", "content", "language"}}}; then the means a tag."""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_lib import NAME, P4, ask_json, jsonl, log, poolmap  # noqa: E402
from p4_review import INSTRUCTION  # noqa: E402

JUDGE = os.path.join(P4, "judge.json")


def answer_of(d):
    call = next((c for x in d["turns"] if x["role"] == "assistant" for c in x.get("tool_calls") or []), None)
    return (call["arguments"].get("content", "") if call else next((x["answer"] for x in d["turns"] if x["role"] == "assistant"), "")) or ""


def judge(task, answers):
    """answers: {tag: text}; scores: {tag: {"follows", "content", "language"}}, or None"""
    req = task["turns"][0]["content"]
    k = task["kind"]
    if k == "instr":
        head, src = req.split("\n\n", 1) if "\n\n" in req else (req, "")
        want = ("The user asked for a translation of the source text into %s with this instruction: %s.\n" % (NAME[task["tgt"]], INSTRUCTION.get(task["case"], "")) +
                "follows = does the answer do exactly that (and nothing else that was not asked: no preamble, no notes unless asked).\n"
                "content = is the meaning of the source rendered right (names, idioms, omissions, additions).\n"
                "language = is it entirely in %s and natural (no other script or language mixed in).\n" % NAME[task["tgt"]])
    else:
        head, src = req, ""
        want = ("The user wrote in %s; the answer should be entirely in that language.\n" % NAME[task["tgt"]] +
                "follows = does the answer do what the request asks (the format, the length, what was asked for).\n"
                "content = is it right, complete and useful; for a programming question, would the code work and answer the question.\n"
                "language = is it entirely in %s, natural, with no other language mixed in (code, identifiers and names excepted).\n" % NAME[task["tgt"]])
    scores = {t: {"follows": [], "content": [], "language": []} for t in answers}
    for swap in (False, True):
        tags = list(answers)
        if swap:
            tags.reverse()
        letters = "ABCDEFGH"
        shown = "\n\n".join("=== ANSWER %s ===\n%s" % (letters[i], answers[t][:6000]) for i, t in enumerate(tags))
        content = (
            "You judge answers given to one request. Score every answer from 1 (poor) to 5 (excellent) on three points, as the numbers say; "
            "be strict and exact: a 5 is an answer a careful native expert would sign.\n\n%s\n=== THE REQUEST ===\n%s\n%s\n%s\n"
            "Return JSON only: {%s}" % (
                want, head, ("=== THE SOURCE TEXT ===\n%s\n" % src) if src else "", shown,
                ", ".join('"%s": {"follows": 1-5, "content": 1-5, "language": 1-5}' % letters[i] for i, t in enumerate(tags))))
        out = ask_json(content, temperature=0.1, max_tokens=2000)
        if not isinstance(out, dict):
            continue
        for i, t in enumerate(tags):
            v = out.get(letters[i])
            if isinstance(v, dict):
                for key in ("follows", "content", "language"):
                    try:
                        scores[t][key].append(float(v[key]))
                    except (KeyError, TypeError, ValueError):
                        pass
    if any(not scores[t]["follows"] for t in scores):
        return None
    return {t: {key: round(sum(v) / len(v), 2) for key, v in s.items()} for t, s in scores.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--kinds", default="instr,general")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tags = a.tags.split(",")
    kinds = a.kinds.split(",")
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl")) if r["kind"] in kinds}
    have = {r["id"] for r in jsonl(JUDGE) if set(r["scores"]) >= set(tags)}
    answers = collections.defaultdict(dict)
    for r in jsonl(a.runs):
        if r.get("ok") and r.get("tag") in tags and r["id"] in tasks:
            answers[r["id"]][r["tag"]] = answer_of(r)
    todo = [i for i in tasks if i in answers and len(answers[i]) == len(tags) and i not in have]
    if not todo and not have:
        counts = {t: sum(1 for a_map in answers.values() if t in a_map) for t in tags}
        raise SystemExit(
            f"judge: 0 eligible tasks for tags={tags} in {a.runs} (available per tag: {counts}); "
            "missing runs.jsonl rows for one or more tags"
        )
    if a.limit:
        todo = todo[: a.limit]
    random.Random(3).shuffle(todo)
    log("judge: %d tasks, %d tags (%s)" % (len(todo), len(tags), ", ".join(tags)))
    for i, rec in zip(todo, poolmap(lambda i: judge(tasks[i], answers[i]), todo, a.workers)):
        if rec:
            jsonl(JUDGE, [{"id": i, "kind": tasks[i]["kind"], "scores": rec}])
    rows = jsonl(JUDGE)
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    bykind = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in rows:
        for t, s in r["scores"].items():
            if t in tags:
                for key, v in s.items():
                    agg[t][key].append(v)
                    bykind[tasks[r["id"]]["kind"]][t][key].append(v)
    for t in tags:
        log("%-22s follows %.2f  content %.2f  language %.2f   (n %d)  %s" % (
            t, sum(agg[t]["follows"]) / max(1, len(agg[t]["follows"])), sum(agg[t]["content"]) / max(1, len(agg[t]["content"])),
            sum(agg[t]["language"]) / max(1, len(agg[t]["language"])), len(agg[t]["follows"]),
            "  ".join("%s: %.2f/%.2f/%.2f" % (k, sum(bykind[k][t]["follows"]) / max(1, len(bykind[k][t]["follows"])),
                                                sum(bykind[k][t]["content"]) / max(1, len(bykind[k][t]["content"])),
                                                sum(bykind[k][t]["language"]) / max(1, len(bykind[k][t]["language"]))) for k in bykind if t in bykind[k])))


if __name__ == "__main__":
    main()
