"""p4_goals_table.py [--tags stock,p4-p4a-80,lpfp4,hl8p4,...] - the fourth pilot's numbered goals, a tag a column, from what
is on disk: the runs of the held-out tasks (pilot/p4/runs.jsonl, scored as p4_eval.py scores them), the teacher's
judgements (pilot/p4/judge.json), the regression records (records/mmlu2-*, gsm8k-*, humaneval-*, everyday-*), the
second multi-turn set (pilot/p4/probe/tasks-multi2.jsonl)

    1  mixing: answers with letters of a script the language does not write (outside code, mathematics, quotations and
       what the user's own message says), over the single-turn kinds; turns of the conversations the like; answers in a
       third language; answers not in the target language; English function words and mixed words in the answers not
       written in Latin script (p4_english_slips.py); and the teacher's eye on the prose answers (p4_teacher_spans.py:
       answers with a script or a language fault, with any fault)
    2  loops: reasonings with a run of six words twenty times or more, or closed at the server's budget; every loop by the
       looser rule (five times); the share among reasonings past 2,048 tokens
    3  word and style choice: the instruction tasks' chrF against the teacher's, and the teacher's judgement (follows,
       content, language: 1 to 5) on the instruction tasks and the everyday ones; the teacher's eye by kind of fault
    4  large batches: files that parse with every string; the Write tool used where offered; the strings' chrF against
       the teacher's; placeholders and tags lost; loops
    6  multi-turn: turns not in the target language; with a third language; with other-script letters; loops (both sets)
    7  the base's abilities: school mathematics, competition mathematics, logic right; MMLU, GSM8K, HumanEval, the
       everyday thinking (the regression records)"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_paths as EP  # noqa: E402
from p4_detail import max_run  # noqa: E402
from p4_english_slips import FUNCTION, NOT_LATIN, PROSE, SPACED, WORD, mixed_words, words_of  # noqa: E402
from p4_eval import ORDER, answer_of, score, user_text  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402

SINGLE = ("trans", "instr", "ldoc", "general", "hcode", "math", "logic", "hmath", "batch")


def rec(pattern, tag):
    """the numbers of a regression record under a tag (the stock model's are under q4kxl-stock)"""
    files = (
        glob.glob(os.path.join(EP.RECORDS_DIR, pattern % tag))
        or glob.glob(os.path.join(EP.RECORDS_DIR, "*", pattern % tag))
        or glob.glob(os.path.join("records", pattern % tag))
        or glob.glob(os.path.join("records", "*", pattern % tag))
    )
    return json.load(open(files[0], encoding="utf-8")) if files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", default="stock,p4-p4a-80,lpfp4,hl8p4")
    ap.add_argument("--out", default=os.path.join(EP.RECORDS_DIR, "p4", "goals-table.txt"))
    a = ap.parse_args()
    tags = a.tags.split(",")
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    multi2 = {r["id"] for r in jsonl(os.path.join(P4, "probe", "tasks-multi2.jsonl"))}
    first = {}
    for r in jsonl(os.path.join(P4, "runs.jsonl")):
        if r.get("ok") and r["id"] in tasks:
            first.setdefault((r["tag"], r["id"]), r)
    judge = {}
    if os.path.isfile(os.path.join(P4, "judge.json")):
        for line in open(os.path.join(P4, "judge.json"), encoding="utf-8"):      # a line a task (p4_judge.py appends)
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and "id" in r:                   # a run's rows carry its tags' scores: they join the task's
                judge.setdefault(r["id"], {"id": r["id"], "scores": {}})["scores"].update(r.get("scores") or {})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = open(a.out, "w", encoding="utf-8")

    def w(s=""):
        out.write(s + "\n")
        print(s.encode("ascii", "replace").decode("ascii"))

    w("the fourth pilot's goals, a tag a column (the held-out tasks, seed 0; the stock model's column first)")
    w("%-58s %s" % ("", "  ".join("%11s" % t[:11] for t in tags)))
    table = {}

    def put(name, fn):
        vals = []
        for tag in tags:
            mine = [r for (t, i), r in first.items() if t == tag]
            try:
                vals.append(fn(tag, mine))
            except Exception as e:  # noqa: BLE001 - a column without the number
                vals.append("-(%s)" % type(e).__name__)
        table[name] = vals
        w("%-58s %s" % (name[:58], "  ".join("%11s" % str(v)[:11] for v in vals)))

    cache = {}

    def scored(mine):
        """the runs with their scores; a run is scored once (every row asked for the same scores again, a table took minutes)"""
        out_ = []
        for r in mine:
            key = (r.get("tag"), r["id"])
            if key not in cache:
                cache[key] = score(tasks[r["id"]], r)
            out_.append((tasks[r["id"]], r, cache[key]))
        return out_

    w("\n1  mixing")
    put("single-turn answers with other-script letters (share)", lambda tag, mine: (lambda s: "%d (%.1f%%)" % (
        sum(1 for t, r, m in s if t["kind"] in SINGLE and m.get("other")), 100 * sum(1 for t, r, m in s if t["kind"] in SINGLE and m.get("other")) / max(1, sum(1 for t, r, m in s if t["kind"] in SINGLE))))(scored(mine)))
    NON_LATIN = ("ko", "ja", "zh", "th", "ar", "hi", "ru")
    # (until 2026-12-08 23:30 the numerator counted every translation with other-script letters and the denominator the
    # non-Latin targets alone: a stray word in an English or a German translation was counted under this row)
    put("  translations into languages not in Latin script", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if t["kind"] == "trans" and t["tgt"] in NON_LATIN and m.get("other")), sum(1 for t, r, m in scored(mine) if t["kind"] == "trans" and t["tgt"] in NON_LATIN)))
    put("  everyday and explanation answers", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if t["kind"] == "general" and m.get("other")), sum(1 for t, r, m in scored(mine) if t["kind"] == "general")))
    put("  code answers / mathematics answers", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if t["kind"] in ("hcode", "math", "logic", "hmath") and m.get("other")), sum(1 for t, r, m in scored(mine) if t["kind"] in ("hcode", "math", "logic", "hmath"))))
    put("single-turn answers with a third language", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if t["kind"] in SINGLE and m.get("third")), sum(1 for t, r, m in scored(mine) if t["kind"] in SINGLE)))
    put("single-turn answers not in the target language", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if t["kind"] in SINGLE and m.get("lost")), sum(1 for t, r, m in scored(mine) if t["kind"] in SINGLE)))
    put("English words left in translations (a non-Latin target)", lambda tag, mine: "%.2f an answer" % statistics.mean(
        [m["leaks"] for t, r, m in scored(mine) if t["kind"] == "trans" and t["tgt"] in ("ko", "ja", "zh", "th", "ar", "hi", "ru")] or [0]))

    def slips(mine, want):
        """the prose answers whose target is not written in Latin script (227 with the conversations' turns): those with an
        English function word, or with a mixed word - scripts/p4_english_slips.py"""
        n = hit = 0
        for r in mine:
            t = tasks[r["id"]]
            k = t["kind"]
            if k == "multi":
                pieces = [(x["answer"], t["turn_meta"][j].get("tgt") if j < len(t.get("turn_meta") or []) else t["tgt"]) for j, x in enumerate(y for y in r["turns"] if y["role"] == "assistant")]
            elif k in PROSE and not (k == "general" and t.get("case") == "coding"):
                pieces = [(answer_of(r)[0], t["tgt"])]
            else:
                continue
            for text, tgt in pieces:
                if tgt not in NOT_LATIN or not (text or "").strip():
                    continue
                n += 1
                if (want == "function" and words_of(text, {w.lower() for w in WORD.findall(user_text(r))}) & FUNCTION) or \
                        (want == "mixed" and tgt in SPACED and mixed_words(text, tgt)):
                    hit += 1
        return "%d of %d" % (hit, n)
    put("answers not in Latin script: with an English function word", lambda tag, mine: slips(mine, "function"))
    put("  with a mixed word (the scripts changed inside a word)", lambda tag, mine: slips(mine, "mixed"))

    def spans(tag, want):
        """the teacher's judgment of the prose answers (scripts/p4_teacher_spans.py -> pilot/p4/spans.jsonl; for a tag
        judged again with the severity of every issue, pilot/p4/spans2.jsonl, there): how many were judged, and of them
        the answers with a fault of a kind.  With the severity: a fault that is not a mere preference"""
        rows = []
        for name in ("spans.jsonl", "spans2.jsonl"):
            path = os.path.join(P4, name)
            here = [x for x in jsonl(path) if x.get("tag") == tag and x.get("ok")] if os.path.isfile(path) else []
            if here:
                rows = here
        if not rows:
            return "-"
        if want == "n":
            return str(len(rows))
        one = lambda kinds: sum(1 for x in rows if any(i["kind"] in kinds for i in x.get("issues") or []))   # noqa: E731
        if want == "any":
            return "%d (%.0f%%)" % (one(KINDS_ALL), 100.0 * one(KINDS_ALL) / len(rows))
        if want == "real":
            asked = any(i.get("severity") for x in rows for i in x.get("issues") or [])
            n = sum(1 for x in rows if any((i.get("severity") or "") != "preference" for i in x.get("issues") or [])) if asked else one(KINDS_ALL)
            return "%d (%.0f%%)%s" % (n, 100.0 * n / len(rows), "" if asked else " (no severity asked: as any)")
        if want == "mix":
            return "%d (%.0f%%)" % (one(("script", "language")), 100.0 * one(("script", "language")) / len(rows))
        if want == "per":
            return "%.2f" % (sum(len(x.get("issues") or []) for x in rows) / len(rows))
        return str(one((want,)))
    KINDS_ALL = ("script", "language", "word", "grammar", "meaning", "style", "form", "other")
    put("teacher's eye: prose answers judged", lambda tag, mine: spans(tag, "n"))
    put("  with a script or a language fault", lambda tag, mine: spans(tag, "mix"))
    put("  with any fault", lambda tag, mine: spans(tag, "any"))
    put("  with a fault that is not a mere preference", lambda tag, mine: spans(tag, "real"))
    put("  faults an answer", lambda tag, mine: spans(tag, "per"))
    def runs_of(mine, kind_of=SINGLE):
        """(task, run, score, the most a run of six words came in the reasoning or the answer) of the single-turn kinds"""
        out = []
        for r in mine:
            if tasks[r["id"]]["kind"] not in kind_of:
                continue
            text, _, think = answer_of(r)
            out.append((tasks[r["id"]], r, score(tasks[r["id"]], r), max(max_run(text)[1], max_run(think)[1])))
        return out

    w("\n2  loops")
    put("repetition loops: a run of six words 20 times or more", lambda tag, mine: "%d of %d" % (len([1 for t, r, m, n in runs_of(mine) if n >= 20]), len(runs_of(mine))))
    put("  of them in a language other than English", lambda tag, mine: "%d" % sum(
        1 for t, r, m, n in runs_of(mine) if n >= 20 and (t.get("req") or t.get("tgt")) != "en"))
    put("stalls: closed at the budget or cut, without such a run", lambda tag, mine: "%d of %d" % (len([1 for t, r, m, n in runs_of(mine) if n < 20 and m.get("hard")]), len(runs_of(mine))))
    put("hard by the rule (either of the two)", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if m.get("hard")), len(mine)))
    put("every loop (a run five times or more, or cut at the limit)", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if m.get("loop")), len(mine)))
    put("  among reasonings past 2,048 tokens: loops", lambda tag, mine: "%d of %d" % (
        sum(1 for t, r, m in scored(mine) if (r.get("reasoning_tokens") or 0) > 2048 and m.get("loop")), sum(1 for t, r, m in scored(mine) if (r.get("reasoning_tokens") or 0) > 2048)))
    put("  among them hard", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if (r.get("reasoning_tokens") or 0) > 2048 and m.get("hard")))
    put("reasoning tokens: median / 90th percentile", lambda tag, mine: "%d / %d" % (lambda s: (s[len(s) // 2], s[int(len(s) * 0.9)]))(
        sorted(r.get("reasoning_tokens") or 0 for r in mine)))
    w("\n3  words and style")
    put("instruction tasks: chrF against the teacher's (26)", lambda tag, mine: "%.1f" % statistics.mean(
        [m["chrf"] for t, r, m in scored(mine) if t["kind"] == "instr" and m.get("chrf") is not None] or [0]))
    put("translations: chrF against the teacher's (228 + 10 long)", lambda tag, mine: "%.1f" % statistics.mean(
        [m["chrf"] for t, r, m in scored(mine) if t["kind"] in ("trans", "ldoc") and m.get("chrf") is not None] or [0]))

    def qe(tag, kinds):
        """MetricX-24's reference-free score of the translations (scripts/p4_qe.py -> pilot/p4/qe.jsonl): the MQM scale,
        0 the best - apart from the teacher, where the chrF above is a likeness to her text"""
        path = os.path.join(P4, "qe.jsonl")
        rows = [x for x in jsonl(path) if x.get("tag") == tag and x.get("kind") in kinds] if os.path.isfile(path) else []
        return "%.2f over %d" % (statistics.mean(x["score"] for x in rows), len(rows)) if rows else "-"

    put("translations: MetricX-24, apart from the teacher (0 the best)", lambda tag, mine: qe(tag, ("trans",)))
    put("  long documents and instruction-bound: the same", lambda tag, mine: qe(tag, ("ldoc", "instr")))

    def judged(tag, kind_of, key):
        vals = [judge[i]["scores"][tag][key] for i in judge if i in tasks and tasks[i]["kind"] in kind_of and tag in judge[i]["scores"]]
        return "%.2f" % statistics.mean(vals) if vals else "-"
    put("teacher's judgement, instruction tasks: follows / content", lambda tag, mine: "%s / %s" % (judged(tag, ("instr",), "follows"), judged(tag, ("instr",), "content")))
    put("teacher's judgement, everyday answers: content / language", lambda tag, mine: "%s / %s" % (judged(tag, ("general",), "content"), judged(tag, ("general",), "language")))
    put("teacher's eye: answers with a wrong word / a grammar fault", lambda tag, mine: "%s / %s" % (spans(tag, "word"), spans(tag, "grammar")))
    put("  an unnatural phrasing / a preamble, note or broken passage", lambda tag, mine: "%s / %s" % (spans(tag, "style"), spans(tag, "form")))
    put("  a fault of meaning (an error, a contradiction, something left out)", lambda tag, mine: spans(tag, "meaning"))
    w("\n4  large batches")
    put("files that parse, with every string (48)", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if t["kind"] == "batch" and m.get("full")))
    put("the Write tool used (of 18 offered)", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if t["kind"] == "batch" and m.get("tool")))
    put("the strings' chrF against the teacher's", lambda tag, mine: "%.1f" % statistics.mean([m["chrf"] for t, r, m in scored(mine) if t["kind"] == "batch"] or [0]))
    put("placeholders and tags lost / loops", lambda tag, mine: "%d / %d" % (
        sum(m["marks_lost"] for t, r, m in scored(mine) if t["kind"] == "batch"), sum(1 for t, r, m in scored(mine) if t["kind"] == "batch" and m.get("loop"))))
    w("\n6  multi-turn conversations that change language")
    for name, ids in (("the conversations", None),):
        put(name + ": turns not in the target language", lambda tag, mine, ids=ids: "%d of %d" % (
            sum(1 for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids) for y in m["turns"] if y["lost"]),
            sum(len(m["turns"]) for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids))))
        put(name + ": turns with a third language / other-script letters", lambda tag, mine, ids=ids: "%d / %d of %d" % (
            sum(1 for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids) for y in m["turns"] if y["third"]),
            sum(1 for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids) for y in m["turns"] if y["other"]),
            sum(len(m["turns"]) for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids))))
        put(name + ": conversations with a looping turn", lambda tag, mine, ids=ids: "%d of %d" % (
            sum(1 for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids) and m.get("loop")),
            sum(1 for t, r, m in scored(mine) if t["kind"] == "multi" and (ids is None or t["id"] in ids))))
    w("\n7  the base's abilities")
    put("school mathematics right (150)", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if t["kind"] == "math" and m["right"]))

    def last_bold(tag, mine):
        """school mathematics: the answer's last bold figure is the right number - a check the model writes below its answer
        (a number after the figure) does not count against it, where the rule of the last number does"""
        n = 0
        for r in mine:
            t = tasks[r["id"]]
            if t["kind"] != "math":
                continue
            bold = re.findall(r"\*\*([^*\n]{1,60})\*\*", answer_of(r)[0] or "")
            figs = re.findall(r"-?\d[\d,]*\.?\d*", bold[-1].replace(",", "")) if bold else []
            try:
                n += bool(figs) and abs(float(figs[-1]) - float(t["ref"]["gold"])) < 1e-6
            except (KeyError, TypeError, ValueError):
                pass
        return "%d" % n
    put("  the right number as the last bold figure (150)", last_bold)
    put("competition mathematics right (343, 12 languages)", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if t["kind"] == "hmath" and m["right"]))
    put("logic puzzles right (51)", lambda tag, mine: "%d" % sum(1 for t, r, m in scored(mine) if t["kind"] == "logic" and m["right"]))

    def num(pattern, tag, key):
        r = rec(pattern, tag)
        return str(r[key]) if r and key in r else "-"
    def rt(pattern, tag):                              # the stock model's records are under q4kxl-stock
        return rec(pattern, "q4kxl-stock" if tag == "stock" else tag)
    put("MMLU (300, letter only)", lambda tag, mine: (lambda r: r["first_right"] if r and "first_right" in r else "-")(rt("mmlu2-%s.json", tag)))
    put("GSM8K right (40)", lambda tag, mine: (lambda r: r["gsm8k"]["right"] if r and "gsm8k" in r else "-")(rt("think-%s.json", tag)))
    put("everyday thinking tokens: median / mean / largest", lambda tag, mine: (lambda r: "%d / %d / %d" % (r["everyday"]["thinking_median"], r["everyday"]["thinking_mean"], r["everyday"]["thinking_max"]) if r and "everyday" in r else "-")(rt("think-%s.json", tag)))
    put("HumanEval pass@1 (164)", lambda tag, mine: (lambda r: "%s of %s" % (r.get("passed"), r.get("n")) if r else "-")(rt("humaneval-%s.json", tag)))
    out.close()


if __name__ == "__main__":
    main()
