"""pilot_eval.py run EVAL.jsonl OUT.json [--url URL] [--model NAME] [--key KEY] [--workers 2] [--effort high] [--tag NAME]
          compare OUT.json

The held-out paragraphs of the pilot asked of a Strata server, and what came back measured; compare sets the runs
recorded in one OUT.json (the trunk, and the trunk with the LoRA) against each other.

Every paragraph is asked plainly, without the glossary, in the student's own format (effort high, temperature 0.6,
top_p 0.95, a fixed seed a paragraph), and OUT.json keeps one record a paragraph and a tag:

    {"tag", "id", "direction", "kind", "finish", "seconds", "reasoning_chars", "answer_chars", "hanzi", "kana", "hangul",
     "latin", "glossary", "glossary_hit", "ratio", "chrf", "answer", "completion_tokens"}

hanzi, kana and hangul count the letters of the other scripts in the answer (the fault the pilot is after), latin
the lower-case English words of the source that the answer left as they were, glossary_hit the share of the
glossary's renderings that the answer uses, chrf the character n-gram F-score against the teacher's translation
(n = 1..6, beta 2).  Records already in OUT.json for the tag are not asked again."""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_tasks import SCRIPT_OF, SCRIPT_RX, in_language  # noqa: E402 - the scripts of every language, as the task maker has them

LANG = {"ja": "일본어", "en": "영어", "zh": "중국어", "ko": "한국어"}
HANZI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
LATIN = re.compile(r"[A-Za-z]{3,}")
MARK = re.compile(r"\{[^}{}]+\}|%[ds]|<[^<>]+>")
PARTICLE = re.compile(r"(?:에서|으로|부터|까지|이나|이며|은|는|이|가|을|를|에|로|와|과|의|도|만|나|랑)$")


def ask(url, model, key, prompt, effort, seed):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16384, "temperature": 0.6, "top_p": 0.95,
            "seed": seed, "reasoning_effort": effort}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    return {"finish": ch.get("finish_reason"), "seconds": round(time.time() - t0, 1), "reasoning": ch["message"].get("reasoning_content") or "",
            "answer": ch["message"].get("content") or "", "usage": data.get("usage") or {}}


def chrf(answer, reference, order=6, beta=2.0):
    """the character n-gram F-score of `answer` against `reference`, averaged over the orders 1..order"""
    if not answer or not reference:
        return 0.0
    total = 0.0
    for n in range(1, order + 1):
        hyp, ref = [answer[i:i + n] for i in range(len(answer) - n + 1)], [reference[i:i + n] for i in range(len(reference) - n + 1)]
        counts = defaultdict(int)
        for g in ref:
            counts[g] += 1
        match = 0
        for g in hyp:
            if counts[g] > 0:
                counts[g] -= 1
                match += 1
        p, r = match / max(1, len(hyp)), match / max(1, len(ref))
        total += (1 + beta ** 2) * p * r / (beta ** 2 * r + p) if p + r else 0.0
    return 100.0 * total / order


def has_rendering(ko, trans):
    if ko in trans:
        return True
    words = [w for w in ko.split() if len(w) > 1]
    return bool(words) and all(PARTICLE.sub("", w) in trans for w in words)


def latin_leaks(row, a):
    """the English words of an answer into a language not written in Latin script"""
    tgt = row["direction"].split(">")[1]
    if "latin" in SCRIPT_OF.get(tgt, {"latin"}):
        return 0
    return len({w for w in LATIN.findall(MARK.sub(" ", a)) if w.islower()})


def measure(row, reply):
    a = reply["answer"]
    hits = [has_rendering(ko, a) for s, ko in (row.get("glossary") or []) if s in row["text"]]
    tgt = row["direction"].split(">")[1]
    counts = {k: len(rx.findall(a)) for k, rx in SCRIPT_RX.items()}
    own = SCRIPT_OF.get(tgt, {"latin"})
    marks = MARK.findall(row["text"])
    return {"finish": reply["finish"], "seconds": reply["seconds"], "reasoning_chars": len(reply["reasoning"]), "answer_chars": len(a),
            "hanzi": len(HANZI.findall(a)), "kana": len(KANA.findall(a)), "hangul": len(HANGUL.findall(a)),
            # letters of a script the target language is not written in (Latin left aside: names and brands are Latin)
            "other": sum(v for k, v in counts.items() if k not in own and k != "latin"),
            # an answer that does not even pass for the target language
            "nolang": 0 if in_language(a, tgt) else 1,
            # of the placeholders and tags an interface string has, the ones the answer lost
            "marks_lost": len([m for m in marks if m not in a]), "marks": len(marks),
            "lines_off": 0 if not marks else (0 if row["text"].count("\n") <= a.count("\n") else 1),
            # English left in a translation into a language not written in the Latin script: its lower-case words (a
            # capitalised one may be a name), the placeholders and tags apart.  A language written in Latin script
            # shares its words with an English source, and is not counted
            "latin": latin_leaks(row, a),
            "glossary": len(hits), "glossary_hit": (sum(hits) / len(hits)) if hits else None,
            "ratio": len(a) / max(1, len(row["text"])), "chrf": round(chrf(a.strip(), row["reference"]), 2), "answer": a,
            "completion_tokens": (reply["usage"] or {}).get("completion_tokens"),
            # of a long thinking its opening and its end, to see whether it wanders or repeats
            "long_think": [reply["reasoning"][:400], reply["reasoning"][-400:]] if len(reply["reasoning"]) > 12000 else None}


def foreign(r, direction):
    """the letters of the wrong script in an answer into `direction`'s language: into Korean the Hanzi and the kana,
    into Chinese the Hangul and the kana, into Japanese the Hangul, into English all three"""
    if "other" in r:
        return r["other"]
    return {"ko": r["hanzi"] + r["kana"], "zh": r["hangul"] + r["kana"], "ja": r["hangul"],
            "en": r["hanzi"] + r["kana"] + r["hangul"]}[direction.split(">")[1]]


def summarize(tag, recs):
    """by the language the answers had to come out in, whatever they were translated from or asked in"""
    by = defaultdict(list)
    for r in recs:
        by[r["direction"].split(">")[1]].append(r)
    print("== %s: %d answers" % (tag, len(recs)))
    for d in sorted(by) + ["all"]:
        v = recs if d == "all" else by[d]
        if not v:
            continue

        def mean(f):
            return sum(f(r) for r in v) / len(v)

        gh = [r["glossary_hit"] for r in v if r["glossary_hit"] is not None]
        wrong = [foreign(r, r["direction"]) for r in v]       # each answer judged as its own direction's language
        print("  into %-3s n %3d  wrong-script letters %.1f an answer (%d of %d without any)  wrong language %d  marks lost %.2f  "
              "latin leaks %.2f  glossary %.2f  chrf %.1f  think chars %.0f  stopped %d of %d  %.0f s an answer" % (
                  d, len(v), sum(wrong) / len(v), sum(1 for w in wrong if w == 0), len(v),
                  sum(r.get("nolang", 0) for r in v), mean(lambda r: r.get("marks_lost", 0)), mean(lambda r: r["latin"]),
                  (sum(gh) / len(gh)) if gh else float("nan"), mean(lambda r: r["chrf"]), mean(lambda r: r["reasoning_chars"]),
                  sum(1 for r in v if r["finish"] == "stop"), len(v), mean(lambda r: r["seconds"])))


def run(a):
    rows = [json.loads(l) for l in open(a.file, encoding="utf-8") if l.strip()]
    have = defaultdict(dict)
    if os.path.isfile(a.out):
        for l in open(a.out, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                have[d["tag"]][d["id"]] = d
    done = have[a.tag]
    todo = [r for r in rows if r["id"] not in done]
    print("%d paragraphs, %d done for %s, %d to go" % (len(rows), len(done), a.tag, len(todo)), flush=True)
    lock = threading.Lock()

    def work(row):
        src, tgt = row["direction"].split(">")
        # the request in the language the text is wanted in, as eval.jsonl has it (build_sft2.py); the first pilot's
        # rows, asked in Korean whatever the language, keep the old wording
        prompt = row.get("prompt") or "다음 %s 문단을 %s로 번역해줘.\n\n[원문]\n%s" % (LANG[src], LANG[tgt], row["text"])
        try:
            reply = ask(a.url, a.model, a.key, prompt, a.effort, a.seed_base + int(row["id"].rsplit("-", 1)[1]))
        except Exception as e:  # noqa: BLE001 - the paragraph is asked again next run
            with lock:
                print("  %s: %s" % (row["id"], str(e)[:120]), flush=True)
            return
        rec = {"tag": a.tag, "id": row["id"], "direction": row["direction"], "kind": row["kind"]}
        rec.update(measure(row, reply))
        with lock:
            done[row["id"]] = rec
            with open(a.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = len(done)
            if n % 10 == 0 or foreign(rec, row["direction"]):
                print("  %3d/%d  %s %s  wrong-script %d  glossary %s  chrf %.1f  %.0f s%s" % (
                    n, len(rows), row["direction"], rec["finish"], foreign(rec, row["direction"]),
                    "-" if rec["glossary_hit"] is None else "%.2f" % rec["glossary_hit"], rec["chrf"], rec["seconds"],
                    "" if not foreign(rec, row["direction"]) else "  <-"), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(work, todo))
    summarize(a.tag, [done[r["id"]] for r in rows if r["id"] in done])


def compare_runs(path):
    tags = defaultdict(dict)
    for l in open(path, encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            tags[d["tag"]][d["id"]] = d
    names = list(tags)
    for i, ta in enumerate(names):
        for tb in names[i + 1:]:
            ids = [k for k in tags[ta] if k in tags[tb]]
            print("==== %s -> %s on %d paragraphs" % (ta, tb, len(ids)))
            summarize(ta, [tags[ta][k] for k in ids])
            summarize(tb, [tags[tb][k] for k in ids])
            up = sum(1 for k in ids if tags[tb][k]["chrf"] > tags[ta][k]["chrf"] + 1)
            down = sum(1 for k in ids if tags[tb][k]["chrf"] < tags[ta][k]["chrf"] - 1)
            print("  chrf up by more than a point in %d paragraphs, down in %d" % (up, down))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "compare"))
    ap.add_argument("file", help="run: EVAL.jsonl, the held-out paragraphs; compare: OUT.json")
    ap.add_argument("out", nargs="?", help="run: OUT.json")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import env_paths as EP
    ap.add_argument("--url", default=os.environ.get("STRATA_URL", EP.SPARK_SERVE_URL))
    ap.add_argument("--model", default=os.environ.get("PROBE_MODEL", "qwen4-35b-a3b"))
    ap.add_argument("--key", default=os.environ.get("STRATA_KEY", ""))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seed-base", type=int, default=1000, help="a task's seed is this and its number: another base asks the same tasks again, another sample")
    a = ap.parse_args()
    if a.mode == "compare":
        compare_runs(a.file)
    elif a.out:
        run(a)
    else:
        ap.error("run needs OUT.json")


if __name__ == "__main__":
    main()
