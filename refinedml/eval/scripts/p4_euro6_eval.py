"""p4_euro6_eval.py --tags stock,langlock0,p4vh0,... [--runs pilot/p4/runs_euro6.jsonl] [--tasks pilot/p4/tasks_euro6_eval.jsonl]

Score held-out tasks for the 6 EuroLangLock non-English European languages (nl, pl, cs, sv, el, uk):
  - single-turn mixing: other-script runs, not-in-target, third-language, English leaks (for el, uk)
  - translation chrF against teacher reference (trans, instr)
  - loops: exact repetition (rep>=5 / rep>=20), hesitation loops, cuts
  - multi-turn: turns not in target, third-language turns, looping conversations
  - per-language breakdown table (nl, pl, cs, sv, el, uk + en/CJK bidirectional targets)
"""
import argparse
import collections
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_eval import score  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402
from p4_toolbatch_eval import hesitation_loop  # noqa: E402

EURO6 = ("nl", "pl", "cs", "sv", "el", "uk")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--tasks", default=os.path.join(P4, "tasks_euro6_eval.jsonl"))
    ap.add_argument("--runs", default=os.path.join(P4, "runs_euro6.jsonl"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tasks = {r["id"]: r for r in jsonl(a.tasks)}
    runs = jsonl(a.runs)
    tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"Euro6 held-out evaluation ({len(tasks)} tasks: nl, pl, cs, sv, el, uk + bidirectional)")
    emit(f"{'tag':14s} {'n':>4s} {'1t_oth':>7s} {'1t_lost':>7s} {'1t_3rd':>7s} {'tr_chrf':>8s} {'in_chrf':>8s} {'loops':>6s} {'hesit':>6s} {'mt_lost':>8s} {'rtok_m':>7s}")

    by_tag_lang = {}
    for tag in tags:
        rs = [r for r in runs if r.get("tag") == tag and r["id"] in tasks]
        if not rs:
            emit(f"{tag:14s}   (no runs)")
            continue
        single = []
        multi = []
        hesit = 0
        lang_buckets = collections.defaultdict(list)
        for r in rs:
            t = tasks[r["id"]]
            m = score(t, r)
            all_think = "\n".join(x.get("think") or "" for x in r.get("turns", []) if x.get("role") == "assistant")
            h_flag, _, _ = hesitation_loop(all_think)
            if h_flag:
                hesit += 1
            if t["kind"] == "multi":
                multi.append(m)
            else:
                single.append(m)
                lang_buckets[t["tgt"]].append(m)
        by_tag_lang[tag] = lang_buckets
        n1 = len(single)
        oth = sum(1 for x in single if x.get("other"))
        lost = sum(1 for x in single if x.get("lost"))
        third = sum(1 for x in single if x.get("third"))
        tr_c = [x["chrf"] for x in single if x["kind"] == "trans" and x.get("chrf") is not None]
        in_c = [x["chrf"] for x in single if x["kind"] == "instr" and x.get("chrf") is not None]
        lps = sum(1 for x in single + multi if x.get("loop"))
        mt_turns = [y for x in multi for y in x.get("turns", [])]
        mt_lost = sum(1 for y in mt_turns if y.get("lost"))
        rtoks = [x.get("rtok") or 0 for x in single]
        emit(
            f"{tag:14s} {len(rs):4d} {oth:3d}/{n1:<3d} {lost:3d}/{n1:<3d} {third:3d}/{n1:<3d} "
            f"{(sum(tr_c)/len(tr_c) if tr_c else 0):8.1f} {(sum(in_c)/len(in_c) if in_c else 0):8.1f} "
            f"{lps:6d} {hesit:6d} {mt_lost:3d}/{len(mt_turns):<4d} {int(statistics.median(rtoks)) if rtoks else 0:7d}"
        )

    emit("\nPer-target-language single-turn breakdown (other-script / not-in-target / third-lang / trans-chrF):")
    all_langs = list(EURO6) + sorted({lg for b in by_tag_lang.values() for lg in b if lg not in EURO6})
    hdr = f"{'lang':6s} " + "  ".join(f"{t:22s}" for t in tags)
    emit(hdr)
    for lg in all_langs:
        row = [f"{lg:6s}"]
        for t in tags:
            xs = by_tag_lang.get(t, {}).get(lg, [])
            if not xs:
                row.append(f"{'-':22s}")
                continue
            o = sum(1 for x in xs if x.get("other"))
            l = sum(1 for x in xs if x.get("lost"))
            th = sum(1 for x in xs if x.get("third"))
            tc = [x["chrf"] for x in xs if x["kind"] == "trans" and x.get("chrf") is not None]
            cs = f"{sum(tc)/len(tc):4.1f}" if tc else "  - "
            row.append(f"{len(xs):2d}| {o:2d}/{l:2d}/{th:2d} chrf {cs} ")
        emit(" ".join(row))

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
