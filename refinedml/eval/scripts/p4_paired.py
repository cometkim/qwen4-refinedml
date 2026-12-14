"""p4_paired.py TAG[,TAG ...] OTHER[,OTHER ...] [OTHER ...] - the held-out tasks TAG against every OTHER, task for task
(the same tasks were asked of each, once with a seed): where the two differ on a fault, and whether they may be told
apart by it - the exact McNemar test on the discordant pairs (a fault of TAG's alone against a fault of OTHER's alone)
and the difference of their rates with an interval.  A difference of 8 answers in 1,031 (1.1 % against 1.7 %) is not one
the eye should trust (the research feedback of 2026-12-08, Q5): the lines say so.  The faults are p4_eval.py score's: an
answer with letters of another script, an answer not in the target language, a loop of the reasoning, a hard one.
A side may name more tags than one - a second sample of the same tasks under another seed (TAG-s1: the orchestrator's
s1 part): every pair of tags at the same place is read, and the discordant pairs are counted together over them.  Two
seeds' pairs are not quite independent of each other (a task one model gets wrong it gets wrong on many a seed): the test
over them both is a little the readier to tell the two apart, and is read with that in mind"""
import math
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join("scripts"))
from p4_eval import score  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402

FAULTS = (("other", "letters of another script"), ("lost", "not in the target language"), ("third", "a third language"),
          ("loop", "a loop (a soft one too)"), ("hard", "a hard loop or cut"))


def mcnemar(b, c):
    """the exact two-sided McNemar p of B discordant pairs one way against C the other"""
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def main():
    mine, others = sys.argv[1].split(","), [o.split(",") for o in sys.argv[2:]]
    tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
    runs = {}
    for r in jsonl(os.path.join(P4, "runs.jsonl")):
        if r.get("ok") and r["id"] in tasks:
            runs.setdefault(r["tag"], {})[r["id"]] = r
    got = {}

    def scored(tag, i):
        if (tag, i) not in got:
            got[(tag, i)] = score(tasks[i], runs[tag][i])
        return got[(tag, i)]

    for other in others:
        name = "%s against %s" % ("/".join(mine), "/".join(other))
        table = {key: [0, 0, 0, 0] for key, _ in FAULTS}        # of each fault: mine, the other's, both, the pairs read
        for a, b in zip(mine, other):
            if a not in runs or b not in runs:
                print("%s: no run of %s under %s" % (name, "the first" if a not in runs else "the second", a if a not in runs else b))
                continue
            for i in sorted(set(runs[a]) & set(runs[b])):
                for key, _ in FAULTS:
                    x, y = bool(scored(a, i)[key]), bool(scored(b, i)[key])
                    t = table[key]
                    t[0] += x
                    t[1] += y
                    t[2] += x and y
                    t[3] += 1
        n = table["other"][3]
        if not n:
            print("%s: no task asked of both" % name)
            continue
        print("%s on %d pairs%s | a fault: each alone, both | the difference of the rates (first minus second), its 95 %% range | exact McNemar p" % (
            name, n, "" if len(mine) == 1 else " (%d seeds' samples together)" % len(mine)))
        for key, fault in FAULTS:
            mine_n, other_n, both_n = table[key][0], table[key][1], table[key][2]
            alone_mine, alone_other = mine_n - both_n, other_n - both_n
            diff = (alone_mine - alone_other) / n
            spread = 1.96 * math.sqrt(alone_mine + alone_other) / n if alone_mine + alone_other else 0.0
            print("  %-27s %s %4d (%4.1f %%), %s %4d (%4.1f %%), both %3d | %+.4f [%+.4f, %+.4f] | %.3f%s" % (
                fault, "/".join(mine), mine_n, 100.0 * mine_n / n, "/".join(other), other_n, 100.0 * other_n / n, both_n,
                diff, diff - spread, diff + spread, mcnemar(alone_mine, alone_other), "" if alone_mine + alone_other else "  (no discordant pair)"))


if __name__ == "__main__":
    main()
