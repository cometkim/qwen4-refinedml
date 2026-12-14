"""attractor_count.py TAG SEEDS [FILE,...] - the samples of the attractor probe (the runs under TAG-apSEED) told as
p4_loop_kinds.py tells a loop; a line a task, and the count.  The runs are read from pilot/p4/runs.jsonl and from the
files named (a probe made on the laptop's own GPU writes its own file: two servers appending to one file would break its
lines)"""
import collections
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_detail import max_run  # noqa: E402
from p4_eval import CAP, answer_of  # noqa: E402
from p4_lib import P4, jsonl  # noqa: E402

tag, seeds = sys.argv[1], sys.argv[2].split(",")
if len(seeds) == 1 and "-" in seeds[0]:                 # a range (11-22) for the seeds, or the seeds themselves
    seeds = [str(s) for s in range(int(seeds[0].split("-")[0]), int(seeds[0].split("-")[1]) + 1)]
files = [os.path.join(P4, "runs.jsonl")] + sys.argv[3:]
tags = {"%s-ap%s" % (tag, s) for s in seeds}
tasks = {r["id"]: r for r in jsonl(os.path.join(P4, "tasks_eval.jsonl"))}
runs = collections.defaultdict(list)
for f in files:
    if not os.path.isfile(f):
        continue
    for r in jsonl(f):
        if r["tag"] not in tags:
            continue
        runs[r["id"]].append(r)
lines, tot = [], collections.Counter()
for tid in sorted(runs):
    kinds = []
    for r in runs[tid]:
        text, _, think = answer_of(r)
        n = max(max_run(think)[1], max_run(text)[1])
        if n >= 20:
            k = "REPEAT x%d" % n
            tot["repetition"] += 1
        elif (r.get("reasoning_tokens") or 0) >= CAP or r.get("finish") != "stop":
            k = "CUT"
            tot["cut"] += 1
        elif n >= 5:
            k = "soft x%d" % n
            tot["soft"] += 1
        else:
            k = "ok(%d)" % len(text)
            tot["ok"] += 1
        kinds.append(k)
    lines.append("  %-10s %-24s %s" % (tag, tid, "  ".join(kinds)))
print("%-10s %d samples of %d tasks: repetition %d, cut %d, soft %d, clean %d" % (tag, sum(len(v) for v in runs.values()), len(runs), tot["repetition"], tot["cut"], tot["soft"], tot["ok"]))
print("\n".join(lines))
