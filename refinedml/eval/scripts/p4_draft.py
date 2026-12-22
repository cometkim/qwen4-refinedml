"""p4_draft.py TASKS.jsonl OUT.jsonl --tag TAG [--split train,eval] [--kinds trans,instr,...] [--workers 4] [--limit N]

The student's draft of every task of the file, asked of the Strata server at STRATA_URL (the original Qwen4-35B-A3B as
served; later a variant under test, under another tag): the training drafts of the student as it is, and the runs of the
held-out tasks against whatever model is up.  What is in OUT for an id stays.

A conversation's later turns are asked with the earlier assistant turns as a client gives them back: the answers
without the reasoning.  A task with tools gets the Write tool; when the model calls it, the file is written under
pilot/p4/sandbox and the model is given the result and asked to go on (up to three calls).

    {"id", "tag", "kind", "split", "effort", "turns": [user, assistant {"think", "answer", "tool_calls"}, tool, ...],
     "calls": how many requests the task took, "seconds", "reasoning_tokens", "completion_tokens", "finish"}"""
import argparse
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_lib import P4, WRITE, jsonl, log, messages_of, parse_tool_calls, poolmap, student, tool_call_text, write_jsonl  # noqa: E402

SANDBOX = os.path.join(P4, "sandbox")


def do_write(call):
    """the Write tool done for the model: the file under the sandbox, and what the tool answers"""
    path = str(call["arguments"].get("path", "")).replace("\\", "/")
    path = "/".join(p for p in path.split("/") if p not in ("", ".", "..") and not p.endswith(":"))
    content = call["arguments"].get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    if not path:
        return "Write failed: no path was given."
    full = os.path.join(SANDBOX, *path.split("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    return "The file %s was written (%d characters)." % (path, len(content))


def ask_task(task, tag, seed):
    t0 = time.time()
    tools = [WRITE] if task.get("tools") else None
    effort = task["effort"]
    conv, calls, rt, ct, finish = [], 0, 0, 0, None
    aborted = False
    user_turns = [t for t in task["turns"] if t["role"] == "user"]
    for k, u in enumerate(user_turns):
        conv.append(dict(u))
        for _round in range(4):
            reply = student(messages_of(conv), effort=effort, seed=(seed + 97 * k + 7 * _round) % 2 ** 31, temperature=0.7, max_tokens=16384, tools=tools)
            calls += 1
            rt += reply["reasoning_tokens"] or 0
            ct += reply["completion_tokens"] or 0
            finish = reply["finish"]
            tc = reply["tool_calls"]
            if tools and not tc and "<tool_call>" in reply["answer"]:     # a server that leaves the call in the text
                tc = parse_tool_calls(reply["answer"])
                reply["answer"] = re.sub(r"<tool_call>.*?</tool_call>", "", reply["answer"], flags=re.S)
            conv.append({"role": "assistant", "think": reply["think"], "answer": reply["answer"].strip(), "tool_calls": tc})
            if finish == "loop_abort":
                aborted = True
                break
            if not tc:
                break
            for c in tc:
                conv.append({"role": "tool", "tool_call_id": c["id"], "content": do_write(c) if c["name"] == "Write" else "Unknown tool: %s" % c["name"]})
        if aborted:
            break
    return {"id": task["id"], "tag": tag, "kind": task["kind"], "split": task.get("split"), "effort": effort, "turns": conv, "calls": calls,
            "seconds": round(time.time() - t0, 1), "reasoning_tokens": rt, "completion_tokens": ct, "finish": finish, "ok": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks")
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="train,eval")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed-base", type=int, default=0, help="added to every task's seed: another sample of the same tasks under another tag")
    a = ap.parse_args()
    global SANDBOX
    stem = os.path.splitext(os.path.basename(a.out))[0]
    SANDBOX = os.path.join(P4, f"sandbox_{stem}_{os.getpid()}")
    if os.path.isdir(SANDBOX):
        shutil.rmtree(SANDBOX)
    try:
        _run_main(a)
    finally:
        shutil.rmtree(SANDBOX, ignore_errors=True)


def _run_main(a):
    rows = jsonl(a.tasks)
    by = {r["id"]: r for r in rows}

    def asked(r):
        return [x["content"] for x in r["turns"] if x["role"] == "user"]

    old = jsonl(a.out)
    stale = [r for r in old if r.get("tag") == a.tag and r["id"] in by and asked(r) != asked(by[r["id"]])]
    if stale:                            # runs of an earlier form of their tasks (a task changed since): asked again
        write_jsonl(a.out, [r for r in old if r not in stale])
        log("dropped %d runs made of an earlier form of their tasks" % len(stale))
    have = {r["id"] for r in jsonl(a.out) if r.get("tag") == a.tag}
    splits, kinds = a.split.split(","), [k for k in a.kinds.split(",") if k]
    todo = [r for r in rows if r["id"] not in have and r["kind"] != "anchor" and r["split"] in splits and (not kinds or r["kind"] in kinds)]
    if a.limit:
        todo = todo[: a.limit]
    log("%s: %d tasks to ask (%d there already)" % (a.tag, len(todo), len(have)))
    n = [0]
    t0 = time.time()

    def work(task):
        seed = (sum((i + 1) * ord(c) for i, c in enumerate(task["id"])) + a.seed_base * 7919) % 999983
        try:
            rec = ask_task(task, a.tag, seed)
        except Exception as e:  # noqa: BLE001 - left out, asked again next run
            log("  %s: %s" % (task["id"], str(e)[:160]))
            return None
        return rec

    for rec in poolmap(work, todo, a.workers):
        if rec is None:
            continue
        jsonl(a.out, [rec])
        n[0] += 1
        if n[0] % 50 == 0:
            log("  %d/%d  %.0f s" % (n[0], len(todo), time.time() - t0))
    log("%s: %d asked in %.0f s" % (a.tag, n[0], time.time() - t0))


if __name__ == "__main__":
    main()
