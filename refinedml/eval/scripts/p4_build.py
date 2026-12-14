"""p4_build.py [--tag stock] [--val 48] - the training lines of the fourth pilot out of the tasks, the student's drafts
(pilot/p4/drafts.jsonl, the tag) and the teacher's reviews of them (pilot/p4/reviews.jsonl): what the student wrote, with
the teacher's corrections, in its own structure.  -> pilot/p4/sft/train.jsonl and val.jsonl

    {"id", "group", "effort", "tools", "history": "keep" | "drop", "turns": [user, assistant {"think", "answer", "tool_calls"}, tool, ...]}

A draft the teacher could not make stand is left out, except a batch whose JSON was not the format: there the file is
written from her own translations.  history "keep": the reasoning of the earlier assistant turns stays in the context
and every assistant turn is learned; "drop": the context is as a client gives it back, without reasoning, and the last
turn only is learned - half the conversations each."""
import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_lib import NAME, P4, foreign, jsonl, script_ok, write_jsonl  # noqa: E402

FENCE = re.compile(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", re.S)
DONE = {"ko": "%s 파일을 썼어요.", "ja": "%s を書き込みました。", "zh": "已写入 %s。", "es": "He escrito %s.", "fr": "J'ai écrit %s.", "de": "%s wurde geschrieben.",
        "pt": "Gravei %s.", "it": "Ho scritto %s.", "ru": "Файл %s записан.", "ar": "تمت كتابة %s.", "hi": "%s लिख दिया गया।", "th": "เขียน %s แล้ว",
        "vi": "Đã ghi %s.", "id": "%s sudah ditulis.", "tr": "%s yazıldı.", "en": "Wrote %s.",
        "nl": "%s is opgeslagen.", "pl": "Zapisano plik %s.", "cs": "Soubor %s byl zapsán.", "sv": "Filen %s har sparats.",
        "el": "Το αρχείο %s γράφτηκε.", "uk": "Файл %s записано."}


def json_in(text):
    """the first JSON array or object in a text, in a fence or bare"""
    t = (text or "").strip()
    m = FENCE.search(t)
    for cand in ([m.group(1)] if m else []) + [t[t.find("["): t.rfind("]") + 1] if "[" in t else t[t.find("{"): t.rfind("}") + 1]]:
        try:
            return json.loads(cand)
        except (ValueError, TypeError):
            continue
    return None


def dests(obj, fmt):
    """the translations in the model's JSON, a list; None when the shape is not the format's"""
    if obj is None:
        return None
    if fmt == "A":
        return [x.get("dest") if isinstance(x, dict) else None for x in obj] if isinstance(obj, list) else None
    if fmt == "B":
        return list(obj.values()) if isinstance(obj, dict) else None
    return list(obj) if isinstance(obj, list) else None


def rebuild(fmt, ref, dests, model_obj):
    """the JSON as the model shaped it (its ids, its keys), with the corrected translations"""
    if fmt == "A":
        ids = [x.get("id") for x in model_obj] if isinstance(model_obj, list) and len(model_obj) == len(ref) else [it["id"] for it in ref]
        return [{"id": k, "src": it["src"], "dest": d.strip()} for k, it, d in zip(ids, ref, dests)]
    if fmt == "B":
        keys = list(model_obj.keys()) if isinstance(model_obj, dict) and len(model_obj) == len(ref) else [it["id"] for it in ref]
        return {k: d.strip() for k, d in zip(keys, dests)}
    return [d.strip() for d in dests]


def build_batch(task, draft, review):
    fmt, ref, turn = task["ref"]["format"], task["ref"]["items"], draft["turns"]
    call = next((c for x in turn if x["role"] == "assistant" for c in x.get("tool_calls") or []), None)
    fresh = review is None or not review.get("ok")
    if fresh:                        # the model's JSON was not the format: the file is written from the teacher's translations
        items = [it["dest"] for it in ref]
        think = "Translate the %d strings into %s as the request asks; ids, keys, placeholders and tags stay. Write the file with the Write tool." % (
            len(ref), NAME[task["tgt"]])
        path = task["ref"]["path"]
    else:
        text = call["arguments"].get("content", "") if call else turn[1]["answer"]
        edits = dict(review["edits"])
        got = dests(json_in(text), fmt) or []
        items = [(edits.get(i) or (got[i] if i < len(got) and got[i] else None) or it["dest"]).strip() for i, it in enumerate(ref)]
        think, path = review["think"], (call["arguments"].get("path") if call else task["ref"]["path"])
    obj = rebuild(fmt, ref, items, None if fresh else json_in(call["arguments"].get("content", "") if call else turn[1]["answer"]))
    content = json.dumps(obj, ensure_ascii=False, indent=1)
    if call or fresh:
        tool_turn = {"role": "assistant", "think": think, "answer": "",
                     "tool_calls": [{"name": "Write", "arguments": {"path": path, "content": content}, "id": "call_0"}]}
        result = {"role": "tool", "tool_call_id": "call_0", "content": "The file %s was written (%d characters)." % (path, len(content))}
        final = next((x for x in reversed(turn) if x["role"] == "assistant" and not x.get("tool_calls")), None)
        ok_final = final and not fresh and (final.get("answer") or "").strip() and foreign(final["answer"], task["req"]) == 0 \
            and script_ok(final["answer"], task["req"]) and len(final["answer"]) < 1500 and (final.get("think") or "").strip()
        last = {"role": "assistant", "think": final["think"], "answer": final["answer"].strip(), "tool_calls": []} if ok_final else \
            {"role": "assistant", "think": "The file is written; say so in a sentence.", "answer": DONE.get(task["req"], "Wrote %s.") % path, "tool_calls": []}
        return {"id": task["id"], "group": "batch-%s-tool" % task["case"], "effort": task["effort"], "tools": True, "history": "keep", "fresh": fresh,
                "turns": [turn[0], tool_turn, result, last]}
    answer = turn[1]["answer"]
    m = FENCE.search(answer)
    text = answer[:m.start(1)] + content + answer[m.end(1):] if m else "```json" + chr(10) + content + chr(10) + "```"
    return {"id": task["id"], "group": "batch-" + task["case"], "effort": task["effort"], "tools": True, "history": "keep", "fresh": fresh,
            "turns": [turn[0], {"role": "assistant", "think": think, "answer": text.strip(), "tool_calls": []}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="stock")
    ap.add_argument("--val", type=int, default=48)
    ap.add_argument("--tasks", default=os.path.join(P4, "tasks_train.jsonl"))
    ap.add_argument("--drafts", default=os.path.join(P4, "drafts.jsonl"))
    ap.add_argument("--reviews", default=os.path.join(P4, "reviews.jsonl"))
    ap.add_argument("--out", default=os.path.join(P4, "sft"))
    a = ap.parse_args()
    rng = random.Random(5)
    tasks = {r["id"]: r for r in jsonl(a.tasks)}
    drafts = {r["id"]: r for r in jsonl(a.drafts) if r.get("tag") == a.tag and r.get("ok")}
    reviews = {r["id"]: r for r in jsonl(a.reviews) if r.get("tag") == a.tag}
    out, left = [], collections.Counter()
    for tid, t in tasks.items():
        k = t["kind"]
        if k == "anchor":
            out.append({"id": tid, "group": "anchor-" + t["case"], "effort": t["effort"], "tools": False, "history": "keep",
                        "turns": [t["turns"][0], {"role": "assistant", "think": t["ref"]["think"], "answer": t["ref"]["answer"], "tool_calls": []}]})
            continue
        d, rv = drafts.get(tid), reviews.get(tid)
        if not d:
            left["no draft"] += 1
            continue
        if k == "batch":
            out.append(build_batch(t, d, rv))
            continue
        if not rv or not rv.get("ok"):
            left["review failed"] += 1
            continue
        if k == "multi":
            users = [x for x in t["turns"] if x["role"] == "user"]
            turns = []
            for u, r in zip(users, rv["turns"]):
                turns += [u, {"role": "assistant", "think": r["think"], "answer": r["answer"], "tool_calls": [], "issues": r.get("issues") or []}]   # the teacher's issues ride along (a measure, a weight to come)
            out.append({"id": tid, "group": "multi", "effort": t["effort"], "tools": False, "history": "keep" if rng.random() < 0.5 else "drop", "turns": turns})
            continue
        out.append({"id": tid, "group": "%s-%s" % (k, t.get("case") or ""), "effort": d["effort"], "tools": False, "history": "keep",
                    "turns": [t["turns"][0], {"role": "assistant", "think": rv["think"], "answer": rv["answer"], "tool_calls": [], "issues": rv.get("issues") or []}]})
    rng.shuffle(out)
    os.makedirs(a.out, exist_ok=True)
    write_jsonl(os.path.join(a.out, "val.jsonl"), out[: a.val])
    write_jsonl(os.path.join(a.out, "train.jsonl"), out[a.val:])
    kinds, chars = collections.Counter(), collections.Counter()
    for r in out:
        kinds[r["group"].split("-")[0]] += 1
        chars[r["group"].split("-")[0]] += sum(len(x.get("content", "")) + len(x.get("answer", "")) + len(x.get("think", "")) for x in r["turns"])
    print("lines %d: %s" % (len(out), dict(kinds)))
    print("characters by kind, in thousands (about a token for three): %s" % {k: v // 1000 for k, v in chars.items()})
    print("left out %s | batches written from the teacher's translations %d | effort %s" % (
        dict(left), sum(1 for r in out if r.get("fresh")), dict(collections.Counter(r["effort"] for r in out))))


if __name__ == "__main__":
    main()
