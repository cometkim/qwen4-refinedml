"""ib_predict.py BENCH TAG [--effort off|high|low] [--temperature T] [--max-tokens N] [--workers 12] [--limit N]

The final translation of a benchmark's every input (pilot/ibench/BENCH/inputs.jsonl, as the teacher's own
prepare_inputs.py wrote them: an id and the messages), asked of the Strata server at STRATA_URL the way the benchmark
says: only the messages go to the model, the answer's text is the prediction.  --effort off is the recipe the
Index-Translate models were scored with (no reasoning, temperature 0, 2,048 output tokens at most); a thinking setting
sends the model's own sampling (temperature 0.6, top_p 0.95) and room for a whole thought.
-> pilot/ibench/BENCH/pred.TAG.jsonl {"case_id" | "sentence_id", "prediction"}; the whole replies, reasoning
included, in runs.TAG.jsonl.  What is in them for an id stays."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_paths import PILOT_DIR  # noqa: E402
from p4_lib import jsonl, log, poolmap, student, write_jsonl  # noqa: E402

ROOT = os.path.join(PILOT_DIR, "ibench")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench")
    ap.add_argument("tag")
    ap.add_argument("--effort", default="off")
    ap.add_argument("--temperature", type=float, help="default: 0 without thinking, 0.6 with it")
    ap.add_argument("--max-tokens", type=int, help="default: 2048 without thinking, 16384 with it")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, help="only the first N inputs")
    ap.add_argument("--recipe", default="", help="default: the model's own non-thinking recipe (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5) under TAG-nd, instead of the benchmark's greedy")
    ap.add_argument("--inputs", help="another inputs file (pilot/ibench/BENCH/inputs.sub.jsonl: a stride through the benchmark, scored with --data-file)")
    ap.add_argument("--shard", default="", help="optional interleaved shard spec I/N (1-based, e.g. 1/2, 2/2); writes pred.<tag>.sIofN.jsonl for race-free parallel runs")
    a = ap.parse_args()
    if a.recipe == "default" and a.effort == "off":      # as the benchmark says of systems that are not its own: their default recipe
        import p4_lib
        p4_lib.EXTRA.update({"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        a.tag = a.tag if a.tag.endswith("-nd") else a.tag + "-nd"
    thinking = a.effort != "off"
    temp = a.temperature if a.temperature is not None else (0.6 if thinking else (0.7 if a.recipe == "default" else 0.0))
    cap = a.max_tokens or (16384 if thinking else {"insttrans": 8192}.get(a.bench, 2048))     # InstTrans: novels and books run past 2,048
    key = "sentence_id" if a.bench == "meme" else "case_id"
    rows = jsonl(a.inputs or os.path.join(ROOT, a.bench, "inputs.jsonl"))
    if a.limit:
        rows = rows[: a.limit]
    merged_pred_path = os.path.join(ROOT, a.bench, "pred.%s.jsonl" % a.tag)
    shard_suffix = ""
    if a.shard:
        parts = a.shard.split("/")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise SystemExit(f"invalid --shard {a.shard!r}; expected 1-based I/N (e.g. 1/2)")
        s_idx, s_cnt = int(parts[0]), int(parts[1])
        if s_idx < 1 or s_idx > s_cnt:
            raise SystemExit(f"invalid --shard {a.shard!r}; require 1 <= I <= N")
        rows = [r for i, r in enumerate(rows) if i % s_cnt == (s_idx - 1)]
        shard_suffix = f".s{s_idx}of{s_cnt}"
    pred_path = os.path.join(ROOT, a.bench, "pred.%s%s.jsonl" % (a.tag, shard_suffix))
    run_path = os.path.join(ROOT, a.bench, "runs.%s%s.jsonl" % (a.tag, shard_suffix))
    have = {r[key] for r in jsonl(pred_path)}
    if shard_suffix:
        have |= {r[key] for r in jsonl(merged_pred_path)}
    todo = [r for r in rows if r[key] not in have]
    log("%s/%s%s: %d inputs to ask (%d there already), thinking %s, temperature %.2f, %d tokens at most" % (a.bench, a.tag, shard_suffix, len(todo), len(have), a.effort, temp, cap))
    n, t0 = [0], time.time()
    lock = __import__("threading").Lock()

    def work(r):
        try:
            reply = student(r["messages"], effort=a.effort, temperature=temp, max_tokens=cap)
        except Exception as e:  # noqa: BLE001 - left out, asked again next run
            log("  %s: %s" % (r[key], str(e)[:160]))
            return None
        return {key: r[key], "prediction": reply["answer"].strip()}, {"id": r[key], "tag": a.tag, "think": reply["think"], "answer": reply["answer"],
                                                                        "finish": reply["finish"], "reasoning_tokens": reply["reasoning_tokens"], "completion_tokens": reply["completion_tokens"]}

    for got in poolmap(work, todo, a.workers):
        if got is None:
            continue
        with lock:
            jsonl(pred_path, [got[0]])
            jsonl(run_path, [got[1]])
        n[0] += 1
        if n[0] % 500 == 0:
            log("  %d/%d  %.0f s" % (n[0], len(todo), time.time() - t0))
    runs = [r for r in jsonl(run_path) if r["tag"] == a.tag]
    cut = sum(1 for r in runs if r["finish"] in ("length", "loop_abort"))
    empty = sum(1 for r in jsonl(pred_path) if not r["prediction"])
    log("%s/%s: %d asked in %.0f s; %d of %d predictions empty, %d replies cut at the limit" % (a.bench, a.tag, n[0], time.time() - t0, empty, len(jsonl(pred_path)), cut))


if __name__ == "__main__":
    main()
