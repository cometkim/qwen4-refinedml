"""mmlu2.py TAG - the quality harness's 300-question MMLU sample (thinking off, greedy) with a second ask: an answer that
carries no letter is asked again as 'a single letter and nothing else'.  Reports the letter-only score, how many answers
needed the second ask, and the score with the second answers counted."""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_paths as EP  # noqa: E402
import quality_eval as qe  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("tag", nargs="?", default="student")
ap.add_argument("--workers", type=int, default=8)
_args = ap.parse_args()
tag = _args.tag
base = EP.STUDENT_URL
model = EP.STUDENT_MODEL
try:
    model = json.load(urllib.request.urlopen(base.rstrip("/") + "/v1/models", timeout=10))["data"][0]["id"]
except Exception:
    pass
items = qe.load_prompts()[2]
AGAIN = "\n\nRespond with a single letter (A, B, C or D) and nothing else."
t0 = time.time()


def one(item):
    first = qe.chat(base, model, [{"role": "user", "content": item["prompt"]}], "off", 64, {"temperature": 0.0})
    row = {"gold": item["gold"], "first": first["answer"], "second": None}
    letter = qe.grade_letter(first["answer"])
    if letter is None and not first.get("error"):
        retry_cap = 48 if os.environ.get("OFF_EFFORT_OVERRIDE", "").strip() else 8
        second = qe.chat(base, model, [{"role": "user", "content": item["prompt"] + AGAIN}], "off", retry_cap, {"temperature": 0.0})
        row["second"] = second["answer"]
        letter = qe.grade_letter(second["answer"])
    row["letter"] = letter
    return row


with ThreadPoolExecutor(max_workers=max(1, _args.workers)) as pool:
    rows = list(pool.map(one, items))
first_right = sum(1 for r in rows if qe.grade_letter(r["first"]) == r["gold"])
again = sum(1 for r in rows if r["second"] is not None)
total_right = sum(1 for r in rows if r["letter"] == r["gold"])
print("%s: MMLU letter-only %d/300 | needed the second ask %d, of those right %d | with the second answers %d/300 | %.0f s" % (
    model, first_right, again, total_right - first_right, total_right, time.time() - t0))
rec_dir = Path(EP.RECORDS_DIR)
rec_dir.mkdir(parents=True, exist_ok=True)
(rec_dir / ("mmlu2-%s.json" % tag)).write_text(json.dumps({"model": model, "first_right": first_right, "again": again, "total_right": total_right, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
