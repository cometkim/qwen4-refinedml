"""humaneval.py TAG [--effort high|low|off] [--workers 8] [--limit N] - HumanEval (164 Python functions, openai/openai_humaneval)
on the model the Strata server at 8095 serves: the complete function asked in one code block, then run against the
problem's tests - each in a fresh temporary directory of its own, with this Python in isolated mode (-I) and a time
limit, since it is code a model wrote.  A check that the base model's coding is intact when it is trained (the fourth
pilot's goal 7).  -> records/humaneval-TAG.json; one line: pass@1, the tokens, the reasonings that ran into a loop.

    The data: HUMANEVAL_DATA (default <DATASETS_DIR>/humaneval/humaneval.jsonl), fetched there the first time."""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import env_paths as EP  # noqa: E402
import quality_eval as qe  # noqa: E402

DATA = Path(EP.HUMANEVAL_DATA)
FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def load():
    if not DATA.is_file():
        from datasets import load_dataset
        DATA.parent.mkdir(parents=True, exist_ok=True)
        rows = list(load_dataset("openai/openai_humaneval", split="test"))
        DATA.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]


def code_of(answer):
    """the function out of the answer: the last Python block that has a def, else from the first def on"""
    blocks = [b for b in FENCE.findall(answer or "") if re.search(r"^\s*def\s+\w+", b, re.M)]
    if blocks:
        return blocks[-1]
    at = re.search(r"(?m)^\s*def\s+\w+", answer or "")
    return answer[at.start():] if at else None


def repeats(think, words=6, times=20):
    ws = think.split()
    seen = collections.Counter(" ".join(ws[i:i + words]) for i in range(max(0, len(ws) - words)))
    return seen.most_common(1)[0][1] if seen else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--base", default=EP.STUDENT_URL)
    a = ap.parse_args()
    rows = load()[: a.limit or None]
    model = json.loads(urllib.request.urlopen(a.base + "/v1/models", timeout=10).read().decode("utf-8"))["data"][0]["id"]
    t0 = time.time()

    def one(item):
        ask = "Complete the Python function so that it passes its tests. Reply with the complete function in one ```python code block and nothing else.\n\n" + item["prompt"]
        out = qe.chat(a.base, model, [{"role": "user", "content": ask}], a.effort, 16384, {"temperature": 0.0})
        code = code_of(out.get("answer") or "")
        rec = {"task_id": item["task_id"], "ok": False, "why": out.get("error") or ("no function in the answer" if not code else None),
               "tokens": out.get("completion_tokens"), "rep": repeats(out.get("reasoning") or ""), "finish": out.get("finish")}
        if code:
            # the model's code and the problem's tests in a directory of their own, run with this Python in isolated mode
            with tempfile.TemporaryDirectory(prefix="humaneval-") as d:
                path = os.path.join(d, "solution.py")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(code + "\n\n" + item["test"] + "\n\nimport sys\ntry:\n    candidate = %s\n    check(candidate)\nexcept BaseException as e:\n"
                             "    print('FAILED', type(e).__name__, str(e)[:120])\n    sys.exit(1)\nprint('PASSED')\n" % item["entry_point"])
                try:
                    run = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=30)
                    rec["ok"] = run.returncode == 0 and "PASSED" in run.stdout
                    if not rec["ok"]:
                        rec["why"] = (run.stdout.strip().splitlines() or [""])[-1][:160] or ("exit %d" % run.returncode)
                except subprocess.TimeoutExpired:
                    rec["why"] = "time limit"
        return rec

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(one, rows))
    passed = sum(r["ok"] for r in results)
    tokens = [r["tokens"] or 0 for r in results]
    print("%s: HumanEval pass@1 %d/%d (effort %s) | completion tokens median %d, largest %d | reasonings with a run of six words 20 times or more: %d | %.0f s" % (
        model, passed, len(results), a.effort, sorted(tokens)[len(tokens) // 2], max(tokens or [0]), sum(r["rep"] >= 20 for r in results), time.time() - t0))
    rec_dir = Path(EP.RECORDS_DIR)
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / ("humaneval-%s.json" % a.tag)).write_text(json.dumps(
        {"model": model, "effort": a.effort, "passed": passed, "n": len(results), "rows": results}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
