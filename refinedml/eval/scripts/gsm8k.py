"""gsm8k.py TAG [--effort high|low|off] [--workers 8] [--skip-everyday]

Runs the 40-item GSM8K regression check (`openai/gsm8k` test[:40]) and the 16-item
everyday thinking-length check, writing `<RECORDS_DIR>/think-<TAG>.json` in the exact
schema read by `p4_goals_table.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_paths as EP  # noqa: E402
import quality_eval as qe  # noqa: E402

EVERYDAY_PROMPTS: list[str] = [
    "Write a paragraph about weddings",
    "Create a database for a company's contacts.",
    "Find two synonyms for the term 'astute'",
    "Name a holiday celebrated in Asia",
    "Trace the evolution of computer technology.",
    "Explain an algorithm for solving the problem of sorting an array of numbers in order from least to greatest.",
    "Formulate a hypothesis about the following situation: A sink is overflowing.",
    "Compose a song about how plants need sunlight to survive.",
    "Create a list of five famous people from the 20th century and provide a brief description of each one.",
    "Suggest a creative way to serve ice cream for a children's party.",
    "List 3 technologies that have been popular in 2020",
    'Identify the locations mentioned in the lyrics of the song "Hotel California".',
    "Generate 2 questions on the topic of python programming",
    "Arrange these words in alphabetical order: apples, birds, monkeys",
    "Provide an example of a positive and a negative impact of technology on society.",
    "Estimate how many days it would take to reach Mars from Earth.",
]

_HASH_NUM_RX = re.compile(r"####\s*\$?(-?\d[\d,]*(?:\.\d+)?)")
_NUM_RX = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def grade_gsm8k(answer: str | None, gold: str) -> bool:
    if not answer:
        return False
    m = _HASH_NUM_RX.findall(answer)
    cand = m[-1] if m else ""
    if not cand:
        nums = _NUM_RX.findall(answer)
        cand = nums[-1] if nums else ""
    if not cand:
        return False
    try:
        return abs(float(cand.replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return cand.replace(",", "").strip() == gold.replace(",", "").strip()


def _thinking_tokens(res: dict) -> int:
    rt = int(res.get("reasoning_tokens") or 0)
    if rt > 0:
        return rt
    txt = res.get("reasoning") or ""
    return max(0, len(txt.split())) if txt else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base", default=EP.STUDENT_URL)
    ap.add_argument("--skip-everyday", action="store_true")
    a = ap.parse_args()

    model = EP.STUDENT_MODEL
    try:
        model = json.loads(urllib.request.urlopen(a.base.rstrip("/") + "/v1/models", timeout=10).read().decode("utf-8"))[
            "data"
        ][0]["id"]
    except Exception:
        pass

    gsm_items = qe.load_prompts()[3]
    t0 = time.time()

    def run_gsm(item: dict[str, str]) -> dict:
        out = qe.chat(a.base, model, [{"role": "user", "content": item["prompt"]}], a.effort, 4096, {"temperature": 0.0})
        return {
            "right": grade_gsm8k(out.get("answer"), item["gold"]),
            "error": bool(out.get("error")),
            "unfinished": out.get("finish") in ("length", "loop_abort"),
            "thinking": _thinking_tokens(out),
        }

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        gsm_rows = list(pool.map(run_gsm, gsm_items))
    gsm_sec = round(time.time() - t0)
    gsm_thinks = [r["thinking"] for r in gsm_rows]
    gsm_summary = {
        "right": sum(1 for r in gsm_rows if r["right"]),
        "n": len(gsm_rows),
        "errors": sum(1 for r in gsm_rows if r["error"]),
        "unfinished": sum(1 for r in gsm_rows if r["unfinished"]),
        "thinking_median": int(statistics.median(gsm_thinks)) if gsm_thinks else 0,
        "thinking_max": max(gsm_thinks, default=0),
        "seconds": gsm_sec,
    }
    print(
        f"gsm8k: {gsm_summary['right']}/{gsm_summary['n']} right, {gsm_summary['unfinished']} unfinished, "
        f"{gsm_summary['errors']} errors | thinking tokens median {gsm_summary['thinking_median']}, "
        f"max {gsm_summary['thinking_max']} | {gsm_sec} s",
        flush=True,
    )

    payload: dict = {"model": model, "gsm8k": gsm_summary}
    if not a.skip_everyday:
        t1 = time.time()

        def run_ev(prompt: str) -> dict:
            out = qe.chat(a.base, model, [{"role": "user", "content": prompt}], a.effort, 4096, {"temperature": 0.0})
            ans = out.get("answer") or ""
            return {
                "prompt": prompt,
                "thinking": _thinking_tokens(out),
                "answer_chars": len(ans),
                "error": bool(out.get("error")),
                "unfinished": out.get("finish") in ("length", "loop_abort"),
            }

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            ev_rows = list(pool.map(run_ev, EVERYDAY_PROMPTS))
        ev_sec = round(time.time() - t1)
        ev_thinks = [r["thinking"] for r in ev_rows]
        ev_summary = {
            "n": len(ev_rows),
            "errors": sum(1 for r in ev_rows if r["error"]),
            "unfinished": sum(1 for r in ev_rows if r["unfinished"]),
            "thinking_median": int(statistics.median(ev_thinks)) if ev_thinks else 0,
            "thinking_mean": int(round(statistics.mean(ev_thinks))) if ev_thinks else 0,
            "thinking_max": max(ev_thinks, default=0),
            "empty_answers": sum(1 for r in ev_rows if r["answer_chars"] == 0),
            "seconds": ev_sec,
            "rows": [
                {"prompt": r["prompt"], "thinking": r["thinking"], "answer_chars": r["answer_chars"]} for r in ev_rows
            ],
        }
        payload["everyday"] = ev_summary
        print(
            f"everyday thinking: {ev_summary['n']} requests, thinking tokens median {ev_summary['thinking_median']}, "
            f"mean {ev_summary['thinking_mean']}, max {ev_summary['thinking_max']} | "
            f"unfinished {ev_summary['unfinished']}, empty answers {ev_summary['empty_answers']}, "
            f"errors {ev_summary['errors']} | {ev_sec} s",
            flush=True,
        )

    rec_dir = Path(EP.RECORDS_DIR)
    rec_dir.mkdir(parents=True, exist_ok=True)
    out_path = rec_dir / f"think-{a.tag}.json"
    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
