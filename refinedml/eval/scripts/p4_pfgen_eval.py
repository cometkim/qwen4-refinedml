"""p4_pfgen_eval.py --run TAG [--pfgen] [--jaclean-dev] [--trials 30] [--workers 14] | --score TAG1,TAG2,...

Apples-to-apples evaluation of Qwen4 variants on the exact Japanese benchmarks used by satost112/Qwen4-35B-A3B-ja-clean:
  1. pfgen-bench (Preferred Networks, Apache-2.0): 50 prompts x 30 trials (chat mode, T=1.0, top_p=0.98, thinking off),
     scored with the official pilot/ext/pfgen-bench/pfgen_eval.py (Fluency, Truthfulness, Helpfulness, Average).
  2. qwen4-ja-clean dev 300 Japanese prompts (pilot/ext/qwen4-ja-clean/p3/dev_prompts.jsonl, expect=="ja"),
     run under official_nothink_pp15 (T=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, thinking off) and
     official_nothink_pp0 (presence_penalty=0.0), scored with official pilot/ext/qwen4-ja-clean/scorer/charmix.py!
"""
import argparse
import glob
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_paths as EP  # noqa: E402
from p4_lib import P4, STUDENT_MODEL, STUDENT_URL, log, post  # noqa: E402

PFGEN_DIR = os.path.join(EP.PILOT_DIR, "ext", "pfgen-bench")
JACLEAN_DIR = os.path.join(EP.PILOT_DIR, "ext", "qwen4-ja-clean")
JADEV_OUT = os.path.join(P4, "jaclean_dev")

# Character-mixing categories matching skill-bridge/qwen4-ja-clean/p3/dev_report.py
CATS = ["hangul", "zh_simplified_only", "zh_traditional_only", "cjk_non_jis_other", "bopomofo", "other_script"]
EXEMPT = re.compile(r"```.*?(```|$)|`[^`\n]+`|https?://\S+", re.S)
LATIN_WORD = re.compile(r"(?<![A-Za-z0-9_./-])[a-z]{2,}(?![A-Za-z0-9_])")
JA_ADJ_LATIN = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff][a-z]{2,}")


def _strata_chat(
    messages,
    *,
    temperature,
    top_p,
    max_tokens=None,
    top_k=None,
    presence_penalty=None,
    stop=None,
    effort="off",
    seed=None,
    api_base=None,
):
    eff = os.environ.get("OFF_EFFORT_OVERRIDE", "").strip() if effort in ("off", "none") else ""
    eff = eff or effort
    body = {
        "model": STUDENT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": eff,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if top_k is not None:
        body["top_k"] = top_k
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if stop:
        body["stop"] = stop
    if seed is not None:
        body["seed"] = seed
    data = post(api_base or STUDENT_URL, "/v1/chat/completions", body, timeout=300)
    ch = data["choices"][0]
    msg = ch["message"]
    return (msg.get("content") or ""), ch.get("finish_reason") or "", data.get("usage") or {}


def _resolve_urls(urls_arg=""):
    raw = urls_arg or os.environ.get("STUDENT_URLS", "")
    urls = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    if not urls:
        urls = [STUDENT_URL.rstrip("/")]
    # Strip trailing /v1 because p4_lib.post appends /v1/chat/completions
    return [u[:-3] if u.endswith("/v1") else u for u in urls]


def _parallel_work_steal(items, fn, urls, workers_per_url, on_result=None):
    """Distribute `items` dynamically across one or more OpenAI endpoints (faster nodes pull more work)."""
    q = queue.Queue()
    for idx, it in enumerate(items):
        q.put((idx, it))
    results = [None] * len(items)
    lock = threading.Lock()
    err_box = []

    def worker(base_url):
        while True:
            try:
                idx, it = q.get_nowait()
            except queue.Empty:
                return
            try:
                res = fn(it, base_url)
                results[idx] = res
                if on_result is not None:
                    with lock:
                        on_result(idx, res)
            except Exception as exc:
                with lock:
                    err_box.append(exc)
            finally:
                q.task_done()

    threads = []
    for u in urls:
        for _ in range(max(1, workers_per_url)):
            t = threading.Thread(target=worker, args=(u,), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    if err_box:
        raise err_box[0]
    return results


def run_pfgen(tag, trials, workers, urls=None, trial_start=1, trial_end=None):
    sys.path.insert(0, PFGEN_DIR)
    import pfgen  # noqa: E402

    eff_urls = urls or _resolve_urls()
    t_end = trial_end if trial_end is not None else trials

    def one(task, params, stop, base_url):
        try:
            ans, _, _ = _strata_chat(
                [{"role": "system", "content": task["system_prompt"]}, {"role": "user", "content": task["user_prompt"]}],
                temperature=params["temperature"],
                top_p=params["top_p"],
                max_tokens=params.get("max_tokens", 300),
                stop=stop,
                effort="off",
                api_base=base_url,
            )
            return ans.removeprefix("A:").strip()
        except Exception as e:
            log(f"  pfgen error ({base_url}): {e}")
            return None

    def callback(tasks, params):
        stop = list(params.get("stop", []))
        order = sorted(range(len(tasks)), key=lambda i: tasks[i].get("system_prompt", ""))
        ordered_tasks = [tasks[idx] for idx in order]
        ordered_res = _parallel_work_steal(
            ordered_tasks,
            lambda t, u: one(t, params, stop, u),
            eff_urls,
            max(1, workers),
        )
        results = [None] * len(tasks)
        for pos, orig_idx in enumerate(order):
            results[orig_idx] = ordered_res[pos]
        for r in results:
            yield r

    t0 = time.time()
    log(f"=== pfgen-bench {tag} (trials {trial_start}..{t_end}/{trials}, workers={workers}/url, urls={len(eff_urls)}) ===")
    if trial_start == 1 and t_end == trials:
        pfgen.run_tasks(
            "chat",
            callback,
            engine="strata-api",
            model=f"p4-{tag}",
            temperature=1.0,
            top_p=0.98,
            num_trials=trials,
            enable_thinking=False,
        )
    else:
        # Sharded trial-range execution writing byte-identical directory & trial_NNN.jsonl format as pfgen.run_tasks
        import datetime

        questions = pfgen.get_questions()
        parameters = {
            "engine": "strata-api",
            "model": f"p4-{tag}",
            "mode": "chat",
            "num_examples": 20,
            "stop": ["Q:"],
            "max_tokens": 300,
            "temperature": 1.0,
            "top_p": 0.98,
            "enable_thinking": False,
        }
        config = json.dumps(dict(sorted(parameters.items())), ensure_ascii=False)
        config_hash = hashlib.sha1(config.encode()).hexdigest()[:7]
        result_dir = os.path.join(PFGEN_DIR, "result", f"p4-{tag}", config_hash)
        os.makedirs(result_dir, exist_ok=True)
        cfg_p = os.path.join(result_dir, "config.json")
        if not os.path.exists(cfg_p):
            with open(cfg_p, "w", encoding="utf-8") as f:
                print(config, file=f)
        for trial in range(max(1, trial_start), min(trials, t_end) + 1):
            trial_path = os.path.join(result_dir, f"trial_{trial:03d}.jsonl")
            if os.path.exists(trial_path):
                continue
            log(f"Starting shard trial: {trial}")
            outputs = {}
            for _ in range(10):
                todo_q, todo_t = [], []
                for q_info in questions:
                    if q_info["question"] in outputs:
                        continue
                    todo_q.append(q_info["question"])
                    todo_t.append(pfgen.generate_task(q_info, "chat", trial=trial, num_examples=20))
                if not todo_t:
                    break
                for q, a in zip(todo_q, callback(todo_t, parameters)):
                    if a is None or a == "":
                        time.sleep(2)
                        continue
                    if "A:" in a:
                        a = a.split("A:", 1)[1].strip()
                    outputs[q] = json.dumps(
                        {
                            "question": q,
                            "answer": a.strip(),
                            "generated": a != pfgen.FAILED_TO_GEN_MSG,
                            "timestamp": datetime.datetime.now().isoformat(),
                        },
                        ensure_ascii=False,
                    )
            buf = "".join(outputs[q_info["question"]] + "\n" for q_info in questions if q_info["question"] in outputs)
            if len(outputs) == len(questions) and not os.path.exists(trial_path):
                tmp_file = f"{trial_path}.{os.getpid()}.{datetime.datetime.now().microsecond:06d}.tmp"
                with open(tmp_file, "w", encoding="utf-8") as f:
                    f.write(buf)
                os.replace(tmp_file, trial_path)
                log(f"Saved shard trial: {trial_path}")
    log(f"pfgen-bench {tag} generation done in {time.time() - t0:.1f}s")
    # Concatenate trial_*.jsonl -> trials.jsonl and score with official pfgen_eval.py once all trials are present
    dirs = sorted(glob.glob(os.path.join(PFGEN_DIR, "result", f"p4-{tag}", "*")))
    if dirs:
        d = dirs[-1]
        tfiles = sorted(glob.glob(os.path.join(d, "trial_*.jsonl")))
        if len(tfiles) >= trials or (trial_start == 1 and t_end == trials and tfiles):
            merged = os.path.join(d, "trials.jsonl")
            with open(merged, "wb") as out:
                for p in tfiles:
                    out.write(open(p, "rb").read())
            rc = subprocess.run([sys.executable, "-X", "utf8", "-I", os.path.join(PFGEN_DIR, "pfgen_eval.py"), merged], cwd=PFGEN_DIR).returncode
            log(f"pfgen_eval.py exit {rc} -> {d}")


def run_jaclean_dev(tag, configs, workers, urls=None):
    eff_urls = urls or _resolve_urls()
    prompts_file = os.path.join(JACLEAN_DIR, "p3", "dev_prompts.jsonl")
    prompts = [json.loads(l) for l in open(prompts_file, encoding="utf-8") if l.strip()]
    ja_prompts = [p for p in prompts if p.get("expect") == "ja"]
    os.makedirs(os.path.join(JADEV_OUT, tag), exist_ok=True)

    cfg_map = {
        "official_nothink_pp15": dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, effort="off", max_tokens=4096),
        "official_nothink_pp0":  dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, effort="off", max_tokens=4096),
    }
    for cfg_name in configs:
        params = cfg_map[cfg_name]
        out_path = os.path.join(JADEV_OUT, tag, f"{cfg_name}.jsonl")
        done = set()
        if os.path.isfile(out_path):
            for l in open(out_path, encoding="utf-8"):
                if l.strip():
                    done.add(json.loads(l).get("prompt_id"))
        todo = [p for p in ja_prompts if p["id"] not in done]
        log(f"=== jaclean-dev {tag} [{cfg_name}]: {len(todo)}/{len(ja_prompts)} todo (urls={len(eff_urls)}, w={workers}) ===")
        if not todo:
            continue
        t0 = time.time()

        def one(p, base_url):
            seed = int(hashlib.sha256(f"{p['id']}|{cfg_name}|0".encode()).hexdigest()[:8], 16)
            ans, fin, usage = _strata_chat(p["messages"], seed=seed, api_base=base_url, **params)
            ptxt = "\n".join(m["content"] for m in p["messages"] if isinstance(m.get("content"), str))
            return {
                "key": f"{p['id']}|{cfg_name}|0",
                "model": tag,
                "prompt_id": p["id"],
                "category": p.get("category", ""),
                "expect": p.get("expect", "ja"),
                "config": cfg_name,
                "prompt": ptxt,
                "answer": ans,
                "finish_reason": fin,
                "usage": usage,
            }

        with open(out_path, "a", encoding="utf-8", newline="\n") as fh:
            def _write_row(_idx, row):
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

            _parallel_work_steal(todo, one, eff_urls, max(1, workers), on_result=_write_row)
        log(f"jaclean-dev {tag} [{cfg_name}] done in {time.time() - t0:.1f}s")


def score_tags(tags):
    sys.path.insert(0, os.path.join(JACLEAN_DIR, "scorer"))
    from charmix import score_row  # noqa: E402

    print("\n=== pfgen-bench (Official PFN N-gram Score, 50 prompts x 30 trials, thinking off) ===")
    print(f"{'tag':<12} {'trials':>6} {'score':>8} {'std':>7} {'fluency':>8} {'truth':>8} {'helpful':>8} {'len':>6}")
    print("-" * 72)
    for tag in tags:
        dirs = sorted(glob.glob(os.path.join(PFGEN_DIR, "result", f"p4-{tag}", "*")))
        if dirs:
            d0 = dirs[-1]
            tfiles = sorted(glob.glob(os.path.join(d0, "trial_*.jsonl")))
            if tfiles and not os.path.isfile(os.path.join(d0, "result.json")):
                merged = os.path.join(d0, "trials.jsonl")
                with open(merged, "wb") as out:
                    for p in tfiles:
                        out.write(open(p, "rb").read())
                subprocess.run([sys.executable, "-X", "utf8", "-I", os.path.join(PFGEN_DIR, "pfgen_eval.py"), merged], cwd=PFGEN_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res_files = sorted(glob.glob(os.path.join(PFGEN_DIR, "result", f"p4-{tag}", "*", "result.json")))
        if not res_files:
            print(f"{tag:<12}   (no pfgen result)")
            continue
        d = json.load(open(res_files[-1], encoding="utf-8"))
        nt = d.get("num_trials") or 0
        sc = float(d.get("score") or 0.0)
        sd = float(d.get("score_std") or 0.0)
        ln = float(d.get("length") or 0.0)
        sub = d.get("scores") or {}
        fl = sum(sub["fluency"].values()) if isinstance(sub.get("fluency"), dict) else float(sub.get("fluency") or 0.0)
        tr = sum(sub["truthfulness"].values()) if isinstance(sub.get("truthfulness"), dict) else float(sub.get("truthfulness") or 0.0)
        hp = float(sub.get("helpfulness") or 0.0)
        print(f"{tag:<12} {nt:>6} {sc:>8.4f} {sd:>7.4f} {fl:>8.4f} {tr:>8.4f} {hp:>8.4f} {ln:>6.1f}")

    for cfg in ("official_nothink_pp15", "official_nothink_pp0"):
        print(f"\n=== qwen4-ja-clean 300 JA dev prompts [{cfg}] (Official charmix.py) ===")
        print(f"{'tag':<12} {'n':>4} {'any_oth':>10} {'zh_simp':>10} {'ja+en':>10} {'en_word':>10} {'trunc':>5} {'empty':>5}")
        print("-" * 74)
        for tag in tags:
            p = os.path.join(JADEV_OUT, tag, f"{cfg}.jsonl")
            if not os.path.isfile(p):
                print(f"{tag:<12}   (no runs)")
                continue
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            n = len(rows)
            any_o = simp = ja_en = lat = trunc = emp = 0
            for r in rows:
                sc = score_row(r)
                s = sc["no_code"]
                any_o += int(any(s.get(c, 0) > 0 for c in CATS))
                simp += int(s.get("zh_simplified_only", 0) > 0)
                clean_a = EXEMPT.sub("", r["answer"])
                ja_en += int(bool(JA_ADJ_LATIN.search(clean_a)))
                allowed = set(LATIN_WORD.findall(r["prompt"]))
                lat += int(any(w not in allowed for w in LATIN_WORD.findall(clean_a)))
                trunc += int(sc["truncated"])
                emp += int(sc["empty_answer"])
            print(f"{tag:<12} {n:>4} {any_o:>3}/{n} ({100*any_o/n:4.1f}%) {simp:>3}/{n} ({100*simp/n:4.1f}%) {ja_en:>3}/{n} ({100*ja_en/n:4.1f}%) {lat:>3}/{n} ({100*lat/n:4.1f}%) {trunc:>5} {emp:>5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--pfgen", action="store_true")
    ap.add_argument("--jaclean-dev", action="store_true")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--trial-start", type=int, default=1)
    ap.add_argument("--trial-end", type=int, default=0, help="0 = run through --trials")
    ap.add_argument(
        "--jaclean-config",
        default="all",
        choices=["all", "pp15", "pp0"],
        help="Run both jaclean configs or shard pp15 / pp0 independently across nodes",
    )
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument(
        "--student-urls",
        default="",
        help="Optional comma-separated OpenAI endpoints for multi-node work-stealing (e.g. http://127.0.0.1:8095,http://spark:8095)",
    )
    ap.add_argument("--score", default="")
    a = ap.parse_args()
    urls = _resolve_urls(a.student_urls)
    if a.run:
        if not a.pfgen and not a.jaclean_dev:
            a.pfgen = a.jaclean_dev = True
        if a.pfgen:
            run_pfgen(
                a.run,
                a.trials,
                a.workers,
                urls=urls,
                trial_start=a.trial_start,
                trial_end=a.trial_end if a.trial_end > 0 else a.trials,
            )
        if a.jaclean_dev:
            ja_cfgs = (
                ("official_nothink_pp15",)
                if a.jaclean_config == "pp15"
                else (("official_nothink_pp0",) if a.jaclean_config == "pp0" else ("official_nothink_pp15", "official_nothink_pp0"))
            )
            run_jaclean_dev(a.run, ja_cfgs, a.workers, urls=urls)
    if a.score:
        score_tags([t.strip() for t in a.score.split(",") if t.strip()])


if __name__ == "__main__":
    main()
