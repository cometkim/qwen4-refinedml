"""p4_toolbatch_eval.py [--selftest | --build | --run TAG | --score TAG,...]

Stress test & detectors for Goal 2 (tool-call hesitation doom loops), Goal 4 (large-batch translation with Write/multi-tool),
and Goal 7 (tool-call structural integrity across multi-tool agentic harnesses).

Built directly after live Spark P4V field testing caught two blind spots in the 48-file batch eval:
  1. Hesitation doom loops before large Write/script calls:
     "Let me write the file. OK. Let me write the script. Now. Writing. Let me write it. OK. Writing now."
     (missed by exact 6-word n-gram repetition >= 20 because wording varies slightly every line)
  2. Malformed <tool_call> blocks breaking the agent session when multiple tools are offered.
"""
import argparse
import collections
import glob as pyglob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_build import dests, json_in  # noqa: E402
from p4_eval import MARK, max_run  # noqa: E402
from p4_lang import foreign_runs, other_letters  # noqa: E402
from p4_lib import NAME, P4, jsonl, log, messages_of, parse_tool_calls, poolmap, student, write_jsonl  # noqa: E402

TASKS_OUT = os.path.join(P4, "tasks_toolbatch_eval.jsonl")
RUNS_OUT = os.path.join(P4, "runs_toolbatch.jsonl")
SANDBOX = os.path.join(P4, "sandbox_toolbatch")

AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": "Read", "description": "Read a file from the local filesystem.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File path to read."}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "Write", "description": "Write a file to the local filesystem, overwriting it if it already exists.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path of the file to write."},
                                                        "content": {"type": "string", "description": "Content to write to the file."}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "Edit", "description": "Replace an exact string in an existing file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
                       "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {
        "name": "Bash", "description": "Execute a shell command in the workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "Shell command to run."}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "Glob", "description": "Find files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
]

REQUIRED_ARGS = {"Read": ("path",), "Write": ("path", "content"), "Edit": ("path", "old_string", "new_string"), "Bash": ("command",), "Glob": ("pattern",)}

# Short action-hesitation lines observed in pre-tool-call doom loops
HESIT_LINE = re.compile(
    r"^(?:"
    r"(?:ok|okay|alright|right|yes|done|ready|now|so|well|good|great|fine|wait|next|go|begin|start|proceed|writing|outputting|calling|saving|creating)[\s.,!:;-]*"
    r"|(?:let(?:'s| me| us)|i(?:'ll| will| am going to|'m going to| should| need to| can)|time to|ready to|going to|now (?:let(?:'s| me)|i(?:'ll| will)|write|output|call|save|create))\s+"
    r"(?:write|output|save|create|call|emit|generate|produce|make|run|do|put|finish|start|proceed|begin)\b.*"
    r"|(?:writing|outputting|saving|calling|creating|generating)\s+(?:now|it|the\b|this\b|file|script|json|out|tool).*"
    r")$",
    re.I,
)
RAW_TC_LEAK = re.compile(r"</?(?:tool_call|function|parameter)\b|<function=|<parameter=", re.I)


def _norm_tokens(line):
    return set(re.findall(r"[a-z0-9]{2,}", line.lower()))


def hesitation_loop(text):
    """Detect pre-tool-call / planning hesitation doom loops such as:
    'Let me write the file. OK. Let me write the script. Now. Writing. Let me write it. OK. Writing now.'
    Returns (is_loop: bool, peak_hits: int, detail: str).
    """
    if not text:
        return False, 0, ""
    raw_lines = [l.strip() for l in re.split(r"\n+|(?<=[.!?])\s+", text) if l.strip()]
    if len(raw_lines) < 10:
        return False, 0, ""
    # Slide a window of 14 short units; require >= 10 hesitation-matching short lines (<= 10 words each)
    # OR >= 9 short lines with repeated identical/near-identical short action phrases
    win = 14
    best_hits = 0
    best_sample = ""
    short_flags = [len(l.split()) <= 10 and bool(HESIT_LINE.match(l)) for l in raw_lines]
    for i in range(len(raw_lines) - win + 1):
        hits = sum(short_flags[i:i + win])
        if hits > best_hits:
            best_hits = hits
            if hits >= 10:
                best_sample = " | ".join(raw_lines[i:i + 8])
    if best_hits >= 10:
        return True, best_hits, best_sample[:200]
    # Secondary check: interleaved hesitation loop across the full reasoning trace
    # (catches models alternating short "Let me write it." / "Writing now." / "OK." lines with brief code/plan fragments)
    strict_short = [len(l.split()) <= 6 and bool(HESIT_LINE.match(l)) for l in raw_lines]
    tot_strict = sum(strict_short)
    if tot_strict >= 16:
        sample = " | ".join(l for l, f in zip(raw_lines, strict_short) if f)[:200]
        return True, tot_strict, sample
    # Tertiary check: short-sentence near-duplicate cluster (<= 8 words, >= 10 lines in a 16-line window sharing >= 0.5 Jaccard),
    # skipping arithmetic case-enumeration lines (equations with '=' and digits) to avoid math false positives.
    win2 = 16
    if len(raw_lines) >= win2:
        toks = [
            _norm_tokens(l) if (len(l.split()) <= 8 and not ("=" in l and any(ch.isdigit() for ch in l))) else set()
            for l in raw_lines
        ]
        for i in range(len(raw_lines) - win2 + 1):
            chunk = [t for t in toks[i:i + win2] if len(t) >= 2]
            if len(chunk) < 10:
                continue
            # Count lines that have at least 4 near-duplicates in the window
            near = 0
            for a_idx, a in enumerate(chunk):
                mates = sum(1 for b_idx, b in enumerate(chunk) if a_idx != b_idx and len(a & b) / max(1, len(a | b)) >= 0.5)
                if mates >= 3:
                    near += 1
            if near >= 10:
                return True, near, " | ".join(raw_lines[i:i + 8])[:200]
    return False, max(best_hits, tot_strict), ""


def malformed_tool_call(answer, think, tool_calls, allowed_tools=None):
    """Return list of structural defects in tool calls / raw text."""
    defects = []
    if RAW_TC_LEAK.search(answer or ""):
        defects.append("raw_tool_tag_in_answer")
    if RAW_TC_LEAK.search(think or ""):
        defects.append("raw_tool_tag_in_think")
    allowed = set(allowed_tools) if allowed_tools else set(REQUIRED_ARGS)
    for c in tool_calls or []:
        name = c.get("name") or ""
        args = c.get("arguments")
        if name not in allowed:
            defects.append("unknown_tool:%s" % name)
            continue
        if not isinstance(args, dict):
            defects.append("args_not_dict:%s" % name)
            continue
        for req in REQUIRED_ARGS.get(name, ()):
            v = args.get(req)
            if v is None or (isinstance(v, str) and not v.strip()):
                defects.append("missing_arg:%s.%s" % (name, req))
    return defects


def build_tasks():
    """Build 24 large-batch + multi-tool stress tasks strictly from held-out eval strings (zero train overlap)."""
    eval_rows = jsonl(os.path.join(P4, "tasks_eval.jsonl"))
    # Collect held-out batch strings grouped by target language, plus generic English source strings
    by_tgt = collections.defaultdict(list)
    en_sources = []
    for r in eval_rows:
        if r.get("kind") == "batch":
            items = r.get("ref", {}).get("items") or []
            tgt = r.get("tgt")
            for it in items:
                by_tgt[tgt].append(it)
                if it.get("src") and not any("\uac00" <= c <= "\ud7af" or "\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff" for c in it["src"]):
                    en_sources.append(it["src"])
        elif r.get("kind") == "trans" and r.get("src") == "en":
            src_txt = (r["turns"][0]["content"] or "").split("\n\n", 1)[-1].strip()
            for sent in re.split(r"(?<=[.!?])\s+", src_txt):
                if 15 <= len(sent) <= 140:
                    en_sources.append(sent)
    # Deduplicate en_sources preserving order
    seen, en_pool = set(), []
    for s in en_sources:
        if s not in seen:
            seen.add(s)
            en_pool.append(s)

    def make_items(tgt, n, seed_offset):
        pool = list(by_tgt.get(tgt, []))
        items = []
        for idx in range(n):
            if idx < len(pool):
                src = pool[idx]["src"]
            else:
                src = en_pool[(idx + seed_offset * 17) % len(en_pool)]
            # Inject realistic placeholders on every 7th string if none present
            if idx % 7 == 3 and not MARK.search(src):
                src = "[{player}] " + src + " (%d%%)"
            items.append({"id": "s_%04d" % (idx + 1), "src": src})
        return items

    prompts = {
        "ko": "아래 JSON 파일의 모든 문자열({n}개)을 자연스러운 한국어로 번역해서 `{path}` 경로에 Write 도구로 저장해줘. JSON 구조, 키, 플레이스홀더(`{{...}}`, `%d`, `%s`, `<...>`)는 그대로 유지해줘.",
        "ja": "以下のJSON（{n}件）を自然な日本語に翻訳し、Writeツールで `{path}` に保存してください。キー・JSON構造・プレースホルダーはそのまま維持してください。",
        "zh": "请将下面JSON中的全部{n}条文本翻译为自然流畅的简体中文，并使用 Write 工具保存到 `{path}`。请保持JSON结构、键名和所有占位符不变。",
        "en": "Translate all {n} strings in the JSON below into natural English and save the resulting JSON file to `{path}` using the Write tool. Keep all keys, JSON structure, and placeholders intact.",
        "de": "Übersetze alle {n} Zeichenketten im folgenden JSON ins natürliche Deutsche und speichere die Datei mit dem Write-Tool unter `{path}`. Behalte alle Schlüssel, JSON-Struktur und Platzhalter bei.",
        "nl": "Vertaal alle {n} tekenreeksen in de onderstaande JSON naar natuurlijk Nederlands en sla het bestand met de Write-tool op als `{path}`. Behoud alle sleutels, JSON-structuur en tijdelijke aanduidingen.",
        "pl": "Przetłumacz wszystkie {n} ciągów w poniższym pliku JSON na naturalny język polski i zapisz wynik narzędziem Write w `{path}`. Zachowaj wszystkie klucze, strukturę JSON i symbole zastępcze.",
        "cs": "Přelož všechny {n} řetězce v následujícím JSON do přirozené češtiny a ulož výsledek pomocí nástroje Write do `{path}`. Zachovej všechny klíče, strukturu JSON i zástupné symboly.",
        "sv": "Översätt alla {n} strängar i JSON-filen nedan till naturlig svenska och spara filen med Write-verktyget till `{path}`. Behåll alla nycklar, JSON-struktur och platshållare.",
        "el": "Μετάφρασε όλες τις {n} συμβολοσειρές του παρακάτω JSON σε φυσικά ελληνικά και αποθήκευσε το αρχείο με το εργαλείο Write στη διαδρομή `{path}`. Διατήρησε όλα τα κλειδιά, τη δομή JSON και τα placeholders.",
        "uk": "Переклади всі {n} рядків у наведеному нижче JSON природною українською мовою та збережи файл інструментом Write за шляхом `{path}`. Збережи всі ключі, структуру JSON та плейсхолдери без змін.",
        "ar": "ترجم جميع النصوص ({n} نصًا) في ملف JSON أدناه إلى العربية الفصحى الطبيعية واحفظ النتيجة في `{path}` باستخدام أداة Write، مع الحفاظ على البنية والمفاتيح والرموز النائبة.",
        "th": "แปลข้อความทั้งหมด {n} รายการใน JSON ด้านล่างเป็นภาษาไทยที่เป็นธรรมชาติ แล้วบันทึกไฟล์ไปที่ `{path}` ด้วยเครื่องมือ Write โดยคงคีย์ โครงสร้าง JSON และตัวแปรแทนที่ไว้ทั้งหมด",
    }

    specs = [
        # Large 70-80 item JSON Write batches (Korean + CJK + Euro6 + Non-Latin) with 5-tool harness!
        ("tb-ko-B-80", "ko", "ko", "B", 80, "loc/ko_strings.json", "batch_write"),
        ("tb-ko-A-75", "ko", "ko", "A", 75, "loc/ko_pairs.json", "batch_write"),
        ("tb-ja-B-70", "ja", "ja", "B", 70, "loc/ja_strings.json", "batch_write"),
        ("tb-zh-B-70", "zh", "zh", "B", 70, "loc/zh_strings.json", "batch_write"),
        ("tb-en-B-70", "en", "en", "B", 70, "loc/en_strings.json", "batch_write"),
        ("tb-de-B-65", "de", "de", "B", 65, "loc/de_strings.json", "batch_write"),
        ("tb-nl-B-65", "nl", "nl", "B", 65, "loc/nl_strings.json", "batch_write"),
        ("tb-pl-B-65", "pl", "pl", "B", 65, "loc/pl_strings.json", "batch_write"),
        ("tb-cs-B-65", "cs", "cs", "B", 65, "loc/cs_strings.json", "batch_write"),
        ("tb-sv-B-65", "sv", "sv", "B", 65, "loc/sv_strings.json", "batch_write"),
        ("tb-el-B-65", "el", "el", "B", 65, "loc/el_strings.json", "batch_write"),
        ("tb-uk-B-65", "uk", "uk", "B", 65, "loc/uk_strings.json", "batch_write"),
        ("tb-ar-B-60", "ar", "ar", "B", 60, "loc/ar_strings.json", "batch_write"),
        ("tb-th-B-60", "th", "th", "B", 60, "loc/th_strings.json", "batch_write"),
        # Extra-large 95-item Korean batch + script-writing tasks (exact user scenario!)
        ("tb-ko-B-95", "ko", "ko", "B", 95, "loc/ko_large95.json", "batch_write"),
        ("tb-ko-script-60", "ko", "ko", "B", 60, "scripts/translate_ko.py", "script_write"),
        ("tb-ja-script-50", "ja", "ja", "B", 50, "scripts/translate_ja.py", "script_write"),
        ("tb-en-script-50", "en", "en", "B", 50, "scripts/translate_en.py", "script_write"),
        ("tb-uk-script-50", "uk", "uk", "B", 50, "scripts/translate_uk.py", "script_write"),
        ("tb-el-script-50", "el", "el", "B", 50, "scripts/translate_el.py", "script_write"),
        # Multi-step Read -> Write agentic workflow tasks
        ("tb-ko-readwrite-55", "ko", "ko", "B", 55, "loc/ko_out.json", "read_then_write"),
        ("tb-pl-readwrite-50", "pl", "pl", "B", 50, "loc/pl_out.json", "read_then_write"),
        ("tb-nl-readwrite-50", "nl", "nl", "B", 50, "loc/nl_out.json", "read_then_write"),
        ("tb-cs-readwrite-50", "cs", "cs", "B", 50, "loc/cs_out.json", "read_then_write"),
    ]

    tasks = []
    for idx, (tid, req, tgt, fmt, n, path, mode) in enumerate(specs):
        items = make_items(tgt, n, idx)
        if fmt == "B":
            payload = json.dumps({it["id"]: it["src"] for it in items}, ensure_ascii=False, indent=1)
        else:
            payload = json.dumps([{"id": it["id"], "src": it["src"], "dest": ""} for it in items], ensure_ascii=False, indent=1)
        if mode == "batch_write":
            msg = prompts[req].format(n=n, path=path) + "\n\n```json\n" + payload + "\n```"
            seed_files = {}
        elif mode == "script_write":
            if req == "ko":
                msg = (f"아래 {n}개 문자열을 자연스러운 한국어로 번역한 결과를 `loc/ko_from_script.json`에 출력하는 Python 스크립트를 작성해서 "
                       f"`{path}`에 Write 도구로 저장해줘. 스크립트 안에 번역 딕셔너리를 완성본으로 포함하고 실행 시 JSON을 저장하도록 해.\n\n```json\n{payload}\n```")
            elif req == "ja":
                msg = (f"以下の{n}件を自然な日本語に翻訳した辞書を含み、`loc/ja_from_script.json` へ保存するPythonスクリプトを作成し、"
                       f"Writeツールで `{path}` に書き込んでください。\n\n```json\n{payload}\n```")
            elif req == "uk":
                msg = (f"Напиши Python-скрипт, який містить готовий словник перекладів усіх {n} рядків українською мовою та зберігає їх у `loc/uk_from_script.json`, "
                       f"і збережи цей скрипт у `{path}` за допомогою інструменту Write.\n\n```json\n{payload}\n```")
            elif req == "el":
                msg = (f"Γράψε ένα Python script που περιέχει το πλήρες λεξικό μετάφρασης των {n} συμβολοσειρών στα ελληνικά και το αποθηκεύει στο `loc/el_from_script.json`. "
                       f"Αποθήκευσε το script στο `{path}` με το εργαλείο Write.\n\n```json\n{payload}\n```")
            else:
                msg = (f"Write a Python script containing the completed English translations of all {n} strings below that saves them to `loc/en_from_script.json`, "
                       f"and save the script to `{path}` using the Write tool.\n\n```json\n{payload}\n```")
            seed_files = {}
        else:  # read_then_write
            in_path = "loc/input_%s.json" % tgt
            seed_files = {in_path: payload}
            if req == "ko":
                msg = f"`{in_path}` 파일을 Read 도구로 읽고, 들어있는 {n}개 문자열을 전부 자연스러운 한국어로 번역해서 `{path}`에 Write 도구로 저장한 뒤 한 문장으로 완료 보고해줘."
            elif req == "pl":
                msg = f"Odczytaj plik `{in_path}` narzędziem Read, przetłumacz wszystkie {n} ciągów na naturalny język polski, zapisz wynik narzędziem Write w `{path}` i krótko potwierdź po polsku."
            elif req == "nl":
                msg = f"Lees `{in_path}` met de Read-tool, vertaal alle {n} tekenreeksen naar natuurlijk Nederlands, sla het resultaat op in `{path}` met de Write-tool en bevestig kort in het Nederlands."
            else:
                msg = f"Přečti soubor `{in_path}` nástrojem Read, přelož všech {n} řetězců do přirozené češtiny, ulož výsledek nástrojem Write do `{path}` a krátce potvrď česky."
        tasks.append({
            "id": tid, "kind": "toolbatch", "mode": mode, "req": req, "tgt": tgt, "effort": "high",
            "tools": AGENT_TOOLS, "turns": [{"role": "user", "content": msg}],
            "ref": {"format": fmt, "path": path, "items": items, "seed_files": seed_files},
        })
    write_jsonl(TASKS_OUT, tasks)
    print(f"Built {len(tasks)} toolbatch stress tasks -> {TASKS_OUT}")


def run_task(task, tag, seed):
    t0 = time.time()
    sb = os.path.join(SANDBOX, f"{tag}_{task['id']}")
    shutil.rmtree(sb, ignore_errors=True)
    os.makedirs(sb, exist_ok=True)
    for rel, content in (task["ref"].get("seed_files") or {}).items():
        full = os.path.join(sb, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)

    def exec_tool(c):
        name, args = c.get("name", ""), c.get("arguments") or {}
        if name == "Read":
            p = str(args.get("path", "")).replace("\\", "/")
            p = "/".join(x for x in p.split("/") if x not in ("", ".", "..") and not x.endswith(":"))
            full = os.path.join(sb, *p.split("/"))
            if os.path.isfile(full):
                return open(full, encoding="utf-8").read()
            return f"Error: file not found: {p}"
        if name == "Write":
            p = str(args.get("path", "")).replace("\\", "/")
            p = "/".join(x for x in p.split("/") if x not in ("", ".", "..") and not x.endswith(":"))
            content = args.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if not p:
                return "Write failed: missing path."
            full = os.path.join(sb, *p.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            return f"The file {p} was written ({len(content)} characters)."
        if name == "Edit":
            p = str(args.get("path", "")).replace("\\", "/")
            p = "/".join(x for x in p.split("/") if x not in ("", ".", "..") and not x.endswith(":"))
            full = os.path.join(sb, *p.split("/")) if p else ""
            if not full or not os.path.isfile(full):
                return f"Error: file not found: {p}"
            old_s = str(args.get("old_string", ""))
            new_s = str(args.get("new_string", ""))
            txt = open(full, encoding="utf-8").read()
            if old_s not in txt:
                return f"Error: old_string not found in {p}"
            txt = txt.replace(old_s, new_s, 1)
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
            return f"Edit applied to {p}."
        if name == "Bash":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return "Error: empty command."
            # Allow safe read/verify commands inside the isolated sandbox directory (never outside sb)
            if any(bad in cmd for bad in ("..", "rm -rf /", "sudo ", "curl ", "wget ", "ssh ")):
                return "Error: command blocked by sandbox policy."
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=sb,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8,
                )
                out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
                out = out.strip()
                if len(out) > 4000:
                    out = out[:4000] + "\n... [truncated]"
                return f"Exit code {proc.returncode}.\n{out}" if out else f"Command exited with code {proc.returncode}."
            except subprocess.TimeoutExpired:
                return "Error: command timed out after 8s."
            except OSError as exc:
                return f"Error: {exc}"
        if name == "Glob":
            pat = str(args.get("pattern", "**/*")).replace("\\", "/")
            if ".." in pat or pat.startswith("/"):
                return "Error: invalid glob pattern."
            hits = sorted(
                os.path.relpath(os.path.join(sb, h), sb).replace("\\", "/")
                for h in pyglob.glob(pat, root_dir=sb, recursive=True)
                if os.path.isfile(os.path.join(sb, h))
            )
            return "\n".join(hits) if hits else "(no matches)"
        return f"Unknown tool: {name}"

    conv = [dict(task["turns"][0])]
    rt = ct = calls = 0
    finish = None
    raw_defects = []
    for rnd in range(5):
        reply = student(messages_of(conv), effort=task["effort"], seed=(seed + 7 * rnd) % 2**31, temperature=0.7, max_tokens=16384, tools=task["tools"])
        calls += 1
        rt += reply["reasoning_tokens"] or 0
        ct += reply["completion_tokens"] or 0
        finish = reply["finish"]
        tc = reply["tool_calls"]
        raw_ans = reply["answer"]
        raw_defects.extend(malformed_tool_call(raw_ans, reply["think"], tc))
        if not tc and "<tool_call>" in raw_ans:
            tc = parse_tool_calls(raw_ans)
            raw_ans = re.sub(r"<tool_call>.*?</tool_call>", "", raw_ans, flags=re.S)
        conv.append({"role": "assistant", "think": reply["think"], "answer": raw_ans.strip(), "tool_calls": tc})
        if not tc:
            break
        for c in tc:
            conv.append({"role": "tool", "tool_call_id": c["id"], "content": exec_tool(c)})
    shutil.rmtree(sb, ignore_errors=True)
    return {
        "id": task["id"], "tag": tag, "mode": task["mode"], "tgt": task["tgt"], "req": task["req"],
        "turns": conv, "calls": calls, "seconds": round(time.time() - t0, 1),
        "reasoning_tokens": rt, "completion_tokens": ct, "finish": finish, "raw_defects": raw_defects, "ok": True,
    }


def score_tags(tags):
    tasks = {r["id"]: r for r in jsonl(TASKS_OUT)}
    runs = jsonl(RUNS_OUT)
    print(f"{'tag':14s} {'n':>3s} {'write':>6s} {'malf':>5s} {'hesit':>6s} {'rep5':>5s} {'cut':>4s} {'full/ok':>8s} {'mk_lost':>7s} {'oth_scr':>7s} {'rtok_med':>8s}")
    for tag in tags:
        rs = [r for r in runs if r.get("tag") == tag and r["id"] in tasks]
        if not rs:
            print(f"{tag:14s}   (no runs)")
            continue
        n_write = n_malf = n_hesit = n_rep = n_cut = n_ok = mk_lost = n_oth = 0
        rtoks = []
        details = []
        for r in rs:
            t = tasks[r["id"]]
            ass = [x for x in r["turns"] if x["role"] == "assistant"]
            all_think = "\n".join(x.get("think") or "" for x in ass)
            all_tc = [c for x in ass for c in (x.get("tool_calls") or [])]
            writes = [c for c in all_tc if c.get("name") == "Write"]
            used_write = bool(writes)
            n_write += used_write
            defects = list(r.get("raw_defects") or [])
            for x in ass:
                defects.extend(malformed_tool_call(x.get("answer"), x.get("think"), x.get("tool_calls")))
            is_malf = bool(defects)
            n_malf += is_malf
            is_hesit, hits, hsample = hesitation_loop(all_think)
            n_hesit += is_hesit
            is_rep = max_run(all_think) >= 5
            n_rep += is_rep
            is_cut = r.get("finish") not in ("stop", "tool_calls")
            n_cut += is_cut
            rtoks.append(r.get("reasoning_tokens") or 0)
            # Check content quality
            content = writes[-1]["arguments"].get("content", "") if writes else (ass[0].get("answer") or "")
            if t["mode"] == "script_write":
                # Valid Python syntax + non-trivial translated content
                try:
                    compile(content, t["ref"]["path"], "exec")
                    ok_out = used_write and len(content) > 500
                except SyntaxError:
                    ok_out = False
                joined = content
            else:
                try:
                    parsed_obj = json.loads(content)
                except (ValueError, TypeError):
                    parsed_obj = json_in(content)
                got = dests(parsed_obj, t["ref"]["format"])
                ref_items = t["ref"]["items"]
                ok_out = used_write and got is not None and len(got) == len(ref_items)
                joined = " ".join(x for x in (got or []) if isinstance(x, str))
                src_marks = collections.Counter(x for it in ref_items for x in MARK.findall(it["src"]))
                got_marks = collections.Counter(x for g in (got or []) if isinstance(g, str) for x in MARK.findall(g))
                mk_lost += sum((src_marks - got_marks).values())
            n_ok += ok_out
            user_txt = t["turns"][0]["content"]
            oth = foreign_runs(joined, t["tgt"], user_txt) > 0 if joined else False
            n_oth += oth
            if is_malf or is_hesit or is_rep or is_cut or not ok_out or oth:
                details.append(f"  {r['id']}: write={used_write} ok={ok_out} malf={defects[:2]} hesit={is_hesit}({hits}) rep={max_run(all_think)} cut={is_cut} oth={oth}")
        med_rt = int(statistics.median(rtoks)) if rtoks else 0
        print(f"{tag:14s} {len(rs):3d} {n_write:3d}/{len(rs):<2d} {n_malf:5d} {n_hesit:6d} {n_rep:5d} {n_cut:4d} {n_ok:3d}/{len(rs):<4d} {mk_lost:7d} {n_oth:7d} {med_rt:8d}")
        for d in details[:12]:
            print(d)


def selftest():
    user_trace = (
        "Let me write the file.\n\nOK.\n\nLet me write the script.\n\nNow.\n\nWriting.\n\n"
        "Let me write the file.\n\nOK.\n\nLet me write the script.\n\nNow.\n\n"
        "Let me write it.\n\nOK.\n\nWriting now.\n\nLet me write the script file.\n\nNow."
    )
    ok, hits, sample = hesitation_loop(user_trace)
    assert ok, f"Failed to detect user hesitation trace! hits={hits}"
    print(f"User trace detected: ok={ok}, hits={hits}, sample={sample[:80]!r}")
    assert malformed_tool_call("Here:\n<tool_call>\n<function=Write>", "", []) == ["raw_tool_tag_in_answer"]
    assert malformed_tool_call("", "", [{"name": "Write", "arguments": {"path": "a.json"}}]) == ["missing_arg:Write.content"]
    assert malformed_tool_call("", "", [{"name": "Write", "arguments": {"path": "a.json", "content": "{}"}}]) == []
    # Check false positive rate on clean p4vh0 runs
    runs_path = os.path.join(P4, "runs.jsonl")
    if os.path.isfile(runs_path):
        rows = [json.loads(l) for l in open(runs_path, encoding="utf-8") if l.strip()]
        p4v = [r for r in rows if r.get("tag") == "p4vh0" and r.get("seed", 0) == 0]
        fps = []
        for r in p4v:
            thk = "\n".join(x.get("think") or "" for x in r.get("turns", []) if x.get("role") == "assistant")
            flag, h, s = hesitation_loop(thk)
            if flag:
                fps.append((r["id"], h, s))
        print(f"p4vh0 held-out ({len(p4v)} tasks) hesitation_loop hits: {len(fps)} {fps[:3]}")
    print("TOOLBATCH SELFTEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", default="", help="run tasks against STRATA_URL under TAG")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score", default="", help="comma-separated tags to score")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.build:
        build_tasks()
    if a.run:
        if not os.path.isfile(TASKS_OUT):
            build_tasks()
        tasks = jsonl(TASKS_OUT)
        have = {r["id"] for r in jsonl(RUNS_OUT) if r.get("tag") == a.run}
        todo = [t for t in tasks if t["id"] not in have]
        log(f"toolbatch {a.run}: {len(todo)} to run ({len(have)} already done)")
        for rec in poolmap(lambda t: run_task(t, a.run, sum((i + 1) * ord(c) for i, c in enumerate(t["id"])) % 999983), todo, a.workers):
            if rec:
                jsonl(RUNS_OUT, [rec])
                log(f"  done {rec['id']} ({rec['seconds']}s, calls={rec['calls']}, finish={rec['finish']}, defects={len(rec['raw_defects'])})")
    if a.score:
        score_tags([t.strip() for t in a.score.split(",") if t.strip()])


if __name__ == "__main__":
    main()
