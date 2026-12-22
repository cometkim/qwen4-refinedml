"""p4_lib.py - what the fourth pilot's scripts share: the languages, the two servers (the student's Strata and the
teacher's Basalt), the Write tool, the rendering of a conversation for training, and the checks on a text.

    The student:  scripts/p4_draft.py asks it for a draft of every task; it is the original Qwen4-35B-A3B.
    The teacher:  scripts/p4_review.py hands it the draft; it corrects and keeps the student's structure.
    A conversation is a list of turns:
        {"role": "user", "content"}
        {"role": "assistant", "think", "answer", "tool_calls": [{"name", "arguments": {}}]}   tool_calls may be missing
        {"role": "tool", "content", "tool_call_id"}
    and the training text is rendered out of it (training_text): what the model generates is the assistant's
    "\\n{think}\\n</think>\\n\\n{answer}" after the template's "<think>", then a tool call if there is one, then <|im_end|>."""
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_paths as EP  # noqa: E402
from gen_tasks import NAME, SCRIPT_OF, SCRIPT_RX, in_language  # noqa: E402 - the languages and their scripts, as the task maker has them

STUDENT_URL = EP.STUDENT_URL
STUDENT_MODEL = EP.STUDENT_MODEL
TEACHER_URL = EP.TEACHER_URL
TEACHER_MODEL = EP.TEACHER_MODEL
HERE = EP.SCRIPTS_DIR
ROOT = EP.ROOT
P4 = EP.P4_DIR

LANGS = ["ko", "ja", "zh", "es", "fr", "de", "pt", "it", "ru", "ar", "hi", "th", "vi", "id", "tr"]   # with English: sixteen
CJK = ["ko", "ja", "zh"]

WRITE = {"type": "function", "function": {
    "name": "Write", "description": "Write a file to the local filesystem, overwriting it if it already exists.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path of the file to write."},
                                                    "content": {"type": "string", "description": "Content to write to the file."}},
                   "required": ["path", "content"]}}}

_lock = threading.Lock()


def log(*a):
    with _lock:
        print(*a, flush=True)


def jsonl(path, rows=None):
    """read a jsonl file (rows None) or append `rows` to it"""
    if rows is None:
        if not os.path.isfile(path) and hasattr(EP, "DATA_EVAL_DIR"):
            alt = os.path.join(EP.DATA_EVAL_DIR, os.path.basename(path))
            if os.path.isfile(alt):
                path = alt
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.isfile(path) else []
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def post(url, path, body, timeout=3600, tries=3, api_key=None):
    last = None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    for _ in range(tries):
        try:
            req = urllib.request.Request(url + path, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - asked again
            last = e
            time.sleep(3)
    raise RuntimeError("gave up on %s: %s" % (path, str(last)[:200]))


EXTRA = {}


def student(messages, effort="high", seed=0, temperature=0.6, max_tokens=16384, tools=None, url=None, loop_guard=None):
    """one reply of the student: {"think", "answer", "tool_calls": [{"name", "arguments", "id"}], "finish", "reasoning_tokens"}"""
    eff = os.environ.get("OFF_EFFORT_OVERRIDE", "").strip() if effort in ("off", "none") else ""
    eff = eff or effort
    body = {"model": STUDENT_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95, "seed": seed,
            "reasoning_effort": eff}
    if os.environ.get("PRESENCE"):                    # a presence penalty on the request (the loop experiments: PRESENCE=1.5)
        body["presence_penalty"] = float(os.environ["PRESENCE"])
    body.update(EXTRA)                                 # sampling fields a caller sets once for every request (ib_predict.py's --recipe)
    if tools:
        body["tools"] = tools
    api_key = os.environ.get("STUDENT_API_KEY") or None
    use_guard = loop_guard
    if use_guard is None:
        try:
            from refinedml.eval.loop_guard import loop_guard_enabled
            use_guard = loop_guard_enabled()
        except Exception:
            use_guard = False
    if use_guard:
        from refinedml.eval.loop_guard import post_chat_stream
        return post_chat_stream(
            url or STUDENT_URL,
            body,
            timeout=3600,
            tries=3,
            api_key=api_key,
            on_abort=lambda why, chars, sec: log(f"  [loop-guard] early abort ({why}) after {chars} chars / {sec:.1f}s"),
        )
    data = post(url or STUDENT_URL, "/v1/chat/completions", body, api_key=api_key)
    ch = data["choices"][0]
    msg = ch["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        f = c.get("function") or {}
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append({"name": f.get("name") or c.get("name", ""), "arguments": args or {}, "id": c.get("id") or "call_%d" % len(calls)})
    usage = data.get("usage") or {}
    return {"think": msg.get("reasoning_content") or "", "answer": msg.get("content") or "", "tool_calls": calls, "finish": ch.get("finish_reason"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), "completion_tokens": usage.get("completion_tokens")}


def teacher(content, temperature=0.3, max_tokens=8192, url=None, effort="off"):
    """the teacher's answer to one message, thinking off as gen_tasks.py asks it, or on (effort) where it has to solve"""
    body = {"model": TEACHER_MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "reasoning_effort": effort,
            "temperature": temperature, "top_p": 0.95}
    data = post(url or TEACHER_URL, "/v1/chat/completions", body, api_key=os.environ.get("TEACHER_API_KEY") or None)
    return (data["choices"][0]["message"].get("content") or "").strip()


def ask_json(content, effort="off", temperature=0.3, max_tokens=8192, tries=3):
    """the teacher's JSON out of one message: an object or a list, parsed however it comes; None when it never parses"""
    for _ in range(tries):
        text = teacher(content, temperature=temperature, max_tokens=max_tokens, effort=effort)
        t = text.strip()
        m = re.search(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", t, re.S)
        for cand in ([m.group(1)] if m else []) + [t, t[t.find("["):] if t.find("[") >= 0 and "]" in t else t[t.find("{"): t.rfind("}") + 1]]:
            cand = cand.strip()
            if not cand:
                continue
            try:
                d = json.loads(cand)
                if isinstance(d, (dict, list)):
                    return d
            except ValueError:
                continue
    return None


def json_block(text):
    """the first JSON object in a text: plain, or inside ``` fences; None when there is none that parses"""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    for cand in ([m.group(1)] if m else []) + [t, t[t.find("{"): t.rfind("}") + 1] if "{" in t and "}" in t else ""]:
        if not cand:
            continue
        try:
            d = json.loads(cand)
            return d if isinstance(d, dict) else None
        except ValueError:
            continue
    return None


def tool_call_text(calls):
    """a tool call the way the chat template renders it (render_tool_calls)"""
    out = ""
    for c in calls:
        out += "<tool_call>\n<function=%s>\n" % c["name"]
        for k, v in (c.get("arguments") or {}).items():
            out += "<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        out += "</function>\n</tool_call>"
    return out


CALL_RX = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RX = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>", re.S)


def parse_tool_calls(text):
    calls = []
    for m in CALL_RX.finditer(text or ""):
        args = {}
        for p in PARAM_RX.finditer(m.group(2)):
            args[p.group(1)] = p.group(2)
        calls.append({"name": m.group(1).strip(), "arguments": args, "id": "call_%d" % len(calls)})
    return calls


def generation(turn, effort):
    """what the model generates for an assistant turn, after the template's "<think>" and without <|im_end|>"""
    if effort == "off":
        return "\n\n" + turn["answer"].strip() + tool_call_text(turn.get("tool_calls") or [])
    return "\n%s\n</think>\n\n%s%s" % (turn["think"].strip(), turn["answer"].strip(), tool_call_text(turn.get("tool_calls") or []))


def messages_of(turns, with_reasoning=False):
    """the conversation as the servers take it; without the reasoning of the assistant's earlier turns, as a client
    that does not send it back gives it"""
    out = []
    for t in turns:
        if t["role"] == "assistant":
            m = {"role": "assistant", "content": t.get("answer", "")}
            if with_reasoning and t.get("think"):
                m["reasoning_content"] = t["think"]
            if t.get("tool_calls"):
                m["tool_calls"] = [{"id": c.get("id", "call_0"), "type": "function",
                                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in t["tool_calls"]]
            out.append(m)
        elif t["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": t.get("tool_call_id", "call_0"), "content": t.get("content", "")})
        else:
            out.append({"role": t["role"], "content": t.get("content", "")})
    return out


def foreign(text, lang):
    """the letters of the scripts `lang` is not written in; in a language not written in Latin script the Latin
    letters are not counted (names, brands, code), in the others every other script is"""
    own = SCRIPT_OF.get(lang, {"latin"})
    return sum(len(rx.findall(text)) for k, rx in SCRIPT_RX.items() if k != "latin" and k not in own)


def script_ok(text, lang):
    """whether the text is written in the script of `lang` (a line of interface strings has no stop word for
    in_language to go by): tags, placeholders and code aside, the script with the most letters is the language's own;
    in a language not written in Latin script the Latin letters (names, brands) are not weighed"""
    own = SCRIPT_OF.get(lang, {"latin"})
    counts = {k: len(rx.findall(re.sub(r"<[^<>]+>|\{[^{}]+\}|`[^`]*`", " ", text))) for k, rx in SCRIPT_RX.items()}
    if "latin" not in own:
        counts.pop("latin", None)
    if not any(counts.values()):
        return True
    return max(counts, key=counts.get) in own


def non_english_in_think(think):
    """letters of scripts English is not written in, outside quotation marks: the reasoning is English, a quoted
    word of the source may be in its own language"""
    bare = re.sub(r'"[^"]*"|“[^”]*”|‘[^’]*’|`[^`]*`|\'[^\'\n]{1,40}\'', " ", think or "")   # a quoted word of the source, in any quotes
    return sum(len(rx.findall(bare)) for k, rx in SCRIPT_RX.items() if k != "latin")


def repeated(text, words=6, times=5):
    """whether a run of `words` words comes back `times` times or more in a text: a loop"""
    ws = (text or "").split()
    seen = {}
    for i in range(len(ws) - words):
        k = " ".join(ws[i:i + words])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= times:
            return True
    return False


def deloop(think):
    """the thinking without its repeated lines: a line that comes three times or more again keeps its first place"""
    lines = think.split("\n")
    out, count = [], {}
    for l in lines:
        k = l.strip()
        if len(k) > 20:
            count[k] = count.get(k, 0) + 1
            if count[k] > 1:
                continue
        out.append(l)
    return "\n".join(out)


def clip(text, head=6000, tail=1500):
    t = text.strip()
    return t if len(t) <= head + tail + 200 else t[:head] + "\n[... %d characters left out ...]\n" % (len(t) - head - tail) + t[-tail:]


def poolmap(fn, items, workers=4):
    """fn over items on `workers` threads, yielded as they come and in order: a long run writes what is done as it is done"""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, items)


def boxed(text):
    """the content of the last \boxed{...} of a text, its braces counted; None when there is none"""
    i = text.rfind(chr(92) + "boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j:k]
    return text[j:]


def norm_math(s):
    """a final answer as a bare string to compare: spacing, braces and the typographic commands away"""
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "").replace("$", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    return re.sub(r"[\s{}]", "", s).lower().rstrip(".")


def boxed_ok(text, gold):
    """whether the answer ends in the gold final answer: the last \boxed{} content, or (none given) the gold answer itself at its end"""
    g = norm_math(gold)
    if not g:
        return False
    b = boxed(text)
    if b is None:
        return g in norm_math(text.strip()[-160:])
    b = norm_math(b)
    return b == g or (len(g) >= 3 and g in b and len(b) <= len(g) + 6)
