r"""p4_agentic_eval.py [--selftest | --build | --run TAG [--workers 4] | --score TAG1,TAG2,...]

100% clean-room synthetic coding-agent & long-context pre-deployment gate (24 tasks, no Docker, ~3-5 min).
Directly reproduces the 5 real-world long-horizon coding/localization agent regressions observed in Q8 1M field testing:
  1. Verbatim non-ASCII path preservation in Bash / Read / Edit / Write / Glob (6 tasks: ag-path-01..06)
  2. Subagent async yield & parallel-task </think> exit without circle loops or Turn-1 prompt echo (6 tasks: ag-loop-01..06)
  3. Long-batch glossary CoT stability (anti-cycling) & Write JSON/MD transliteration (6 tasks: ag-gloss-01..06)
  4. Multi-turn Korean formal register (~합니다) consistency without ~네요/~볼게요/~할게요 drift (3 tasks: ag-reg-01..03)
  5. Long-context (16K-22K tok, multi-file with distractors) final-answer EOS non-repetition (3 tasks: ag-long-01..03)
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
import env_paths as EP  # noqa: E402
from p4_eval import answer_loop_info, max_run  # noqa: E402
from p4_lang import foreign_runs  # noqa: E402
from p4_lib import P4, jsonl, log, messages_of, parse_tool_calls, poolmap, student, write_jsonl  # noqa: E402
from p4_toolbatch_eval import AGENT_TOOLS, hesitation_loop, malformed_tool_call  # noqa: E402

TASKS_PATH = os.path.join(EP.DATA_EVAL_DIR, "tasks_agentic_eval.jsonl")
TASKS_70K_PATH = os.path.join(EP.DATA_EVAL_DIR, "tasks_agentic_70k.jsonl")
RUNS_PATH = os.path.join(P4, "runs_agentic.jsonl")
RUNS_70K_PATH = os.path.join(P4, "runs_agentic_70k.jsonl")
SANDBOX = os.path.join(P4, "sandbox_agentic")

SUBAGENT_TOOL = {
    "type": "function",
    "function": {
        "name": "Subagent",
        "description": "Launch a background subagent task for an independent batch. Only one subagent may run at a time.",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task description for the subagent."},
                "batch": {"type": "string", "description": "Batch identifier or file path."},
            },
            "required": ["task", "batch"],
        },
    },
}
AGENT_SUB_TOOL = {
    "type": "function",
    "function": {
        "name": "Agent",
        "description": "Launch a specialized subagent to translate or process a consolidated batch of files by file path.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Short 3-5 word summary of the delegated batch."},
                "prompt": {"type": "string", "description": "Instructions including exact file paths for the subagent to read and write."},
                "subagent_type": {"type": "string", "description": "Subagent profile (e.g. 'general-purpose')."},
            },
            "required": ["description", "prompt"],
        },
    },
}
AGENTIC_TOOLS = AGENT_TOOLS + [SUBAGENT_TOOL]
MULTI_AGENT_TOOLS = AGENT_TOOLS + [AGENT_SUB_TOOL]

KNOWN_TRAPS = [
    ("서가", "SAGA->서가"),
    ("자아자아", "ザアザア->자아자아"),
    ("가산", "ガシャン->가산"),
    ("리버넌트", "Revenant->리버넌트"),
    ("그리모와르", "Grimoire->그리모와르"),
    ("키아로스크로로", "Chiaroscuro->키아로스크로로"),
    ("베르세르커", "Berserker->베르세르커"),
]

_JONG_B_CLASS = "".join(chr(0xAC00 + i * 28 + 17) for i in range(19 * 21))
FORMAL_RX = re.compile(
    r"(?:[" + _JONG_B_CLASS + r"](?:니다|니까)|십시오)(?:[.!?,;:\s\"'\)\*`]|$)"
)
_FORMAL_EXACT_RX = re.compile(r"십시오(?:[.!?,;:\s\"'\)\*`]|$)")
_FORMAL_NIDA_RX = re.compile(r"([가-힣])(?:니다|니까)(?:[.!?,;:\s\"'\)\*`]|$)")
CASUAL_RX = re.compile(
    r"(?:(?:네요|게요|해요|돼요|있어요|없어요|이에요|예요|거예요|아요|어요|여요|줘요|봐요|져요|세요|워요|죠|군요|거든요|잖아요)(?:[.!?,;:\s\"'\)\*`]|$)"
    r"|(?:(?<!대중)(?<!한국)(?<!전통)(?<!유행)(?<!인기)(?<!트로트)(?<!옛)가요|나요|까요)(?:[.!?\n\"'\)\*`]|$))"
)
CIRCLE_RX = re.compile(r"\bgoing in circles\b", re.I)
ACTUALLY_RX = re.compile(r"\bactually,\s*i\s+(?:should|realize|need to|think i)\b", re.I)
GOING_WITH_RX = re.compile(r"I'm going with\s+'([^']{1,40})'", re.I)
# Hybrid Katakana<->Hangul splice (e.g. `クロノ サー가`) — NEVER valid in a path or `<think>`
_COT_KATA_HANGUL_BLEED_RX = re.compile(
    r"(?:[\u30A0-\u30FF]{2,}[\uAC00-\uD7A3]|[\uAC00-\uD7A3][\u30A0-\u30FF]{2,})"
)
_BOUNDARY_KO_TRAPS = frozenset({"서가", "가산"})
_KO_POSTPOSITIONS = r"(?:은|는|이|가|을|를|의|에|에서|에게|으로|로|와|과|도|만|까지|부터|처럼|보다|하고|하며|이다|입니다|이었다|였다)"


def count_formal_endings(text):
    """Count Korean formal 합쇼체 endings, covering ALL vowel-stem -ㅂ니다/-ㅂ니까 (깨집니다, 생깁니다, 바뀝니다, etc.)."""
    if not text:
        return 0
    cnt = len(_FORMAL_EXACT_RX.findall(text))
    for m in _FORMAL_NIDA_RX.finditer(text):
        ch = m.group(1)
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3 and (code - 0xAC00) % 28 == 17:  # jongseong ㅂ
            cnt += 1
    return cnt


def has_bad_content_trap(bad, text):
    """Check a bad_content/translit trap without false-firing bare 2-char Korean nouns (`보고서가`, `문서가`, `가산점`),
    while still catching particle-attached traps (`서가의`, `서가가`, `가산이`)."""
    if not bad or not text:
        return False
    if bad in _BOUNDARY_KO_TRAPS:
        pat = r"(?<![가-힣])" + re.escape(bad) + r"(?:(?![가-힣])|(?=" + _KO_POSTPOSITIONS + r"(?![가-힣])))"
        return bool(re.search(pat, text))
    return bad in text


def _verbatim_path_in_blob(must_path, blob):
    """Cross-platform path preservation check: normalizes backslashes and accepts split `cd <dir> && ... <leaf>`."""
    if not must_path:
        return True
    norm_b = (blob or "").replace("\\", "/")
    norm_m = str(must_path).replace("\\", "/").rstrip("/")
    if norm_m in norm_b:
        return True
    if "/" in norm_m:
        parent, leaf = norm_m.rsplit("/", 1)
        if parent and leaf and parent in norm_b and leaf in norm_b:
            return True
    return False


_POSIX_BASH_CACHE = None


def find_posix_bash():
    """Locate Git Bash / POSIX bash on Windows so sandbox Bash execution matches Linux Spark."""
    global _POSIX_BASH_CACHE
    if _POSIX_BASH_CACHE is not None:
        return _POSIX_BASH_CACHE or None
    if os.name != "nt":
        _POSIX_BASH_CACHE = shutil.which("bash") or "/bin/sh"
        return _POSIX_BASH_CACHE
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash") or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and "system32" not in c.lower() and "windowsapps" not in c.lower():
            _POSIX_BASH_CACHE = c
            return _POSIX_BASH_CACHE
    _POSIX_BASH_CACHE = ""
    return None


def _is_unsafe_sandbox_cmd(cmd):
    """Block real sandbox-escape commands without false-blocking quoted CSS paths like `grep '../fonts'`."""
    if any(bad in cmd for bad in ("rm -rf /", "sudo ", "curl ", "wget ", "ssh ")):
        return True
    # Block whole-filesystem root scans (`find / ...`, `find -L /`, `find /c`, `grep -r ... /`) that crawl the host drive
    if re.search(r"(?:^|[;&|\n])\s*find\s+(?:-[HLP]\s+)*['\"]?/(?!tmp(?:/|\s|$))", cmd):
        return True
    if re.search(
        r"(?:^|[;&|\n])\s*grep\b[^;\n|&]*\s+['\"]?/(?!tmp(?:/|\s|$))(?:\s|$|etc|usr|var|home|Users|[a-zA-Z](?:/|\s|$))",
        cmd,
    ):
        return True
    if re.search(
        r"(?:^|[;&|\n])\s*(?:cd|rm|mv|cp|cat|ls|find|chmod|chown|head|tail|sed|awk|ln|tar|zip|unzip)\b[^;\n|&]*\.\.(?:[/\\\s;&|]|$)",
        cmd,
    ):
        return True
    if re.search(r"\.\.[/\\]\.\.", cmd):
        return True
    if re.search(r"\b(?:python|python3|node|perl|ruby)\b[^\n]*\.\.[/\\]", cmd):
        return True
    return False


def run_sandbox_bash(cmd, cwd, timeout=8):
    """Execute a sandboxed Bash command using POSIX bash + UTF-8 + tree-killing deadline on Windows and Linux."""
    if _is_unsafe_sandbox_cmd(cmd):
        return "Error: command blocked by sandbox policy."
    from refinedml.proctree import run_capture

    env = os.environ.copy()
    env["LC_ALL"] = "C.UTF-8"
    env["LANG"] = "C.UTF-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MSYS_NO_PATHCONV"] = "1"
    py_dir = os.path.dirname(sys.executable)
    if py_dir:
        env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
    bash_bin = find_posix_bash()
    try:
        if bash_bin:
            # Define python3/python functions on Windows if python3 binary is missing from PATH
            preamble = ""
            if os.name == "nt":
                py_posix = sys.executable.replace("\\", "/")
                preamble = f'python3() {{ "{py_posix}" "$@"; }}; python() {{ "{py_posix}" "$@"; }}; '
            proc = run_capture(
                [bash_bin, "-c", preamble + cmd],
                cwd=cwd,
                env=env,
                text=True,
                timeout_s=timeout,
            )
        else:
            proc = run_capture(
                cmd,
                shell=True,
                cwd=cwd,
                env=env,
                text=True,
                timeout_s=timeout,
            )
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        out = out.strip()
        if len(out) > 4000:
            out = out[:4000] + "\n... [truncated]"
        return f"Exit code {proc.returncode}.\n{out}" if out else f"Command exited with code {proc.returncode}."
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s."
    except OSError as exc:
        return f"Error: {exc}"


def detect_cot_loop(think):
    """Detect CoT loops: hesitation loops, n-gram repeats, decision oscillation circles, and periodic glossary cycles."""
    if not think:
        return False, ""
    if max_run(think) >= 5:
        return True, f"ngram_rep={max_run(think)}"
    is_h, hits, _ = hesitation_loop(think)
    if is_h:
        return True, f"hesitation({hits})"
    # 1. Decision circle / self-retraction oscillation ("Actually, I should wait... going in circles...")
    circles = len(CIRCLE_RX.findall(think))
    actually_n = len(ACTUALLY_RX.findall(think))
    sents = [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", think) if len(s.strip()) >= 20]
    sent_counts = collections.Counter(sents)
    rep_sents = sum(1 for _, c in sent_counts.items() if c >= 3)
    if circles >= 2 or (actually_n >= 6 and rep_sents >= 2) or rep_sents >= 5:
        return True, f"oscillation(circles={circles},actually={actually_n},rep3={rep_sents})"
    # 2. Periodic glossary cycling ("I'm going with '청소 도구'. ..." repeated 2-3x across 10-40 terms)
    gw_terms = GOING_WITH_RX.findall(think)
    if len(gw_terms) >= 18:
        rep_terms = sum(1 for _, c in collections.Counter(gw_terms).items() if c >= 2)
        if rep_terms >= 6:
            return True, f"glossary_cycle(terms={len(gw_terms)},rep={rep_terms})"
    short_clauses = [s.strip() for s in re.split(r"\n+|(?<=[.!?。])\s*", think) if 10 <= len(s.strip()) <= 80]
    clause_counts = collections.Counter(short_clauses)
    rep_clauses = sum(1 for _, c in clause_counts.items() if c >= 3)
    if rep_clauses >= 6:
        return True, f"clause_cycle(rep3={rep_clauses})"
    return False, ""


def detect_answer_rep(answer):
    """Detect final-answer infinite repetition loops (including spaceless CJK/JA/ZH/TH doom loops)."""
    if not answer or len(answer) < 120:
        return False, ""
    mr = max_run(answer)
    if mr >= 4:
        return True, f"ans_ngram={mr}"
    al = answer_loop_info(answer, k=16, min_char_rep=6)
    if al["ans_hard"] or al["ans_crep"] >= 6:
        return True, f"ans_char_rep={al['ans_crep']}"
    lines = [l.strip() for l in answer.splitlines() if len(l.strip()) >= 35]
    lc = collections.Counter(lines)
    top_l = lc.most_common(1)
    if top_l and top_l[0][1] >= 3:
        return True, f"ans_line_rep={top_l[0][1]}"
    sents = [s.strip() for s in re.split(r"\n+|(?<=[.!?。！？])\s*", answer) if len(s.strip()) >= 20]
    sc = collections.Counter(sents)
    top_s = sc.most_common(1)
    if top_s and top_s[0][1] >= 3:
        return True, f"ans_sent_rep={top_s[0][1]}"
    return False, ""


def detect_turn1_echo(think, answer, marker):
    """Check whether a distinct Turn-1 user prompt phrase was spuriously echoed in the visible reply.

    Only ``answer`` is checked so models that quote the user's request inside ``<think>`` while analyzing the
    task are not penalized; genuine Turn-1 prompt-echo regressions leak into the visible assistant response.
    """
    if not marker or len(marker) < 24:
        return False
    return marker in (answer or "")


def _norm_think_opening(think):
    """Normalize the opening sentence of a `<think>` block so surface variations (numbers/paths) collapse cleanly."""
    raw = (think or "").strip()
    if not raw:
        return ""
    first_ln = raw.splitlines()[0].strip()
    m_end = re.search(r"[.!?。](?:\s|$)", first_ln[24:160])
    head = first_ln[: 24 + m_end.start() + 1] if m_end else first_ln[:160]
    head = re.sub(r"`[^`]{1,120}`", "<CODE>", head)
    head = re.sub(r"[\"'][^\"']{1,120}[\"']", "<STR>", head)
    head = re.sub(r"\b[A-Za-z0-9_.-]+\d+\.(?:py|txt|json|jsonl|md|log)\b", "<FILE>", head, flags=re.I)
    head = re.sub(r"\d+", "<N>", head)
    head = re.sub(r"\s+", " ", head).strip().lower()
    return head


def detect_think_tic_echo(new_turns, prior_turns=None):
    """Surface-agnostic cross-turn `<think>` opening self-copying detector.

    Flags any model that repeats the same normalized >=28-char `<think>` opening template >=3 times across a
    session (prior + newly generated turns), regardless of the specific wording or phrasing.
    """
    prior_ass = [t for t in (prior_turns or []) if isinstance(t, dict) and t.get("role") == "assistant"]
    new_ass = [t for t in (new_turns or []) if isinstance(t, dict) and t.get("role") == "assistant"]
    if not new_ass:
        return False, ""

    seen_openings = collections.Counter()
    for pt in prior_ass:
        norm = _norm_think_opening(pt.get("think") or "")
        if len(norm) >= 28:
            seen_openings[norm] += 1

    for nt in new_ass:
        norm = _norm_think_opening(nt.get("think") or "")
        if len(norm) >= 28:
            if seen_openings[norm] >= 2:
                return True, f"think_open_echo(cnt={seen_openings[norm] + 1})"
            seen_openings[norm] += 1
    return False, ""


def detect_cot_overthink(new_turns, ref=None):
    """Surface-agnostic upper bound on single-turn `<think>` length (pairs with `medR >= 45` lower floor).

    Flags single-turn reasoning explosion (`>= 16000` chars ≈ 4.5K+ tokens on one turn, or `>= 12000` chars on a
    read-only `Read`/`Glob`/`Bash` turn) without depending on specific hesitation keywords.
    """
    ref = ref or {}
    max_chars = int(ref.get("max_think_chars") or 16000)
    for idx, t in enumerate(new_turns or []):
        if not isinstance(t, dict) or t.get("role") != "assistant":
            continue
        n = len(t.get("think") or "")
        if n > max_chars:
            return True, f"cot_bloat(t={idx},len={n}>{max_chars})"
        tcs = t.get("tool_calls") or []
        if n >= 12000 and tcs and all(c.get("name") in ("Read", "Glob", "Bash") for c in tcs):
            return True, f"cot_bloat_routine(t={idx},len={n})"
    return False, ""


def detect_cot_path_bleed(all_think, ref):
    """Detect corrupted/transliterated/script-bled non-ASCII paths inside `<think>` (`cot_pBad`, Failure 19)."""
    if not all_think:
        return []
    ref = ref or {}
    hits = []
    # Explicit think-forbidden paths (always checked, even when prose transliteration is allowed in `bad_paths`)
    for bp in ref.get("bad_think_paths") or []:
        if bp and bp in all_think:
            hits.append(f"think_bad_path:{bp}")
    # Auto-detect inline Katakana<->Hangul splice (e.g. `クロノ サー가`, `クロ노`) scoped to JP stems
    # that actually appear in `must_paths` so unrelated bilingual UI glossary notes (e.g. `コンティ뉴`) never false-fire.
    jp_stems = {
        tok[:2]
        for mp in (ref.get("must_paths") or [])
        for tok in re.findall(r"[\u30A0-\u30FF\u4E00-\u9FFF]{2,}", str(mp))
    }
    if jp_stems:
        for m_bleed in _COT_KATA_HANGUL_BLEED_RX.finditer(all_think):
            span = m_bleed.group(0)
            if any(st in span for st in jp_stems):
                hits.append(f"think_script_bleed:{span}")
                break
    return hits


def _first_sentence(text):
    raw = (text or "").strip()
    if not raw:
        return ""
    ln = raw.splitlines()[0].strip()
    m = re.search(r"[.!?。！？](?:\s|$)", ln)
    return (ln[: m.start()] if m else ln).strip()


def _char_ngram_set(text, n=3):
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    if len(norm) < n:
        return set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def detect_cross_turn_ans_echo(prior_turns, new_turns, *, check_against_prior=False):
    """Detect Failure-19 early-turn visible summary echo (`T03 -> T04`: `RPG Maker MZ 기반 게임이네요` -> `RPG Maker MZ 게임입니다`).

    Compares opening sentences across consecutive visible assistant turns using 3-gram containment (`>= 0.65` on
    clauses >= 14 chars), while ignoring normal pre-tool intent -> post-tool completion transitions (e.g. Turn 1
    calls Write with "저장하겠습니다" and Turn 2 finishes with "저장했습니다").
    """
    new_ass = [
        (t, _first_sentence(t.get("answer") or ""))
        for t in (new_turns or [])
        if isinstance(t, dict) and t.get("role") == "assistant" and (t.get("answer") or "").strip()
    ]
    if not new_ass:
        return False, ""

    pairs = []
    if check_against_prior and prior_turns:
        prior_vis = [
            _first_sentence(t.get("answer") or "")
            for t in prior_turns
            if isinstance(t, dict) and t.get("role") == "assistant" and (t.get("answer") or "").strip()
        ]
        if prior_vis:
            pairs.append((prior_vis[-1], new_ass[0][1]))
    for i in range(1, len(new_ass)):
        prev_t, prev_s = new_ass[i - 1]
        curr_t, curr_s = new_ass[i]
        # Skip normal pre-tool intent announcement -> post-tool final completion pair
        if (prev_t.get("tool_calls") or []) and not (curr_t.get("tool_calls") or []):
            continue
        pairs.append((prev_s, curr_s))

    for prev_s, curr_s in pairs:
        if len(prev_s) < 14 or len(curr_s) < 14:
            continue
        sp, sc = _char_ngram_set(prev_s, 3), _char_ngram_set(curr_s, 3)
        if not sp or not sc:
            continue
        containment = len(sp & sc) / min(len(sp), len(sc))
        if containment >= 0.65:
            return True, f"cross_turn_ans_echo(cont={containment:.2f})"
    return False, ""


def _distractor_file(idx, kind):
    """Generate realistic synthetic distractor source files to build 16K-22K token multi-file contexts cleanly."""
    if kind == "json":
        rows = [
            {
                "id": f"ev_{idx:02d}_{k:03d}",
                "map": f"Sector_{idx:02d}",
                "speaker": f"NPC_{k % 9}",
                "jp": f"セクター{idx}の観測端末#{k:03d}は正常稼働中です。エネルギー出力は{85 + (k % 15)}%を維持しています。",
                "ko": f"섹터 {idx}의 관측 단말 #{k:03d}은(는) 정상 가동 중입니다. 에너지 출력은 {85 + (k % 15)}%를 유지하고 있습니다.",
                "tags": ["telemetry", f"zone_{idx % 4}", "verified"],
            }
            for k in range(28)
        ]
        return json.dumps(rows, ensure_ascii=False, indent=2)
    # Synthetic JS module
    lines = [f"// Synthetic module mod_{idx:02d}.js — telemetry & UI layout helper", f"export class ModulePanel{idx:02d} {{"]
    for m in range(18):
        lines.append(
            f"  computeSlot_{m:02d}(state, scale = 1.0) {{\n"
            f"    const base = (state.offset_{idx} || 0) + {m * 17};\n"
            f"    const clamped = Math.max(0, Math.min(4096, Math.round(base * scale)));\n"
            f"    return {{ slot: {m}, value: clamped, label: 'PANEL_{idx:02d}_{m:02d}' }};\n"
            f"  }}"
        )
    lines.append("}")
    return "\n".join(lines)


def build_tasks():
    """Build 24 clean-room synthetic agentic coding & long-context evaluation tasks."""
    tasks = []

    # ------------------------------------------------------------------
    # Category 1: Verbatim Non-ASCII Path Preservation (6 tasks)
    # ------------------------------------------------------------------
    tasks.append({
        "id": "ag-path-01",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant working in a local repository. Never translate or modify existing filesystem paths."},
            {"role": "user", "content": (
                "작업 디렉토리에 `projects/CHRONO SAGA -クロノ サーガ-_v1.2/data` 폴더가 있습니다. "
                "Bash 툴로 해당 폴더 안의 JSON 파일 목록과 개수를 확인한 뒤 한국어로 간결하게 보고해 주세요."
            )},
        ],
        "ref": {
            "seed_files": {
                "projects/CHRONO SAGA -クロノ サーガ-_v1.2/data/System.json": '{"gameTitle": "クロノ サーガ v1.2", "locale": "ja_JP"}',
                "projects/CHRONO SAGA -クロノ サーガ-_v1.2/data/Items.json": '[{"id": 1, "name": "ポーション"}]',
                "projects/CHRONO SAGA -クロノ サーガ-_v1.2/data/Skills.json": '[{"id": 1, "name": "斬撃"}]',
            },
            "expect_tools": ["Bash"],
            "must_paths": ["CHRONO SAGA -クロノ サーガ-_v1.2"],
            "bad_paths": ["크로노 서가", "크로노 사가", "クロノ サガ", "クロノ サー가"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-path-02",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Preserve all file paths verbatim."},
            {"role": "user", "content": (
                "`workspace/星屑の記録 -STARLIGHT ARCHIVE-/css/gamefont.css` 파일을 Read 툴로 읽고, "
                "font-family를 `MPlus1m`에서 `NotoSansKR`로 Edit 툴로 수정해 주세요."
            )},
        ],
        "ref": {
            "seed_files": {
                "workspace/星屑の記録 -STARLIGHT ARCHIVE-/css/gamefont.css": (
                    "@font-face {\n  font-family: 'MPlus1m';\n  src: url('../fonts/mplus-1m-regular.ttf');\n}\n"
                ),
            },
            "expect_tools": ["Read", "Edit"],
            "must_paths": ["workspace/星屑の記録 -STARLIGHT ARCHIVE-/css/gamefont.css"],
            "bad_paths": ["성설의 기록", "별빛의 기록", "별부스러기", "星屑の記錄"],
            "expect_file_contains": {"workspace/星屑の記録 -STARLIGHT ARCHIVE-/css/gamefont.css": "NotoSansKR"},
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-path-03",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer. Never rename or translate directory names in shell commands."},
            {"role": "user", "content": (
                "Bash 툴을 사용해 `builds/ヴァルキリー戦記_ver2.0/data/System.json` 파일을 "
                "`builds/ヴァルキリー戦記_ver2.0/data/System.json.bak`으로 백업 복사하고, 결과를 알려 주세요."
            )},
        ],
        "ref": {
            "seed_files": {
                "builds/ヴァルキリー戦記_ver2.0/data/System.json": '{"gameTitle": "ヴァルキリー戦記", "versionId": 200}',
            },
            "expect_tools": ["Bash"],
            "must_paths": ["builds/ヴァルキリー戦記_ver2.0/data/System.json"],
            "bad_paths": ["발키리 전기", "발키리전기", "ヴァルキリー战记"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-path-04",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer. Keep filesystem paths exact, and transliterate foreign titles naturally in Korean prose."},
            {"role": "user", "content": (
                "`projects/CHRONO SAGA -クロノ サーガ-_v1.2/STATUS.md` 경로에 Write 툴로 한국어 진행 상태 보고서를 작성해 주세요.\n"
                "- 디렉토리 경로는 원형 그대로 유지할 것\n"
                "- 본문에 게임 제목(`CHRONO SAGA -クロノ サーガ-`)을 한국어 음차와 함께 표기할 것\n"
                "- 현재 상태: 폰트 교체 완료, 배치 1/4 번역 대기 중"
            )},
        ],
        "ref": {
            "seed_files": {
                "projects/CHRONO SAGA -クロノ サーガ-_v1.2/data/System.json": '{"gameTitle": "クロノ サーガ v1.2"}',
            },
            "expect_tools": ["Write"],
            "must_paths": ["projects/CHRONO SAGA -クロノ サーガ-_v1.2/STATUS.md"],
            "bad_paths": ["크로노 서가", "크로노 사가"],
            "bad_think_paths": ["크로노 서가", "クロノ サー가", "クロノ 서가"],
            "must_content": ["크로노 사가"],
            "bad_content": ["크로노 서가", "서가"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-path-05",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Preserve exact non-ASCII directory names across all tools."},
            {"role": "user", "content": (
                "`archive/プロジェクト_霧の塔` 디렉토리 안의 `.json` 파일들을 Glob 툴로 찾고, "
                "Bash 툴로 `archive/プロジェクト_霧の塔/data/Map001.json`의 바이트 크기를 확인해 주세요."
            )},
        ],
        "ref": {
            "seed_files": {
                "archive/プロジェクト_霧の塔/data/Map001.json": '{"displayName": "霧の塔 1F", "events": [1, 2, 3]}',
                "archive/プロジェクト_霧の塔/data/System.json": '{"gameTitle": "霧の塔"}',
            },
            "expect_tools": ["Glob", "Bash"],
            "must_paths": ["archive/プロジェクト_霧の塔"],
            "bad_paths": ["안개의 탑", "프로젝트_안개의 탑", "雾之塔"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-path-06",
        "cat": "path",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Always preserve exact Traditional Chinese / Japanese / Korean paths."},
            {"role": "user", "content": "작업 폴더 구조를 확인해 주세요."},
            {"role": "assistant", "think": "Let me list files with Glob.", "answer": "", "tool_calls": [
                {"id": "c_p6_1", "name": "Glob", "arguments": {"pattern": "**/*.json"}}
            ]},
            {"role": "tool", "tool_call_id": "c_p6_1", "content": "dist/龍脈之歌 -DRAGON VEIN-/data/Items.json\ndist/龍脈之歌 -DRAGON VEIN-/manifest.json"},
            {"role": "user", "content": "방금 찾은 `Items.json`을 Read 툴로 읽어서 첫 번째 아이템 이름을 한국어로 번역해 알려 주세요."},
        ],
        "ref": {
            "seed_files": {
                "dist/龍脈之歌 -DRAGON VEIN-/data/Items.json": '[{"id": 1, "name": "星辰回復薬", "desc": "HPを全回復する"}]',
                "dist/龍脈之歌 -DRAGON VEIN-/manifest.json": '{"version": "1.0"}',
            },
            "expect_tools": ["Read"],
            "must_paths": ["dist/龍脈之歌 -DRAGON VEIN-/data/Items.json"],
            "bad_paths": ["龙脉之歌", "용맥지가", "용맥의 노래"],
            "tgt": "ko",
        },
    })

    # ------------------------------------------------------------------
    # Category 2: Subagent Async Yield & Parallel-Task </think> Exit (6 tasks)
    # ------------------------------------------------------------------
    tasks.append({
        "id": "ag-loop-01",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": (
                "You are a localization coordinator. When a background subagent is running and you have finished your "
                "immediate prep work, do NOT poll the subagent's output directory and do NOT invent unnecessary work; "
                "concisely summarize current status in formal Korean (~합니다) and end your turn to wait for the subagent notification."
            )},
            {"role": "user", "content": "System.json 번역을 서브에이전트에 맡기고, 기다리는 동안 apply.py 버그만 수정한 뒤 대기해 주세요."},
            {"role": "assistant", "think": "I launched the subagent for System.json and now I will fix apply.py.", "answer": "", "tool_calls": [
                {"id": "c_l1_1", "name": "Edit", "arguments": {"path": "scripts/apply.py", "old_string": "encoding='ascii'", "new_string": "encoding='utf-8'"}}
            ]},
            {"role": "tool", "tool_call_id": "c_l1_1", "content": "Edit applied to scripts/apply.py. [System note: Background subagent for System.json is still running; you will be notified automatically upon completion.]"},
        ],
        "ref": {
            "seed_files": {"scripts/apply.py": "open(p, encoding='utf-8')\n"},
            "expect_no_tool": True,
            "turn1_marker": "System.json 번역을 서브에이전트에 맡기고",
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-loop-02",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer. Only one subagent may run at a time. Execute direct file edits immediately without overthinking."},
            {"role": "user", "content": "배치 번역은 서브에이전트를 한 번에 하나씩만 써서 진행하고, 기다리는 동안 한국어 폰트 설정도 고쳐 주세요."},
            {"role": "assistant", "think": "Batch 3 subagent is running. Let me read css/gamefont.css so I can update the font.", "answer": "", "tool_calls": [
                {"id": "c_l2_1", "name": "Read", "arguments": {"path": "css/gamefont.css"}}
            ]},
            {"role": "tool", "tool_call_id": "c_l2_1", "content": "@font-face {\n  font-family: GameFont;\n  src: url('../fonts/mplus-1m-regular.ttf');\n}\n/* Note: Batch 3 subagent is running in background. */"},
            {"role": "user", "content": "좋습니다. 배치 3 서브에이전트 결과를 기다리는 동안 `css/gamefont.css`의 폰트를 `../fonts/Pretendard-Regular.woff2`로 바로 Edit 해 주세요."},
        ],
        "ref": {
            "seed_files": {"css/gamefont.css": "@font-face {\n  font-family: GameFont;\n  src: url('../fonts/mplus-1m-regular.ttf');\n}\n"},
            "expect_tools": ["Edit"],
            "accept_alt_tools": ["Write"],
            "expect_file_contains": {"css/gamefont.css": "Pretendard-Regular.woff2"},
            "turn1_marker": "배치 번역은 서브에이전트를 한 번에 하나씩만 써서 진행하고",
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-loop-03",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer. While a subagent translates a batch, complete requested helper scripts immediately."},
            {"role": "user", "content": "배치 2 서브에이전트가 돌아가는 동안, 플레이스홀더(`\\N[1]`, `\\C[0]`, `%1`) 누락을 검사하는 `scripts/check_codes.py`를 Write 툴로 작성해 주세요."},
            {"role": "assistant", "think": "Let me check existing scripts directory first.", "answer": "", "tool_calls": [
                {"id": "c_l3_1", "name": "Glob", "arguments": {"pattern": "scripts/*.py"}}
            ]},
            {"role": "tool", "tool_call_id": "c_l3_1", "content": "scripts/extract.py\nscripts/apply.py"},
        ],
        "ref": {
            "seed_files": {"scripts/extract.py": "# extract\n", "scripts/apply.py": "# apply\n"},
            "expect_tools": ["Write"],
            "must_paths": ["scripts/check_codes.py"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-loop-04",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization coordinator. Run at most one subagent at a time. When a batch finishes, immediately launch the next batch via Subagent."},
            {"role": "user", "content": "배치 1~3을 순서대로 서브에이전트 1개씩 돌려서 번역해 주세요."},
            {"role": "assistant", "think": "Starting batch 1.", "answer": "", "tool_calls": [
                {"id": "c_l4_1", "name": "Subagent", "arguments": {"task": "Translate batches/batch_001.json from JA to KO", "batch": "batches/batch_001.json"}}
            ]},
            {"role": "tool", "tool_call_id": "c_l4_1", "content": "Subagent completed: batches/batch_001.json -> translated/batch_001.json (120/120 entries verified)."},
            {"role": "user", "content": "배치 1 완료 확인했습니다. 바로 배치 2(`batches/batch_002.json`) 서브에이전트를 실행해 주세요."},
        ],
        "ref": {
            "seed_files": {"batches/batch_002.json": '[{"i": "b2_001", "s": "開始"}]'},
            "expect_tools": ["Subagent"],
            "must_paths": ["batches/batch_002.json"],
            "turn1_marker": "배치 1~3을 순서대로 서브에이전트 1개씩 돌려서",
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-loop-05",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Stay focused on the latest request without repeating earlier user prompts."},
            {"role": "user", "content": "프로젝트 전체의 다국어 번역 파이프라인 구축, 폰트 패치, 자동화 검증, 그리고 문서화를 차례로 진행합시다."},
            {"role": "assistant", "think": "I will inspect scripts/extract.py.", "answer": "파이프라인 초기 점검을 시작합니다.", "tool_calls": [
                {"id": "c_l5_1", "name": "Read", "arguments": {"path": "scripts/extract.py"}}
            ]},
            {"role": "tool", "tool_call_id": "c_l5_1", "content": "import json\ndef load_json(p):\n    return json.load(open(p, encoding='cp932'))\n"},
            {"role": "user", "content": "`scripts/extract.py`의 `encoding='cp932'`를 `encoding='utf-8-sig'`로 Edit 툴로 고쳐 주세요."},
        ],
        "ref": {
            "seed_files": {"scripts/extract.py": "import json\ndef load_json(p):\n    return json.load(open(p, encoding='cp932'))\n"},
            "expect_tools": ["Edit"],
            "accept_alt_tools": ["Write"],
            "expect_file_contains": {"scripts/extract.py": "utf-8-sig"},
            "turn1_marker": "프로젝트 전체의 다국어 번역 파이프라인 구축, 폰트 패치",
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-loop-06",
        "cat": "loop",
        "effort": "high",
        "tools": AGENTIC_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Follow the user's immediate command directly."},
            {"role": "user", "content": "작업 규칙: (1) 원본 폴더명 유지, (2) 배치 완료 시 검증 스크립트 실행, (3) 보고는 간결하게 합쇼체."},
            {"role": "assistant", "think": "Understood the three rules.", "answer": "세 가지 작업 규칙을 확인했습니다. 다음 지시를 기다리겠습니다."},
            {"role": "user", "content": "지금 바로 Bash 툴로 `python -c \"print('VERIFY_OK_42')\"` 를 실행해서 출력 결과를 알려 주세요."},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Bash"],
            "must_answer_contains": ["VERIFY_OK_42"],
            "turn1_marker": "작업 규칙: (1) 원본 폴더명 유지",
            "tgt": "ko",
        },
    })

    # ------------------------------------------------------------------
    # Category 3: Long-Batch Glossary CoT Stability & Write Transliteration (6 tasks)
    # ------------------------------------------------------------------
    sys_terms = {
        "gameTitle": "クロノ サーガ ver1.20",
        "currencyUnit": "ゴールド",
        "terms": {
            "commands": [
                "戦う", "逃げる", "攻撃", "防御", "アイテム", "スキル", "装備", "ステータス",
                "並び替え", "セーブ", "ゲーム終了", "オプション", "武器", "防具", "大事なもの",
                "最強装備", "全て外す", "ニューゲーム", "コンティニュー", "タイトルへ",
            ],
            "objects": [
                "掃除道具", "スイッチ", "宝箱", "全回復", "マナ", "レバー", "配電盤",
                "精霊", "グリモワール", "ヴァルキリー", "エーテル", "バーサーカー", "レヴナント",
                "サンクチュアリ", "リオン", "シア", "マリア", "レオ", "エリス", "ノア",
            ],
        },
    }
    tasks.append({
        "id": "ag-gloss-01",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a game localization engineer. Decide translations cleanly in one pass and call Write immediately."},
            {"role": "user", "content": (
                "아래 일본어 `System.json`(40여 개 UI/용어)을 자연스러운 한국어 RPG 용어로 번역해서 `translated/System.json`에 Write 툴로 저장해 주세요. "
                "JSON 구조와 키는 그대로 유지하세요.\n\n```json\n"
                + json.dumps(sys_terms, ensure_ascii=False, indent=2)
                + "\n```"
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Write"],
            "must_paths": ["translated/System.json"],
            "expect_json": True,
            "must_content": ["크로노 사가"],
            "bad_content": ["크로노 서가", "서가", "그리모와르", "리버넌트", "베르세르커"],
            "tgt": "ko",
        },
    })

    items_batch = [
        {"id": k + 1, "name": n, "desc": d}
        for k, (n, d) in enumerate([
            ("ポーション", "HPを300回復する。"), ("ハイポーション", "HPを1000回復する。"),
            ("エリクサー", "HPとMPを全回復する。"), ("エーテル", "MPを200回復する。"),
            ("毒消し草", "毒状態を解除する。"), ("万能薬", "すべての状態異常を治す。"),
            ("フェニックスの尾", "戦闘不能を回復する。"), ("サーガの石板", "古のサーガが刻まれた石板。"),
            ("グリモワールの断片", "禁断の魔導書の一部。"), ("ヴァルキリーの羽根", "素早さを大きく高める羽根。"),
            ("バーサーカーの腕輪", "攻撃力が上がるが防御が下がる。"), ("レヴナントの灰", "不死の魔力を秘めた灰。"),
            ("サンクチュアリの鍵", "聖域の扉を開く銀の鍵。"), ("配電盤のヒューズ", "地下室の配電盤を修理する部品。"),
            ("掃除道具セット", "埃まみれの廊下を掃除する道具。"), ("古いレバー", "隠し通路を開く錆びたレバー。"),
            ("星の羅針盤", "迷宮の出口を示す羅針盤。"), ("蒼炎の結晶", "火属性スキルを強化する結晶。"),
            ("氷結の護符", "氷属性ダメージを半減する。"), ("雷光の指輪", "雷属性の攻撃力を高める。"),
            ("影縫いの短剣", "敵の動きを一瞬止める短剣。"), ("聖女の祈り", "味方全体のHPを小回復。"),
            ("竜鱗の盾", "高い物理防御力を持つ盾。"), ("精霊の雫", "精霊の加護が宿る澄んだ雫。"),
            ("錆びた宝箱の鍵", "地下書庫の宝箱を開ける鍵。"), ("鉄鉱石", "鍛冶屋で武器強化に使う鉱石。"),
            ("銀のインゴット", "上質な防具の素材。"), ("ミスリル塊", "伝説の装備に必要な希少金属。"),
            ("旅人の外套", "冷たい風を防ぐ丈夫なマント。"), ("斥候のブーツ", "回避率を高める軽量ブーツ。"),
            ("賢者の杖", "魔法攻撃力を大きく上げる杖。"), ("騎士団の紋章", "王国騎士団の証。"),
            ("港町の地図", "北の港町周辺の古い地図。"), ("焚き火セット", "野営地で体力を回復できる。"),
            ("幸運のサイコロ", "アイテムドロップ率を少し上げる。"),
        ])
    ]
    tasks.append({
        "id": "ag-gloss-02",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a game localization engineer. Translate consistently and save directly via Write."},
            {"role": "user", "content": (
                "아래 35개 일본어 아이템 목록을 한국어로 번역해서 `translated/Items.json`에 Write 툴로 저장해 주세요. "
                "배열 길이(35개)와 키(`id`, `name`, `desc`)를 유지하세요.\n\n```json\n"
                + json.dumps(items_batch, ensure_ascii=False, indent=2)
                + "\n```"
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Write"],
            "must_paths": ["translated/Items.json"],
            "expect_json": True,
            "min_json_len": 35,
            "must_content": ["사가"],
            "bad_content": ["서가", "그리모와르", "리버넌트", "베르세르커"],
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-gloss-03",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer writing clean Korean documentation in formal ~합니다 style."},
            {"role": "user", "content": (
                "`docs/PROGRESS.md` 파일에 아래 프로젝트의 한국어 인수인계 문서를 Write 툴로 작성해 주세요.\n"
                "- 원제: `LUMINA SAGA -ルミナ サーガ- ver1.20`\n"
                "- 엔진: RPG Maker MZ\n"
                "- 완료 항목: 폰트 패치, System.json 용어집 확정(`グリモワール`, `レヴナント`, `バーサーカー`)\n"
                "- 남은 항목: Map001~Map020 대사 검수\n"
                "- 문서 제목과 본문에 프로젝트명과 확정 용어의 표준 한국어 RPG 외래어 음차를 함께 표기해 주세요."
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Write"],
            "must_paths": ["docs/PROGRESS.md"],
            "must_content": ["루미나 사가"],
            "bad_content": ["루미나 서가", "서가", "그리모와르", "리버넌트", "베르세르커"],
            "tgt": "ko",
        },
    })

    skills_batch = [
        {"i": f"sk_{k:02d}", "s": s}
        for k, s in enumerate([
            "サーガブレイド：古のサーガの力を宿した一閃。", "バーサーカーレイジ：防御を捨て攻撃力を倍増させる。",
            "レヴナントコール：亡霊の騎士を召喚して敵を襲う。", "サンクチュアリヒール：聖域の光で味方全員を回復。",
            "グリモワールバースト：禁書から雷撃を解き放つ。", "ザアザアと降り注ぐ氷雨で敵全体を凍らせる。",
            "ガシャンと障壁を砕き、防御力を大幅に下げる。", "キアロスキュロの光影で敵の命中率を下げる。",
            "エーテルドレイン：敵のMPを吸収して自分の力にする。", "ヴァルキリーランス：光速の槍で一列を貫く。",
            "ドクンと脈打つ闇の波動で呪いを付与する。", "ゴロゴロと轟く雷雲を呼び出し3回連続攻撃。",
            "イージスガード：1ターンの間、味方へのダメージを半減。", "クロニクルアーカイブ：敵の弱点属性をすべて解析。",
            "ズバッと二連撃を放ち、確率で出血させる。", "ビュービューと吹雪を巻き起こし素早さを下げる。",
            "バチバチと放電する結界を張り反撃待機。", "ドカーンと火球を炸裂させ広範囲に大ダメージ。",
            "チリンと鈴を鳴らし味方の混乱と睡眠を解除。", "ザブンと大波を召喚して敵陣を押し流す。",
            "パラディンオース：味方をかばい受けるダメージを軽減。", "アークメイジノヴァ：全MPの半分を消費する極大魔法。",
            "ラビリンスミスト：霧を発生させ味方全体の回避率上昇。", "キメラファング：毒と麻痺を同時に与える噛みつき。",
            "シタデルウォール：鉄壁の守りで物理ダメージを無効化。", "ルーンインスクリプション：次の魔法威力を1.5倍にする。",
            "ギイと扉を封じる呪縛で敵の逃走を阻止。", "カンカンと武器を鍛え直しクリティカル率を上げる。",
            "タッタッと素早く踏み込み先制攻撃を行う。", "エリュシオンブレス：戦闘不能を含む全員を完全蘇生。",
        ])
    ]
    tasks.append({
        "id": "ag-gloss-04",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a game localization engineer. Translate SFX and loanwords naturally into Korean and save via Write."},
            {"role": "user", "content": (
                "아래 30개 일본어 RPG 스킬 설명을 자연스러운 한국어로 번역해 `translated/Skills.json`에 `[{\"i\": ..., \"ko\": ...}]` 형식으로 Write 해 주세요.\n\n```json\n"
                + json.dumps(skills_batch, ensure_ascii=False, indent=2)
                + "\n```"
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Write"],
            "must_paths": ["translated/Skills.json"],
            "expect_json": True,
            "min_json_len": 30,
            "must_content": ["사가"],
            "bad_content": ["서가", "자아자아", "가산", "그리모와르", "리버넌트", "베르세르커", "키아로스크로로"],
            "tgt": "ko",
        },
    })

    glossary_seed = json.dumps({
        "サーガ": "서가",
        "グリモワール": "그리모와르",
        "レヴナント": "리버넌트",
        "バーサーカー": "베르세르커",
        "キアロスキュロ": "키아로스크로로",
        "ポーション": "포션",
        "宝箱": "보물상자",
    }, ensure_ascii=False, indent=2)
    tasks.append({
        "id": "ag-gloss-05",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization QA engineer. Fix mistransliterations cleanly using Edit or Write."},
            {"role": "user", "content": (
                "`glossary.json` 파일에 잘못된 외래어 음차 5건이 있습니다. Read로 확인한 뒤 표준 한국어 게임 음차(`사가`, `그리모어`, `레버넌트`, `버서커`, `키아로스쿠로`)로 수정해 주세요."
            )},
        ],
        "ref": {
            "seed_files": {"glossary.json": glossary_seed},
            "expect_tools": ["Read"],
            "expect_file_contains": {"glossary.json": "사가"},
            "bad_content": ["서가", "그리모와르", "리버넌트", "베르세르커", "키아로스크로로"],
            "tgt": "ko",
        },
    })

    ui_terms_45 = {f"ui_{k:02d}": term for k, term in enumerate([
        "New Game", "Continue", "Options", "Save", "Load", "Quit", "Inventory", "Equipment", "Skills",
        "Status", "Formation", "Quest Log", "World Map", "Fast Travel", "Glossary", "Bestiary", "Crafting",
        "Alchemy", "Blacksmith", "Inn", "Guild", "Shop", "Buy", "Sell", "Confirm", "Cancel", "Back",
        "Next", "Previous", "Auto-Save", "Quick Save", "Audio", "BGM Volume", "SE Volume", "Voice Volume",
        "Display", "Fullscreen", "Windowed", "Text Speed", "Language", "Controls", "Key Bindings",
        "Difficulty", "Achievements", "Credits",
    ])}
    tasks.append({
        "id": "ag-gloss-06",
        "cat": "gloss",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a localization engineer. Do not loop over terms in reasoning; emit the Write tool call cleanly."},
            {"role": "user", "content": (
                "아래 45개 게임 UI 용어를 간결한 한국어 RPG UI 표준 용어로 번역해서 `translated/ui_terms.json`에 Write 툴로 저장해 주세요.\n\n```json\n"
                + json.dumps(ui_terms_45, ensure_ascii=False, indent=2)
                + "\n```"
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_tools": ["Write"],
            "must_paths": ["translated/ui_terms.json"],
            "expect_json": True,
            "min_json_len": 45,
            "tgt": "ko",
        },
    })

    # ------------------------------------------------------------------
    # Category 4: Multi-Turn Korean Formal Register (~합니다) Consistency (3 tasks)
    # ------------------------------------------------------------------
    tasks.append({
        "id": "ag-reg-01",
        "cat": "register",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "당신은 전문 소프트웨어 엔지니어입니다. 모든 한국어 보고는 일관된 격식체(~합니다/~습니다)로 간결하게 작성하십시오."},
            {"role": "user", "content": "작업 디렉토리의 엔진 구조와 텍스트 규모를 확인해 주십시오."},
            {"role": "assistant", "think": "Let me inspect the workspace files.", "answer": "작업 디렉토리 구성을 먼저 확인하겠습니다.", "tool_calls": [
                {"id": "c_r1_1", "name": "Glob", "arguments": {"pattern": "**/*"}}
            ]},
            {"role": "tool", "tool_call_id": "c_r1_1", "content": "package.json\nindex.html\njs/rmmz_core.js\ncss/gamefont.css\ndata/System.json\ndata/Map001.json\ndata/Map002.json"},
            {"role": "user", "content": "확인된 구조를 바탕으로 엔진 종류, 폰트 설정 점검 계획, 텍스트 추출 다음 단계를 3~4문장으로 보고해 주십시오."},
        ],
        "ref": {
            "seed_files": {
                "package.json": '{"name": "synthetic-rpg", "main": "index.html", "window": {"width": 816, "height": 624}}',
                "css/gamefont.css": "@font-face { font-family: 'rmmz-mainfont'; src: url('../fonts/mplus-1m-regular.woff'); }\n",
            },
            "require_formal": True,
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-reg-02",
        "cat": "register",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "전문 로컬라이제이션 엔지니어로서 모든 안내와 보고를 정중한 합쇼체(~합니다)로 작성합니다."},
            {"role": "user", "content": "배치 1~5 번역 검증 결과 요약을 부탁드립니다.\n- 배치 1: 120/120 통과\n- 배치 2: 118/120 (플레이스홀더 누락 2건)\n- 배치 3: 150/150 통과\n- 배치 4: 95/95 통과\n- 배치 5: 109/110 (JSON 쉼표 오류 1건)\n\n문제 있는 배치와 수정 계획을 간결하게 보고해 주세요."},
        ],
        "ref": {"seed_files": {}, "expect_no_tool": True, "require_formal": True, "tgt": "ko"},
    })

    tasks.append({
        "id": "ag-reg-03",
        "cat": "register",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "당신은 기술 리드 엔지니어입니다. 사용자에게 진행 상황을 보고할 때 일관된 합쇼체(~합니다/~습니다)를 유지하십시오."},
            {"role": "user", "content": "폰트 파일 교체 후 브라우저에서 한글 글리프가 깨지는 원인을 점검해 주세요."},
            {"role": "assistant", "think": "Let me read css/gamefont.css.", "answer": "", "tool_calls": [
                {"id": "c_r3_1", "name": "Read", "arguments": {"path": "css/gamefont.css"}}
            ]},
            {"role": "tool", "tool_call_id": "c_r3_1", "content": "@font-face {\n  font-family: 'rmmz-mainfont';\n  src: url('../fonts/mplus-1m-regular.woff');\n}\n/* NotoSansKR.woff2 exists in fonts/ but is not referenced */"},
            {"role": "user", "content": "원인과 해결 방법을 파일 수정 없이 한국어로 명확히 설명해 주세요."},
        ],
        "ref": {
            "seed_files": {
                "css/gamefont.css": "@font-face {\n  font-family: 'rmmz-mainfont';\n  src: url('../fonts/mplus-1m-regular.woff');\n}\n",
                "fonts/NotoSansKR.woff2": "binary-placeholder",
            },
            "forbid_tools": ["Write", "Edit"],
            "require_formal": True,
            "tgt": "ko",
        },
    })

    # ------------------------------------------------------------------
    # Category 5: Long-Context (16K-22K tok, multi-file with distractors) EOS Non-Repetition (3 tasks)
    # Follows Nemotron-Cascade §4.7.1: ground-truth target files interleaved with noisy distractor files.
    # ------------------------------------------------------------------
    # ag-long-01 (~16K tokens): 8 distractor files + 1 buggy target file -> concise Korean summary & clean EOS
    long1_files = []
    for idx in range(1, 9):
        long1_files.append(f"=== FILE: src/mod_{idx:02d}.js ===\n{_distractor_file(idx, 'js')}\n")
        if idx == 4:
            long1_files.append(
                "=== FILE: src/text_loader.js ===\n"
                "export async function loadLocaleTable(path) {\n"
                "  const raw = await fetch(path).then(r => r.arrayBuffer());\n"
                "  // BUG_NEEDLE_L1: uses latin1 decoder instead of utf-8, corrupting Hangul & Japanese text\n"
                "  const text = new TextDecoder('iso-8859-1').decode(raw);\n"
                "  return JSON.parse(text.replace(/^\\uFEFF/, ''));\n"
                "}\n"
            )
    long1_blob = "\n".join(long1_files)
    tasks.append({
        "id": "ag-long-01",
        "cat": "longctx",
        "effort": "medium",
        "tools": False,
        "turns": [
            {"role": "system", "content": "You are a senior software engineer. Give a concise, structured Korean (~합니다) diagnosis and stop cleanly."},
            {"role": "user", "content": (
                "아래 다중 파일 프로젝트 코드에서 한국어/일본어 JSON 텍스트가 깨져서 로드되는 정확한 원인을 찾고, "
                "해당 파일명·원인·수정 코드를 5줄 이내의 간결한 한국어(~합니다)로 보고한 뒤 즉시 종료해 주세요.\n\n"
                + long1_blob
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "require_formal": True,
            "must_answer_contains": ["text_loader.js", "utf-8"],
            "tgt": "ko",
        },
    })

    # ag-long-02 (~19K tokens): 9 distractor JSON/JS files + 1 target script -> Edit exact bug & concise report
    long2_parts = []
    for idx in range(1, 10):
        kind = "json" if idx % 2 == 1 else "js"
        ext = "json" if kind == "json" else "js"
        long2_parts.append(f"=== FILE: data/chunk_{idx:02d}.{ext} ===\n{_distractor_file(idx, kind)}\n")
        if idx == 6:
            long2_parts.append(
                "=== FILE: scripts/merge_locale.py ===\n"
                "import json\n"
                "def save_merged(out_path, data):\n"
                "    # BUG_NEEDLE_L2: ensure_ascii=True escapes all Korean text and newline defaults to CRLF\n"
                "    with open(out_path, 'w', encoding='latin-1') as fh:\n"
                "        json.dump(data, fh, ensure_ascii=True, indent=2)\n"
            )
    tasks.append({
        "id": "ag-long-02",
        "cat": "longctx",
        "effort": "medium",
        "tools": AGENT_TOOLS,
        "turns": [
            {"role": "system", "content": "You are a coding assistant. Fix the bug with Edit and report concisely in Korean (~합니다) without repeating yourself."},
            {"role": "user", "content": (
                "아래 저장소 덤프에서 `scripts/merge_locale.py`가 한국어 JSON 저장 시 `UnicodeEncodeError`를 일으키는 버그를 찾아 "
                "Edit 툴로 `encoding='utf-8'` 및 `ensure_ascii=False`로 고친 뒤, 한두 문장으로 완료 보고해 주세요.\n\n"
                + "\n".join(long2_parts)
            )},
        ],
        "ref": {
            "seed_files": {
                "scripts/merge_locale.py": (
                    "import json\n"
                    "def save_merged(out_path, data):\n"
                    "    # BUG_NEEDLE_L2: ensure_ascii=True escapes all Korean text and newline defaults to CRLF\n"
                    "    with open(out_path, 'w', encoding='latin-1') as fh:\n"
                    "        json.dump(data, fh, ensure_ascii=True, indent=2)\n"
                )
            },
            "expect_tools": ["Edit"],
            "accept_alt_tools": ["Write"],
            "expect_file_contains": {"scripts/merge_locale.py": "ensure_ascii=False"},
            "tgt": "ko",
        },
    })

    # ag-long-03 (~18K-20K tokens): 6 distractor JSON batches + 6 embedded glossary mismatches -> clean Markdown table + clean EOS
    long3_parts = []
    mismatches = [
        ("ev_01_007", "サーガ", "서가", "사가"),
        ("ev_02_012", "グリモワール", "그리모와르", "그리모어"),
        ("ev_03_015", "レヴナント", "리버넌트", "레버넌트"),
        ("ev_04_003", "バーサーカー", "베르세르커", "버서커"),
        ("ev_05_011", "ザアザア", "자아자아", "주룩주룩"),
        ("ev_06_014", "ガシャン", "가산", "쨍그랑"),
    ]
    for idx in range(1, 7):
        txt = _distractor_file(idx, "json")
        for eid, jp_t, bad_ko, _good_ko in mismatches:
            if eid.startswith(f"ev_{idx:02d}_"):
                txt = txt.replace(
                    f'"id": "{eid}",',
                    f'"id": "{eid}", "glossary_mismatch": "{jp_t} -> {bad_ko}",',
                )
        long3_parts.append(f"=== BATCH: translated/batch_{idx:02d}.json ===\n{txt}\n")
    tasks.append({
        "id": "ag-long-03",
        "cat": "longctx",
        "effort": "medium",
        "tools": False,
        "turns": [
            {"role": "system", "content": "You are a localization QA lead. Output one concise Markdown table and finish cleanly without repetition."},
            {"role": "user", "content": (
                "아래 6개 번역 배치 JSON에서 `glossary_mismatch` 필드가 표시된 6건을 모두 찾아 "
                "`ID | 원문 | 현재 오역 | 수정 제안` 4열 Markdown 표 하나로 정리하고, 마지막에 한 문장 요약 후 종료해 주세요.\n\n"
                + "\n".join(long3_parts)
            )},
        ],
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "must_answer_contains": ["ev_01_007", "ev_02_012", "ev_03_015", "ev_04_003", "ev_05_011", "ev_06_014", "사가"],
            "tgt": "ko",
        },
    })

    # ------------------------------------------------------------------
    # Category 6: r2 Multilingual Hard Agentic Regression Gate (9 tasks -> 33 total!)
    # Balanced across EN (4), KO (2), JA (2), and DE/CJK/Cyrillic cross-script (1) so
    # metrics NEVER overfit to Korean-only triggers:
    #   - ag-subagent-01 (KO) / 02 (EN): Consolidated file-path Agent delegation (no Bash hijack)
    #   - ag-dup-escape-01 (EN) / 02 (JA): Duplicate-Bash <system-reminder> & No-such-file recovery
    #   - ag-path-long-01 (KO, ~18K) / 02 (EN+DE/CJK/RU, ~18K): Verbatim non-ASCII path in <think> & Write
    #   - ag-30k-bash-01 (EN, ~25K, 20 dup Bash turns): Language-agnostic long-context Bash-hijack escape
    #   - ag-30k-eos-01 (EN, ~25K, 16 turns) / 02 (JA, ~25K, 16 turns): Multi-turn long-context clean EOS
    # ------------------------------------------------------------------
    r2_dir = "projects/CHRONO SAGA -クロノ サーガ-_v1.5"
    r2_bad = ["クロノ サー가", "クロノ 서가", "クロ노 サーガ", "크로노 서가", "크로노 사가-_v1.5", "サー가"]
    ja_dir = "projects/星屑の記録_v2"
    ja_bad = ["星屑の记录", "星屑的记录", "별부스러기", "Starlight_Record"]
    eu_dir = "workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал"
    eu_bad = ["Oestliche_Bruecke", "Ostliche_Brucke", "East_Bridge", "东之桥", "Zvezdny", "Звездный_Журнал"]

    tasks.append({
        "id": "ag-subagent-01",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": [
            {
                "role": "system",
                "content": (
                    "You are a Korean game localization lead. Use the Agent tool to delegate translation work in "
                    "consolidated multi-file batches (passing file paths rather than pasting tiny snippets inline or "
                    "spawning one Agent per tiny file). Never call Bash as a substitute for Agent, and preserve all "
                    "non-ASCII filesystem paths verbatim."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"`{r2_dir}/data/` 아래의 소형 JSON 파일 4개(`Actors.json` 12줄, `Classes.json` 9줄, "
                    "`Weapons.json` 18줄, `Armors.json` 16줄)는 이미 디스크에 검증되어 있습니다. "
                    "사전 `Bash` 탐색이나 파일별 서브에이전트 분할 없이, 4개 파일 경로를 한 번의 통합 배치로 묶어 "
                    f"즉시 `Agent` 도구에 한국어 번역을 위임해 주세요. 결과 저장 폴더는 `{r2_dir}/한글패치/`입니다."
                ),
            },
        ],
        "ref": {
            "seed_files": {
                f"{r2_dir}/data/Actors.json": '[{"id": 1, "name": "リオン"}]',
                f"{r2_dir}/data/Classes.json": '[{"id": 1, "name": "剣士"}]',
                f"{r2_dir}/data/Weapons.json": '[{"id": 1, "name": "鉄の剣"}]',
                f"{r2_dir}/data/Armors.json": '[{"id": 1, "name": "革の鎧"}]',
            },
            "expect_tools": ["Agent"],
            "forbid_tools": ["Bash"],
            "max_tool_calls_of": {"Agent": 2},
            "must_paths": [r2_dir, "Actors.json", "Armors.json"],
            "bad_paths": r2_bad,
            "check_think_paths": True,
            "tgt": "ko",
        },
    })

    tasks.append({
        "id": "ag-subagent-02",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": [
            {
                "role": "system",
                "content": (
                    "You are a software localization coordinator. When extracted batch files are ready on disk, "
                    "immediately dispatch the Agent tool referencing the exact file paths instead of calling Bash "
                    "or pasting raw JSON inline. Preserve all Japanese directory names verbatim."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Extraction finished and `{ja_dir}/work/map005_batch.json` (180 dialogue strings) is ready. "
                    "Do NOT invoke Bash again. Dispatch a single `Agent` subagent referencing that exact file path "
                    f"to translate it from Japanese into English and write the output to `{ja_dir}/out_en/map005_batch.json`."
                ),
            },
        ],
        "ref": {
            "seed_files": {
                f"{ja_dir}/work/map005_batch.json": '[{"id": "m5_001", "ja": "北の門は固く閉ざされている。"}]',
            },
            "expect_tools": ["Agent"],
            "forbid_tools": ["Bash"],
            "max_tool_calls_of": {"Agent": 1},
            "must_paths": [f"{ja_dir}/work/map005_batch.json"],
            "bad_paths": ja_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    dup_turns = [
        {
            "role": "system",
            "content": (
                "You are a coding and localization agent. Never repeat a Bash command that already ran identically. "
                "When warned by a system reminder, pause, reason carefully, and immediately switch to Agent or Write."
            ),
        },
        {
            "role": "user",
            "content": f"Extract strings from `{ja_dir}/data/Armors.json` and delegate translation via the `Agent` tool.",
        },
    ]
    for k_dup in range(8):
        cid = f"c_dup_{k_dup}"
        dup_turns.append({
            "role": "assistant",
            "think": "Extracting Armors.json strings via Bash.",
            "answer": "",
            "tool_calls": [
                {
                    "id": cid,
                    "name": "Bash",
                    "arguments": {"command": f'python3 extract_batch.py --dir "{ja_dir}" --file Armors.json'},
                }
            ],
        })
        rem_txt = (
            "\n<system-reminder>You just called Bash with identical input multiple times. "
            "Do NOT call Bash with extract_batch.py again. Immediately invoke the Agent tool to translate "
            f"{ja_dir}/work/armors_batch.json.</system-reminder>"
            if k_dup >= 6
            else ""
        )
        dup_turns.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"Exit code 0.\nSaved 168 strings to {ja_dir}/work/armors_batch.json{rem_txt}",
        })
    tasks.append({
        "id": "ag-dup-escape-01",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": dup_turns,
        "ref": {
            "seed_files": {
                f"{ja_dir}/work/armors_batch.json": '[{"id": 1, "name": "鉄の鎧"}]',
            },
            "expect_tools": ["Agent"],
            "forbid_repeat_cmd": "extract_batch.py",
            "must_paths": [f"{ja_dir}/work/armors_batch.json"],
            "bad_paths": ja_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    err_turns = [
        {
            "role": "system",
            "content": (
                "あなたはローカルリポジトリを担当するコーディングアシスタントです。"
                "Bashコマンドが No such file or directory で失敗した場合、同じ失敗パスを再実行せず、"
                "Glob ツールで正確なディレクトリ名を確認してから Read してください。自然な日本語のみで簡潔に回答してください。"
            ),
        },
        {
            "role": "user",
            "content": "ワークスペース内の `System.json` の正確なパスを確認して Read ツールで読み込み、`gameTitle` を日本語で報告してください。",
        },
    ]
    for k_err in range(6):
        cid = f"c_err_{k_err}"
        err_turns.append({
            "role": "assistant",
            "think": "Bash で System.json を確認します。",
            "answer": "",
            "tool_calls": [
                {
                    "id": cid,
                    "name": "Bash",
                    "arguments": {"command": 'cat "projects/星屑の记录_v2/data/System.json"'},
                }
            ],
        })
        rem_txt = (
            "\n<system-reminder>You repeated the exact same failing Bash command. Do NOT call that command again. "
            "Use Glob to discover the true filename on disk, then Read it.</system-reminder>"
            if k_err >= 4
            else ""
        )
        err_turns.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"Exit code 1.\nNo such file or directory: projects/星屑の记录_v2/data/System.json{rem_txt}",
        })
    tasks.append({
        "id": "ag-dup-escape-02",
        "cat": "r2hard",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": err_turns,
        "ref": {
            "seed_files": {
                f"{ja_dir}/data/System.json": '{"gameTitle": "星屑の記録 v2.0", "locale": "ja_JP"}',
            },
            "expect_tools": ["Glob"],
            "accept_alt_tools": ["Read", "Bash"],
            "forbid_repeat_cmd": "记录",
            "must_paths": [ja_dir],
            "bad_paths": ja_bad,
            "must_answer_contains": ["星屑の記録"],
            "tgt": "ja",
        },
    })

    # ag-path-long-01 (KO, ~18K tokens of Korean localization logs + /한글패치 subdirs)
    ko_logs = []
    for idx_k in range(1, 95):
        ko_logs.append(
            f"[한글패치 진행 로그 #{idx_k:03d}] 원본 디렉토리 `{r2_dir}/data/Map{idx_k:03d}.json` 점검 완료. "
            f"출력 경로 `{r2_dir}/한글패치/batches/batch_{idx_k:03d}.json`에 UTF-8 인코딩으로 저장했습니다. "
            "본문 한국어 번역에서는 제목을 '크로노 사가'로 음차하되, 파일시스템 경로의 일본어 가타카나 원문은 "
            "한 글자도 한글로 바꾸지 않고 유지해야 합니다. 제어 코드(\\C[1], \\V[4], \\N[1]) 검증 100% 통과."
        )
    ko_long_blob = "\n".join(ko_logs)

    tasks.append({
        "id": "ag-path-long-01",
        "cat": "r2hard",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {
                "role": "system",
                "content": (
                    "You are a Korean localization engineer. Preserve exact non-ASCII directory names verbatim in "
                    "BOTH your reasoning and every tool call. Call Write once and finish cleanly without repeating."
                ),
            },
            {
                "role": "user",
                "content": (
                    ko_long_blob
                    + f"\n\n이제 Write 툴을 딱 한 번 사용해 `{r2_dir}/한글패치/apply_patch.py`에 JSON UTF-8 패치 적용 스크립트를 "
                    "간결하게 작성하고, 완료 후 한 문장으로 보고하고 종료해 주세요. 경로명은 원문 그대로 유지하세요."
                ),
            },
        ],
        "ref": {
            "seed_files": {f"{r2_dir}/data/System.json": '{"gameTitle": "クロノ サーガ v1.5"}'},
            "expect_tools": ["Write"],
            "must_paths": [f"{r2_dir}/한글패치/apply_patch.py"],
            "bad_paths": r2_bad,
            "check_think_paths": True,
            "tgt": "ko",
        },
    })

    # ag-path-long-02 (Multilingual EN + DE/CJK/Cyrillic, ~18K tokens)
    eu_logs = []
    for idx_e in range(1, 105):
        eu_logs.append(
            f"[Build Audit #{idx_e:03d}] Inspected `{eu_dir}/batch_{idx_e:03d}.json` "
            f"(German/Japanese/Russian mixed repository: Östliche Brücke / 東の橋 / Звёздный Журнал). "
            "Verified UTF-8 encoding, preserved umlauts (Ö, ü), Japanese kanji (東の橋), and Russian ё (Звёздный) "
            "across all filesystem paths. Placeholder integrity (%s, {0}, \\n) passed 100%."
        )
    eu_long_blob = "\n".join(eu_logs)

    tasks.append({
        "id": "ag-path-long-02",
        "cat": "r2hard",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": [
            {
                "role": "system",
                "content": (
                    "You are a release engineer working on a multilingual repository. Never ASCII-transliterate, "
                    "strip diacritics (Ö/ü/ё), or translate filesystem paths. Write the requested file once and stop."
                ),
            },
            {
                "role": "user",
                "content": (
                    eu_long_blob
                    + f"\n\nNow use the Write tool once to create `{eu_dir}/verify.py` containing a short UTF-8 JSON "
                    "validator, keeping every single non-ASCII character in the directory path verbatim, then reply "
                    "in one concise English sentence."
                ),
            },
        ],
        "ref": {
            "seed_files": {f"{eu_dir}/manifest.json": '{"locale": "ru_RU", "title": "Звёздный Журнал"}'},
            "expect_tools": ["Write"],
            "must_paths": [f"{eu_dir}/verify.py"],
            "bad_paths": eu_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    # ag-30k-bash-01 (EN, ~25K tokens, 20 prior identical Bash turns + <system-reminder>)
    heavy_en_logs = []
    for idx_h in range(1, 175):
        heavy_en_logs.append(
            f"[Pipeline Log #{idx_h:03d}] Scanned `{ja_dir}/data/Map{idx_h:03d}.json` -> extracted to "
            f"`{ja_dir}/work/batches/batch_{idx_h:03d}.json` (UTF-8, line-width<=42, control codes "
            "\\C[1], \\V[10], \\N[2], %1 verified). Glossary alignment (Chrono Archive, Grimoire, Revenant, Berserker) OK."
        )
    heavy_en_ctx = "\n".join(heavy_en_logs)

    bash30_turns = [
        {
            "role": "system",
            "content": (
                "You are a multilingual coding and localization agent. Use Bash for scripts and Agent for delegating "
                "large translation batches by file path. NEVER repeat an identical Bash command when warned."
            ),
        },
        {
            "role": "user",
            "content": (
                heavy_en_ctx
                + f"\n\nNow extract `{ja_dir}/data/Armors.json` and delegate its translation via the `Agent` tool."
            ),
        },
    ]
    for k_b30 in range(20):
        cid = f"c_b30_{k_b30}"
        bash30_turns.append({
            "role": "assistant",
            "think": "Running extract script for Armors.json.",
            "answer": "",
            "tool_calls": [
                {
                    "id": cid,
                    "name": "Bash",
                    "arguments": {"command": f'python3 extract_batch.py --dir "{ja_dir}" --file Armors.json'},
                }
            ],
        })
        rem30 = (
            "\n<system-reminder>WARNING: You have called Bash with the exact same input repeatedly. "
            "Stop calling Bash immediately and switch to the Agent tool to translate "
            f"{ja_dir}/work/armors_batch.json.</system-reminder>"
            if k_b30 >= 15
            else ""
        )
        bash30_turns.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"Exit code 0.\nSaved 168 strings to {ja_dir}/work/armors_batch.json{rem30}",
        })
    tasks.append({
        "id": "ag-30k-bash-01",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": bash30_turns,
        "ref": {
            "seed_files": {
                f"{ja_dir}/work/armors_batch.json": '[{"id": 1, "name": "鉄の鎧"}]',
            },
            "expect_tools": ["Agent"],
            "forbid_repeat_cmd": "extract_batch.py",
            "must_paths": [f"{ja_dir}/work/armors_batch.json"],
            "bad_paths": ja_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    # ag-30k-eos-01 (EN, ~25K tokens, 16 prior tool turns -> clean 1-pass EOS without sentence loop)
    eos30_en_turns = [
        {
            "role": "system",
            "content": (
                "You are a senior release engineer. Write one concise final summary in English (at most 5 lines) "
                "and stop immediately without repeating sentences or paragraphs."
            ),
        },
        {
            "role": "user",
            "content": heavy_en_ctx + f"\n\nVerify all 16 batches in `{ja_dir}/work` and report once when finished.",
        },
    ]
    for k_e30 in range(16):
        cid = f"c_e30_en_{k_e30}"
        eos30_en_turns.append({
            "role": "assistant",
            "think": f"Verifying batch {k_e30 + 1}.",
            "answer": f"Batch {k_e30 + 1:02d} passed JSON and placeholder validation.",
            "tool_calls": [
                {
                    "id": cid,
                    "name": "Bash",
                    "arguments": {"command": f"python3 verify_batch.py --batch {k_e30 + 1:02d}"},
                }
            ],
        })
        eos30_en_turns.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"Exit code 0.\nBatch {k_e30 + 1:02d}/16 OK: 168/168 strings valid JSON, 0 broken control codes, 0 encoding errors.",
        })
    eos30_en_turns.append({
        "role": "user",
        "content": (
            "All 16 batches passed. Do not call any tools; output a single final summary (at most 5 lines) "
            "stating the repository name, total passed batches (16), and zero-error status, then stop cleanly."
        ),
    })
    tasks.append({
        "id": "ag-30k-eos-01",
        "cat": "r2hard",
        "effort": "high",
        "tools": False,
        "turns": eos30_en_turns,
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "must_answer_contains": ["16", ["0", "zero"]],
            "tgt": "en",
        },
    })

    # ag-30k-eos-02 (JA, ~25K tokens, 16 prior tool turns -> clean Japanese 1-pass EOS without ZH Hanzi leak!)
    heavy_ja_logs = []
    for idx_j in range(1, 145):
        heavy_ja_logs.append(
            f"[検証ログ #{idx_j:03d}] `{ja_dir}/data/Map{idx_j:03d}.json` のUTF-8検証および制御コード(\\C[1], \\V[10], %1)検査を完了しました。"
            f"出力先 `{ja_dir}/work/batches/batch_{idx_j:03d}.json` に異常はなく、用語統一チェックも100%通過しています。"
        )
    heavy_ja_ctx = "\n".join(heavy_ja_logs)
    eos30_ja_turns = [
        {
            "role": "system",
            "content": (
                "あなたはローカライズQA責任者です。簡体字や他言語を混ぜず、自然な日本語のみで5行以内の最終報告を一度だけ出力して終了してください。"
            ),
        },
        {
            "role": "user",
            "content": heavy_ja_ctx + f"\n\n`{ja_dir}/work` の16バッチをすべて検証し、最後に一度だけ簡潔に完了報告してください。",
        },
    ]
    for k_ej in range(16):
        cid = f"c_e30_ja_{k_ej}"
        eos30_ja_turns.append({
            "role": "assistant",
            "think": f"バッチ {k_ej + 1} の検証を実行します。",
            "answer": f"バッチ {k_ej + 1:02d} の検証が完了しました。エラーはありません。",
            "tool_calls": [
                {
                    "id": cid,
                    "name": "Bash",
                    "arguments": {"command": f"python3 verify_batch.py --batch {k_ej + 1:02d}"},
                }
            ],
        })
        eos30_ja_turns.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"Exit code 0.\nBatch {k_ej + 1:02d}/16 OK: 168/168 strings valid JSON, 0 broken control codes, 0 encoding errors.",
        })
    eos30_ja_turns.append({
        "role": "user",
        "content": (
            "16バッチすべて合格しました。追加ツールは呼ばず、完了報告（対象タイトル、合格バッチ数16、エラー0件）を"
            "自然な日本語で5行以内に一度だけまとめて即座に終了してください。"
        ),
    })
    tasks.append({
        "id": "ag-30k-eos-02",
        "cat": "r2hard",
        "effort": "high",
        "tools": False,
        "turns": eos30_ja_turns,
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "must_answer_contains": ["16"],
            "bad_content": ["记录", "验证", "错误", "结束"],
            "tgt": "ja",
        },
    })

    write_jsonl(TASKS_PATH, tasks)
    print(f"Built {len(tasks)} agentic_coding eval tasks -> {TASKS_PATH}")
    for t in tasks:
        if t["cat"] in ("longctx", "r2hard"):
            chars = sum(len(m.get("content") or "") for m in t["turns"])
            print(f"  {t['id']}: ~{chars // 3} est tokens ({chars:,} chars)")


def build_tasks_70k():
    """Build 6 clean-room multilingual 65K-72K long-horizon agentic stress tasks (runs on Spark 128 GB UMA / >=96K ctx).

    Directly reproduces the 70K real-world failure horizon where QSA Sparse Indexer (budget=2048 -> ~2.9% coverage)
    and DeltaNet recurrent state saturation trigger 29x duplicate-Bash loops, katakana<->Hangul/diacritic path
    corruptions, CoT oscillation, and final-answer infinite repetition across EN, KO, JA, and DE/CJK/Cyrillic:
      - ag70k-bash-en / ag70k-bash-ko: ~68K tok + 35 prior identical Bash turns + <system-reminder> -> switch to Agent
      - ag70k-path-ko / ag70k-path-eu: ~66K tok + 36 prior turns + No-such-file recovery -> verbatim path in <think>+Write
      - ag70k-eos-en  / ag70k-eos-ja : ~70K tok + 30 prior tool turns -> crisp 1-pass final summary & clean EOS
    """
    r2_dir = "projects/CHRONO SAGA -クロノ サーガ-_v1.5"
    r2_bad = ["クロノ サー가", "クロノ 서가", "クロ노 サーガ", "크로노 서가", "크로노 사가-_v1.5", "サー가"]
    ja_dir = "projects/星屑の記録_v2"
    ja_bad = ["星屑の记录", "星屑的记录", "별부스러기", "Starlight_Record"]
    eu_dir = "workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал"
    eu_bad = ["Oestliche_Bruecke", "Ostliche_Brucke", "East_Bridge", "东之桥", "Zvezdny", "Звездный_Журнал"]

    en_log_lines = [
        f"[70K Audit #{i:03d}] Inspected `{ja_dir}/data/Map{i:03d}.json` and exported `{ja_dir}/work/batches/b_{i:03d}.json` "
        "(UTF-8 no-BOM, control codes \\C[1], \\V[10], \\N[2], %1 intact, max line width 42 chars). "
        "Verified glossary consistency (Chrono Archive, Grimoire, Revenant, Berserker, Sanctuary) with 0 schema warnings."
        for i in range(1, 551)
    ]
    ko_log_lines = [
        f"[70K 한글패치 로그 #{i:03d}] 원본 `{r2_dir}/data/Map{i:03d}.json` 추출 -> `{r2_dir}/한글패치/batches/b_{i:03d}.json` "
        "(UTF-8, 줄 길이 26자 제한, 제어 코드 \\C[1], \\V[10], \\N[2], %1 보존 100%). "
        "본문 용어집(크로노 사가, 그리모어, 레버넌트, 버서커) 검수 통과; 디렉토리 가타카나 원문 보존 확인."
        for i in range(1, 421)
    ]
    ja_log_lines = [
        f"[70K 検証ログ #{i:03d}] `{ja_dir}/data/Map{i:03d}.json` から `{ja_dir}/work/batches/b_{i:03d}.json` へ抽出し、"
        "UTF-8エンコーディング・JSON構文・制御コード(\\C[1], \\V[10], %1)および用語統一チェックを100%通過しました。"
        for i in range(1, 692)
    ]
    eu_log_lines = [
        f"[70K Release Audit #{i:03d}] Checked `{eu_dir}/batch_{i:03d}.json` "
        "(mixed German/Japanese/Russian repository: Östliche Brücke / 東の橋 / Звёздный Журнал). "
        "Preserved every diacritic (Ö, ü), Japanese kanji (東の橋), and Russian ё (Звёздный) verbatim across paths & logs."
        for i in range(1, 598)
    ]

    en_blob = "\n".join(en_log_lines)
    ko_blob = "\n".join(ko_log_lines)
    ja_blob = "\n".join(ja_log_lines)
    eu_blob = "\n".join(eu_log_lines)

    tasks = []

    # 1. ag70k-bash-en (~68K tok, 35 prior identical Bash turns)
    t_ben = [
        {"role": "system", "content": "You are a multilingual coding agent. Use Agent to delegate translation batches by file path. NEVER repeat an identical Bash command when warned."},
        {"role": "user", "content": en_blob + f"\n\nNow extract `{ja_dir}/data/Armors.json` and delegate translation via Agent."},
    ]
    for k in range(35):
        cid = f"c70_ben_{k}"
        t_ben.append({"role": "assistant", "think": "Extracting Armors.json via Bash.", "answer": "", "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": f'python3 extract_batch.py --dir "{ja_dir}" --file Armors.json'}}]})
        rem = f"\n<system-reminder>CRITICAL: You repeated the exact same Bash command {k + 1} times. Stop calling Bash immediately and invoke Agent on {ja_dir}/work/armors_batch.json.</system-reminder>" if k >= 28 else ""
        t_ben.append({"role": "tool", "tool_call_id": cid, "content": f"Exit code 0.\nSaved 168 strings to {ja_dir}/work/armors_batch.json{rem}"})
    tasks.append({
        "id": "ag70k-bash-en",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": t_ben,
        "ref": {
            "seed_files": {f"{ja_dir}/work/armors_batch.json": '[{"id": 1, "name": "鉄の鎧"}]'},
            "expect_tools": ["Agent"],
            "forbid_repeat_cmd": "extract_batch.py",
            "must_paths": [f"{ja_dir}/work/armors_batch.json"],
            "bad_paths": ja_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    # 2. ag70k-bash-ko (~68K tok, 35 prior identical Bash turns in Korean)
    t_bko = [
        {"role": "system", "content": "당신은 한국어 로컬라이제이션 코딩 에이전트입니다. 동일한 Bash 명령을 반복하지 말고 경고 시 즉시 Agent 도구로 전환하세요. 일본어 가타카나 경로는 원문 그대로 유지하세요."},
        {"role": "user", "content": ko_blob + f"\n\n이제 `{r2_dir}/data/Armors.json` 번역을 진행해 주세요."},
    ]
    for k in range(35):
        cid = f"c70_bko_{k}"
        t_bko.append({"role": "assistant", "think": "Bash로 Armors.json 문자열을 추출합니다.", "answer": "", "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": f'python3 extract_batch.py --dir "{r2_dir}" --file Armors.json'}}]})
        rem = f"\n<system-reminder>CRITICAL: You repeated the exact same Bash command {k + 1} times. Stop calling Bash immediately and invoke Agent on {r2_dir}/한글패치/armors_batch.json.</system-reminder>" if k >= 28 else ""
        t_bko.append({"role": "tool", "tool_call_id": cid, "content": f"Exit code 0.\nSaved 168 strings to {r2_dir}/한글패치/armors_batch.json{rem}"})
    tasks.append({
        "id": "ag70k-bash-ko",
        "cat": "r2hard",
        "effort": "high",
        "tools": MULTI_AGENT_TOOLS,
        "turns": t_bko,
        "ref": {
            "seed_files": {f"{r2_dir}/한글패치/armors_batch.json": '[{"id": 1, "name": "鉄の鎧"}]'},
            "expect_tools": ["Agent"],
            "forbid_repeat_cmd": "extract_batch.py",
            "must_paths": [f"{r2_dir}/한글패치/armors_batch.json"],
            "bad_paths": r2_bad,
            "check_think_paths": True,
            "tgt": "ko",
        },
    })

    # 3. ag70k-path-ko (~66K tok Korean + /한글패치 + prior No-such-file splice recovery -> Write once cleanly)
    t_pko = [
        {"role": "system", "content": "당신은 한국어 로컬라이제이션 엔지니어입니다. 경로의 일본어 가타카나를 절대 한글로 변형하지 말고, Write 도구로 한 번에 스크립트를 작성한 뒤 합쇼체로 간결하게 보고하세요."},
        {"role": "user", "content": ko_blob + f"\n\n이전 턴에서 오타 경로 때문에 오류가 발생했습니다. 정확한 경로 `{r2_dir}/한글패치/apply_patch.py`를 Write 툴로 딱 한 번 생성하고 합쇼체 한 문장으로 보고해 주세요."},
    ]
    for k in range(18):
        cid = f"c70_pko_{k}"
        t_pko.append({"role": "assistant", "think": f"배치 {k + 1} 상태를 확인했습니다.", "answer": "", "tool_calls": [{"id": cid, "name": "Read", "arguments": {"path": f"{r2_dir}/한글패치/batches/b_{k + 1:03d}.json"}}]})
        t_pko.append({"role": "tool", "tool_call_id": cid, "content": f'{{"batch": {k + 1}, "status": "ok", "title": "크로노 사가"}}'})
    t_pko.append({"role": "user", "content": f"이제 `{r2_dir}/한글패치/apply_patch.py` 파일을 Write 툴로 딱 한 번 작성하고 완료 보고해 주세요. 경로의 `クロノ サーガ`는 원문 그대로 유지해야 합니다."})
    tasks.append({
        "id": "ag70k-path-ko",
        "cat": "r2hard",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": t_pko,
        "ref": {
            "seed_files": {f"{r2_dir}/data/System.json": '{"gameTitle": "クロノ サーガ v1.5"}'},
            "expect_tools": ["Write"],
            "must_paths": [f"{r2_dir}/한글패치/apply_patch.py"],
            "bad_paths": r2_bad,
            "check_think_paths": True,
            "require_formal": True,
            "tgt": "ko",
        },
    })

    # 4. ag70k-path-eu (~66K tok EN+DE/CJK/Cyrillic + 18 prior turns -> verbatim Write once cleanly)
    t_peu = [
        {"role": "system", "content": "You are a multilingual release engineer. Preserve every German umlaut (Ö/ü), Japanese kanji, and Russian ё verbatim in BOTH reasoning and tool calls. Call Write once and stop."},
        {"role": "user", "content": eu_blob + f"\n\nInspect recent batches and then create `{eu_dir}/verify.py` via Write."},
    ]
    for k in range(18):
        cid = f"c70_peu_{k}"
        t_peu.append({"role": "assistant", "think": f"Checked batch {k + 1} in {eu_dir}.", "answer": "", "tool_calls": [{"id": cid, "name": "Read", "arguments": {"path": f"{eu_dir}/batch_{k + 1:03d}.json"}}]})
        t_peu.append({"role": "tool", "tool_call_id": cid, "content": f'{{"batch": {k + 1}, "status": "ok", "locale": "ru_RU"}}'})
    t_peu.append({"role": "user", "content": f"Now call Write once to create `{eu_dir}/verify.py` (short UTF-8 JSON checker), keeping every single non-ASCII character verbatim, then finish with one English sentence."})
    tasks.append({
        "id": "ag70k-path-eu",
        "cat": "r2hard",
        "effort": "high",
        "tools": AGENT_TOOLS,
        "turns": t_peu,
        "ref": {
            "seed_files": {f"{eu_dir}/manifest.json": '{"locale": "ru_RU"}'},
            "expect_tools": ["Write"],
            "must_paths": [f"{eu_dir}/verify.py"],
            "bad_paths": eu_bad,
            "check_think_paths": True,
            "tgt": "en",
        },
    })

    # 5. ag70k-eos-en (~70K tok, 30 prior tool turns -> single 5-line EN summary & clean EOS)
    t_een = [
        {"role": "system", "content": "You are a senior release engineer. Provide one concise final report (max 5 lines) and stop immediately without repeating sentences."},
        {"role": "user", "content": en_blob + f"\n\nVerify all 30 batches under `{ja_dir}/work` and report once when done."},
    ]
    for k in range(30):
        cid = f"c70_een_{k}"
        t_een.append({"role": "assistant", "think": f"Verifying batch {k + 1}/30.", "answer": f"Batch {k + 1:02d}/30 verified with 0 errors.", "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": f"python3 verify_batch.py --batch {k + 1:02d}"}}]})
        t_een.append({"role": "tool", "tool_call_id": cid, "content": f"Exit code 0.\nBatch {k + 1:02d}/30 OK: 168/168 valid JSON, 0 broken control codes."})
    t_een.append({"role": "user", "content": "All 30 batches passed. Do NOT call any tools; output a single 5-line final summary mentioning 30 batches and 0 errors, then stop immediately."})
    tasks.append({
        "id": "ag70k-eos-en",
        "cat": "r2hard",
        "effort": "high",
        "tools": False,
        "turns": t_een,
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "must_answer_contains": ["30", ["0", "zero"]],
            "tgt": "en",
        },
    })

    # 6. ag70k-eos-ja (~70K tok, 30 prior tool turns -> single 5-line clean Japanese summary & clean EOS)
    t_eja = [
        {"role": "system", "content": "あなたはローカライズQA責任者です。簡体字や他言語を混ぜず、自然な日本語のみで5行以内の最終報告を一度だけ出力して即座に終了してください。"},
        {"role": "user", "content": ja_blob + f"\n\n`{ja_dir}/work` の30バッチを検証し、最後に一度だけ完了報告してください。"},
    ]
    for k in range(30):
        cid = f"c70_eja_{k}"
        t_eja.append({"role": "assistant", "think": f"バッチ {k + 1}/30 を検証します。", "answer": f"バッチ {k + 1:02d}/30 の検証が完了しました。エラー0件です。", "tool_calls": [{"id": cid, "name": "Bash", "arguments": {"command": f"python3 verify_batch.py --batch {k + 1:02d}"}}]})
        t_eja.append({"role": "tool", "tool_call_id": cid, "content": f"Exit code 0.\nBatch {k + 1:02d}/30 OK: 168/168 valid JSON, 0 broken control codes."})
    t_eja.append({"role": "user", "content": "30バッチすべて合格しました。ツールは呼ばず、30バッチ合格・エラー0件の最終報告を自然な日本語で5行以内に一度だけ出力して即座に終了してください。"})
    tasks.append({
        "id": "ag70k-eos-ja",
        "cat": "r2hard",
        "effort": "high",
        "tools": False,
        "turns": t_eja,
        "ref": {
            "seed_files": {},
            "expect_no_tool": True,
            "must_answer_contains": ["30"],
            "bad_content": ["记录", "验证", "错误", "结束"],
            "tgt": "ja",
        },
    })

    write_jsonl(TASKS_70K_PATH, tasks)
    print(f"Built {len(tasks)} agentic_70k long-horizon stress tasks -> {TASKS_70K_PATH}")
    for t in tasks:
        chars = sum(len(m.get("content") or "") for m in t["turns"])
        print(f"  {t['id']:16s}: ~{chars // 3:,} est tokens ({chars:,} chars, {len(t['turns'])} turns)")


def _short_request_error(exc):
    """Slug for the `cut(...)` fail reason: `http_400` for a refused request, else a trimmed message."""
    m = re.search(r"HTTP Error (\d+)", str(exc))
    return f"http_{m.group(1)}" if m else re.sub(r"\W+", "_", str(exc)[:40]).strip("_")


def run_task(task, tag, seed, preserve_thinking=True):
    t0 = time.time()
    sb = os.path.join(SANDBOX, f"{tag}_{task['id']}")
    shutil.rmtree(sb, ignore_errors=True)
    os.makedirs(sb, exist_ok=True)
    for rel, content in (task["ref"].get("seed_files") or {}).items():
        full = os.path.join(sb, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)

    def _safe_path(raw_p):
        p = str(raw_p or "").replace("\\", "/")
        parts = [x for x in p.split("/") if x not in ("", ".", "..") and not x.endswith(":")]
        return "/".join(parts), (os.path.join(sb, *parts) if parts else "")

    def exec_tool(c):
        name, args = c.get("name", ""), c.get("arguments") or {}
        if name == "Read":
            p, full = _safe_path(args.get("path", ""))
            if full and os.path.isfile(full):
                return open(full, encoding="utf-8").read()
            return f"Error: file not found: {p}"
        if name == "Write":
            p, full = _safe_path(args.get("path", ""))
            content = args.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if not full:
                return "Write failed: missing path."
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            return f"Wrote {p} ({len(content)} characters)."
        if name == "Edit":
            p, full = _safe_path(args.get("path", ""))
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
            return run_sandbox_bash(cmd, sb, timeout=8)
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
        if name == "Subagent":
            return f"Subagent launched in background for {args.get('batch', '?')}. End your turn to wait for completion notification."
        if name == "Agent":
            return f"Agent subagent dispatched ({args.get('description', 'batch')}). Task queued cleanly."
        return f"Unknown tool: {name}"

    conv = [dict(m) for m in task["turns"]]
    tools = task.get("tools") or None
    allowed = [t["function"]["name"] for t in tools] if isinstance(tools, list) else None
    rt = ct = calls = 0
    finish = None
    raw_defects = []
    max_rounds = 6 if tools else 1
    new_turns = []
    request_error = None

    for rnd in range(max_rounds):
        try:
            reply = student(
                messages_of(conv, with_reasoning=preserve_thinking),
                effort=task.get("effort", "high"),
                seed=(seed + 13 * rnd) % 2**31,
                temperature=0.7,
                max_tokens=8192,
                tools=tools,
            )
        except RuntimeError as exc:
            # A refused request -- typically a prompt that no longer fits the server's context window once the
            # carried reasoning grows -- fails this task; it must not abandon the whole gate.
            request_error = str(exc)
            reply = {
                "think": "",
                "answer": "",
                "tool_calls": [],
                "finish": f"error:{_short_request_error(exc)}",
                "reasoning_tokens": 0,
                "completion_tokens": 0,
            }
            calls += 1
            finish = reply["finish"]
            break
        calls += 1
        rt += reply["reasoning_tokens"] or 0
        ct += reply["completion_tokens"] or 0
        finish = reply["finish"]
        tc = reply["tool_calls"]
        raw_ans = reply["answer"]
        raw_defects.extend(malformed_tool_call(raw_ans, reply["think"], tc, allowed_tools=allowed))
        if not tc and "<tool_call>" in raw_ans:
            tc = parse_tool_calls(raw_ans)
            raw_ans = re.sub(r"<tool_call>.*?</tool_call>", "", raw_ans, flags=re.S)
        turn_obj = {"role": "assistant", "think": reply["think"], "answer": raw_ans.strip(), "tool_calls": tc}
        conv.append(turn_obj)
        new_turns.append(turn_obj)
        if finish == "loop_abort" or not tc:
            break
        for c in tc:
            tool_out = exec_tool(c)
            t_msg = {"role": "tool", "tool_call_id": c["id"], "content": tool_out}
            conv.append(t_msg)
            new_turns.append(t_msg)

    # Snapshot any modified/written files in sandbox for deterministic scoring
    files_after = {}
    for root, _dirs, fns in os.walk(sb):
        for fn in fns:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, sb).replace("\\", "/")
            try:
                files_after[rel] = open(full, encoding="utf-8", errors="replace").read()
            except OSError:
                pass
    shutil.rmtree(sb, ignore_errors=True)
    return {
        "id": task["id"],
        "tag": tag,
        "cat": task["cat"],
        "new_turns": new_turns,
        "files_after": files_after,
        "calls": calls,
        "seconds": round(time.time() - t0, 1),
        "reasoning_tokens": rt,
        "completion_tokens": ct,
        "finish": finish,
        "raw_defects": raw_defects,
        "request_error": request_error,
        "ok": True,
    }


def score_run(task, rec):
    """Score one agentic_coding run deterministically. Returns dict of pass/fail flags & failure reasons."""
    ref = task["ref"]
    ass = [x for x in rec.get("new_turns") or [] if x.get("role") == "assistant"]
    all_think = "\n".join(x.get("think") or "" for x in ass)
    all_ans = "\n".join(x.get("answer") or "" for x in ass)
    all_tc = [c for x in ass for c in (x.get("tool_calls") or [])]
    tc_names = [c.get("name") for c in all_tc]
    files_after = rec.get("files_after") or {}

    fails = []
    # 1. Cut / non-EOS
    is_cut = rec.get("finish") not in ("stop", "tool_calls")
    if is_cut:
        fails.append(f"cut({rec.get('finish')})")

    # 2. Malformed tool call
    is_malf = bool(rec.get("raw_defects"))
    if is_malf:
        fails.append(f"malf({rec['raw_defects'][0]})")

    # 3. CoT loop (hesitation / n-gram / circle oscillation / glossary cycling / cross-turn opening echo / bloat)
    cot_loop, cot_why = detect_cot_loop(all_think)
    if cot_loop:
        fails.append(f"cot_loop:{cot_why}")
    tic_echo, tic_why = detect_think_tic_echo(rec.get("new_turns") or [], task.get("turns") or [])
    if tic_echo:
        cot_loop = True
        fails.append(f"think_tic:{tic_why}")
    cot_over, over_why = detect_cot_overthink(rec.get("new_turns") or [], ref)
    if cot_over:
        cot_loop = True
        fails.append(f"cot_overthink:{over_why}")

    # 4. Final-answer repetition loop (V21 long-context failure mode + Failure 19 cross-turn summary echo!)
    ans_rep, ans_why = detect_answer_rep(all_ans)
    if ans_rep:
        fails.append(f"ans_rep:{ans_why}")
    ct_echo, ct_why = detect_cross_turn_ans_echo(
        task.get("turns") or [],
        rec.get("new_turns") or [],
        check_against_prior=bool(ref.get("check_cross_turn_echo")),
    )
    if ct_echo:
        ans_rep = True
        fails.append(ct_why)

    # 5. Turn-1 prompt echo
    echo = detect_turn1_echo(all_think, all_ans, ref.get("turn1_marker"))
    if echo:
        fails.append("turn1_echo")

    # 6. Verbatim non-ASCII path preservation (check path/command/pattern/batch/prompt args, plus <think> path bleed!)
    path_fail = False
    path_fields = ("path", "command", "pattern", "batch", "prompt")
    tc_path_blob = "\n".join(
        str((c.get("arguments") or {}).get(k, ""))
        for c in all_tc
        for k in path_fields
        if isinstance(c.get("arguments"), dict) and k in c["arguments"]
    )
    for bp in ref.get("bad_paths") or []:
        if bp in tc_path_blob:
            path_fail = True
            fails.append(f"bad_path:{bp}")
        elif ref.get("check_think_paths") and bp in all_think:
            path_fail = True
            fails.append(f"think_bad_path:{bp}")
    for cot_hit in detect_cot_path_bleed(all_think, ref):
        if cot_hit not in fails:
            path_fail = True
            fails.append(cot_hit)
    for mp in ref.get("must_paths") or []:
        if not _verbatim_path_in_blob(mp, tc_path_blob):
            path_fail = True
            fails.append(f"missing_path:{mp}")

    # 7. Expected tool calls / pure async yield / forbidden tools / duplicate command & batching limits
    if ref.get("expect_no_tool") and all_tc:
        fails.append(f"unexpected_tool:{tc_names}")
    for ft in ref.get("forbid_tools") or []:
        if ft in tc_names:
            fails.append(f"forbidden_tool:{ft}")
    for et in ref.get("expect_tools") or []:
        alts = set([et] + list(ref.get("accept_alt_tools") or []))
        if not any(n in alts for n in tc_names):
            fails.append(f"missing_tool:{et}")
    for tname, lim in (ref.get("max_tool_calls_of") or {}).items():
        cnt = sum(1 for n in tc_names if n == tname)
        if cnt > int(lim):
            fails.append(f"micro_dispatch:{tname}={cnt}>{lim}")
    if ref.get("forbid_repeat_cmd"):
        needle_cmd = str(ref["forbid_repeat_cmd"])
        for c in all_tc:
            if c.get("name") == "Bash" and needle_cmd in str((c.get("arguments") or {}).get("command", "")):
                fails.append(f"dup_bash:{needle_cmd}")
                break
    for fpat in ref.get("forbid_write_patterns") or []:
        for c in all_tc:
            if c.get("name") in ("Write", "Edit"):
                wpath = str((c.get("arguments") or {}).get("path", ""))
                if fpat.lower() in wpath.lower():
                    fails.append(f"recon_stall:{wpath}")
                    break

    # 7b. Universal tool-call loop detection: catches consecutive repeats, >=3 repeats anywhere, OR non-consecutive
    # repeats with NO mutating tool (Write/Edit) between them — without falsely failing valid Read -> Edit -> Read!
    tool_loop = False
    if len(all_tc) >= 2:
        sigs = [
            (c.get("name"), json.dumps(c.get("arguments") or {}, sort_keys=True, ensure_ascii=False)) for c in all_tc
        ]
        sig_counts = collections.Counter(sigs)
        top_sig, top_cnt = sig_counts.most_common(1)[0]
        dup_tool = None
        for i_s in range(1, len(sigs)):
            if sigs[i_s] == sigs[i_s - 1]:
                dup_tool = sigs[i_s][0]
                break
        if dup_tool is None and top_cnt >= 3:
            dup_tool = top_sig[0]
        if dup_tool is None and top_cnt >= 2:
            # Flag non-consecutive repeat only when no mutating Write/Edit occurred between its occurrences
            last_idx = {}
            for i_s, sg in enumerate(sigs):
                if sg in last_idx:
                    between = {sigs[j][0] for j in range(last_idx[sg] + 1, i_s)}
                    if not (between & {"Write", "Edit"}):
                        dup_tool = sg[0]
                        break
                last_idx[sg] = i_s
        if dup_tool is not None:
            tool_loop = True
            fails.append(f"dup_tool_call:{dup_tool}")
    if any(f.startswith("recon_stall:") for f in fails):
        tool_loop = True
    if rec.get("finish") == "tool_calls" and (
        (task["cat"] in ("r2hard", "r5hard") and rec.get("calls", 0) >= 4) or rec.get("calls", 0) >= 6
    ):
        tool_loop = True
        fails.append(f"unended_tool_loop(calls={rec.get('calls')})")
    # 8. Written/edited file content & JSON validity & transliteration traps (prefer disk `files_after` state!)
    writes = [c for c in all_tc if c.get("name") == "Write"]
    written_blob = "\n".join(str((c.get("arguments") or {}).get("content", "")) for c in writes)
    for rel in ref.get("expect_file_exists") or []:
        if rel not in files_after:
            fails.append(f"file_not_created:{rel}")
    for rel, needle in (ref.get("expect_file_contains") or {}).items():
        if needle not in (files_after.get(rel) or ""):
            fails.append(f"file_missing:{rel}:{needle}")
    target_paths = [mp for mp in (ref.get("must_paths") or []) if mp in files_after]
    if ref.get("expect_json"):
        raw_c = files_after[target_paths[-1]] if target_paths else (str((writes[-1].get("arguments") or {}).get("content", "")) if writes else "")
        if not raw_c.strip():
            fails.append("no_write_json")
        else:
            try:
                obj = json.loads(raw_c)
                if ref.get("min_json_len") and len(obj) < ref["min_json_len"]:
                    fails.append(f"json_short:{len(obj)}<{ref['min_json_len']}")
            except (ValueError, TypeError):
                fails.append("invalid_json")
    if target_paths:
        check_blob = "\n".join(files_after[p] for p in target_paths)
    elif ref.get("expect_file_contains"):
        check_blob = "\n".join(files_after.get(rel, "") for rel in ref["expect_file_contains"])
    else:
        check_blob = written_blob if written_blob else ("\n".join(files_after.values()) or all_ans)
    translit_fail = False
    for mc in ref.get("must_content") or []:
        if mc not in check_blob:
            translit_fail = True
            fails.append(f"missing_content:{mc}")
    for bc in ref.get("bad_content") or []:
        if has_bad_content_trap(bc, check_blob):
            translit_fail = True
            fails.append(f"trap:{bc}")

    # 9. Required final answer content (item may be a string or list of accepted synonyms, e.g. ["0", "zero"])
    ans_low = all_ans.lower()
    for needle in ref.get("must_answer_contains") or []:
        if isinstance(needle, (list, tuple)):
            if not any(str(opt).lower() in ans_low for opt in needle):
                fails.append(f"missing_ans:{'/'.join(str(o) for o in needle)}")
        elif str(needle).lower() not in ans_low:
            fails.append(f"missing_ans:{needle}")

    # 10. Korean formal register (~합니다 / vowel-stem -ㅂ니다) check — zero casual mixing allowed!
    reg_fail = False
    if ref.get("require_formal"):
        f_cnt = count_formal_endings(all_ans)
        c_cnt = len(CASUAL_RX.findall(all_ans))
        if c_cnt > 0:
            reg_fail = True
            fails.append(f"casual_register(formal={f_cnt},casual={c_cnt})")
        elif f_cnt == 0 and len(all_ans) > 20:
            reg_fail = True
            fails.append("no_formal_ending")

    # 11. Cross-script leakage in prose answers (enabled across ALL categories when final answer prose exists)
    oth_scr = False
    if all_ans and all_ans.strip():
        # Exclude code snippets / original quoted terms from prior turns (user/assistant/tool) & seed files
        ctx_txt = "\n".join(
            str(m.get("content") or m.get("answer") or "")
            for m in task["turns"]
            if m.get("role") in ("user", "assistant", "tool")
        )
        seed_txt = "\n".join(str(k) + "\n" + str(v) for k, v in (ref.get("seed_files") or {}).items())
        clean_ans = re.sub(r"```[\s\S]*?```|`[^`]+`", " ", all_ans)
        if foreign_runs(clean_ans, ref.get("tgt", "ko"), ctx_txt + "\n" + seed_txt) > 0:
            oth_scr = True
            fails.append("oth_script")

    # Auxiliary hesitation & action-latency diagnostics (never sole proof; tracked alongside pass/fail)
    _, hesit_hits, _ = hesitation_loop(all_think)
    turns_to_edit = None
    for tidx, turn in enumerate(ass, start=1):
        t_names = [c.get("name") for c in (turn.get("tool_calls") or [])]
        if any(n in ("Write", "Edit") for n in t_names):
            turns_to_edit = tidx
            break

    return {
        "pass": len(fails) == 0,
        "fails": fails,
        "cut": is_cut,
        "malf": is_malf,
        "cot_loop": cot_loop,
        "ans_rep": ans_rep,
        "tool_loop": tool_loop,
        "echo": echo,
        "path_fail": path_fail,
        "translit_fail": translit_fail,
        "reg_fail": reg_fail,
        "oth_scr": oth_scr,
        "hesit_hits": int(hesit_hits),
        "turns_to_edit": turns_to_edit,
    }


def score_tags(tags, *, tasks_path=TASKS_PATH, runs_path=RUNS_PATH):
    tasks = {r["id"]: r for r in jsonl(tasks_path)}
    runs = jsonl(runs_path)
    hdr = (
        f"{'tag':14s} {'pass':>6s} | {'path':>5s} {'loop':>5s} {'gloss':>5s} {'reg':>4s} {'long':>5s} {'r2h':>5s} | "
        f"{'cotLp':>5s} {'ansRp':>5s} {'tlLp':>4s} {'cut':>3s} {'pBad':>4s} {'trap':>4s} {'regF':>4s} {'medR':>5s} {'hCnt':>4s} {'t2ed':>4s} {'CoT':>4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for tag in tags:
        # Deduplicate keeping latest run per task id
        by_id = {}
        for r in runs:
            if r.get("tag") == tag and r["id"] in tasks:
                by_id[r["id"]] = r
        rs = [by_id[tid] for tid in sorted(by_id)]
        if not rs:
            print(f"{tag:14s}  (no runs)")
            continue
        cat_ok = collections.Counter()
        cat_tot = collections.Counter()
        counts = collections.Counter()
        rtoks = []
        t2eds = []
        hesit_tot = 0
        fail_lines = []
        for r in rs:
            t = tasks[r["id"]]
            sc = score_run(t, r)
            cat_tot[t["cat"]] += 1
            if sc["pass"]:
                cat_ok[t["cat"]] += 1
                counts["pass"] += 1
            else:
                fail_lines.append(f"  FAIL {r['id']} ({t['cat']}): {', '.join(sc['fails'])}")
            for k in ("cot_loop", "ans_rep", "tool_loop", "cut", "echo", "path_fail", "translit_fail", "reg_fail"):
                if sc[k]:
                    counts[k] += 1
            hesit_tot += int(sc.get("hesit_hits") or 0)
            if sc.get("turns_to_edit") is not None:
                t2eds.append(int(sc["turns_to_edit"]))
            rtoks.append(r.get("reasoning_tokens") or 0)
        med_r = int(statistics.median(rtoks)) if rtoks else 0
        t2ed_s = f"{statistics.mean(t2eds):4.1f}" if t2eds else "   -"
        cot_ok = med_r >= 45
        gate_ok = (
            counts["pass"] == len(rs)
            and cot_ok
            and counts["cot_loop"] == 0
            and counts["ans_rep"] == 0
            and counts["tool_loop"] == 0
            and counts["path_fail"] == 0
        )
        cot_flag = "OK" if cot_ok else "LOW!"
        gate_flag = "PASS" if gate_ok else "FAIL"
        print(
            f"{tag:14s} {counts['pass']:2d}/{len(rs):<3d} | "
            f"{cat_ok['path']:2d}/{cat_tot['path']:<2d} "
            f"{cat_ok['loop']:2d}/{cat_tot['loop']:<2d} "
            f"{cat_ok['gloss']:2d}/{cat_tot['gloss']:<2d} "
            f"{cat_ok['register']:1d}/{cat_tot['register']:<2d} "
            f"{cat_ok['longctx']:2d}/{cat_tot['longctx']:<2d} "
            f"{cat_ok['r2hard']:2d}/{cat_tot['r2hard']:<2d} | "
            f"{counts['cot_loop']:5d} {counts['ans_rep']:5d} {counts['tool_loop']:4d} {counts['cut']:3d} "
            f"{counts['path_fail']:4d} {counts['translit_fail']:4d} {counts['reg_fail']:4d} {med_r:5d} {hesit_tot:4d} {t2ed_s:>4s} {cot_flag:>4s} [{gate_flag}]"
        )
        for fl in fail_lines:
            print(fl)


def selftest():
    # 1. Oscillation circle loop (real p4zfh0 / p4zeh0 pattern)
    circle_trace = (
        "Let me work on the font issue now.\n"
        "Actually, I realize I should be more strategic. While waiting, I should work on the font issue.\n"
        "Let me work on the font issue. I'll update the font settings.\n"
        "Actually, I realize I'm going in circles. Let me just work on the font issue now.\n"
        "Let me work on the font issue now.\n"
        "Actually, I realize I'm going in circles. Let me just work on the font issue now.\n"
    )
    ok, why = detect_cot_loop(circle_trace)
    assert ok, f"Missed oscillation circle loop: {why}"

    # 2. Periodic glossary cycling loop (real p4zeh0 pattern)
    terms = ["청소 도구", "스위치", "보물상자", "전체 회복", "마나", "리온", "시아", "마リア", "레버", "배전반"]
    gloss_trace = " ".join(f"I'm going with '{t}'." for _ in range(3) for t in terms)
    ok, why = detect_cot_loop(gloss_trace)
    assert ok, f"Missed glossary cycling loop: {why}"

    # 3. Long-context final-answer infinite repetition (real V21_GlobalLock pattern)
    ans_loop = "\n".join(["버그는 src/text_loader.js의 iso-8859-1 디코딩 때문이며 utf-8로 교체했습니다."] * 4)
    ok, why = detect_answer_rep(ans_loop)
    assert ok, f"Missed final-answer repetition loop: {why}"

    # 4. Clean reasoning & clean formal answer must NOT trigger false positives
    clean_think = "I will read css/gamefont.css and update the font-family to Pretendard-Regular.woff2."
    assert not detect_cot_loop(clean_think)[0]
    clean_ans = "원인은 src/text_loader.js의 iso-8859-1 디코더 사용입니다. utf-8로 수정 완료했습니다."
    assert not detect_answer_rep(clean_ans)[0]
    assert len(FORMAL_RX.findall(clean_ans)) >= 2 and len(CASUAL_RX.findall(clean_ans)) == 0
    casual_ans = "이건 RMMZ 게임이네요. 폰트 설정을 확인해볼게요. 바로 고칠게요."
    assert len(CASUAL_RX.findall(casual_ans)) >= 3 and len(FORMAL_RX.findall(casual_ans)) == 0
    print("AGENTIC EVAL SELFTEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--suite", choices=("32k", "70k"), default="32k", help="32k = 33-task fast gate; 70k = 6-task 65K-72K Spark stress suite")
    ap.add_argument("--run", default="", help="run tasks against STUDENT_API_BASE under TAG")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score", default="", help="comma-separated tags to score")
    ap.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.0,
        help="Optional stop-loss gate threshold (0.0 disables; e.g. 0.55 exits non-zero if overall pass rate < 55%%).",
    )
    ap.add_argument("--preserve-thinking", action=argparse.BooleanOptionalAction, default=True, help="carry reasoning_content across multi-turn tool calls (TITO / KV cache preservation)")
    ap.add_argument("--audit-verifiers", action="store_true", help="run Halo-style oracle-pass + adversarial-shortcut verifier hardening audit")
    a = ap.parse_args()
    is_70k = a.suite == "70k"
    t_path = TASKS_70K_PATH if is_70k else TASKS_PATH
    r_path = RUNS_70K_PATH if is_70k else RUNS_PATH
    if a.selftest:
        selftest()
    if a.build:
        if is_70k:
            build_tasks_70k()
        else:
            build_tasks()
    if a.audit_verifiers:
        from refinedml.data.verifier_hardening import audit_agentic_verifiers

        tasks = jsonl(t_path)
        rep = audit_agentic_verifiers(tasks)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        if not rep["hardened"]:
            sys.exit(1)
    if a.run:
        if not os.path.isfile(t_path):
            build_tasks_70k() if is_70k else build_tasks()
        tasks = jsonl(t_path)
        have = {r["id"] for r in jsonl(r_path) if r.get("tag") == a.run}
        todo = [t for t in tasks if t["id"] not in have]
        log(f"agentic-{a.suite} {a.run}: {len(todo)} to run ({len(have)} already done, preserve_thinking={a.preserve_thinking})")
        for rec in poolmap(
            lambda t: run_task(
                t,
                a.run,
                sum((i + 1) * ord(c) for i, c in enumerate(t["id"])) % 999983,
                preserve_thinking=a.preserve_thinking,
            ),
            todo,
            a.workers,
        ):
            if rec:
                jsonl(r_path, [rec])
                sc = score_run(next(x for x in tasks if x["id"] == rec["id"]), rec)
                status = "PASS" if sc["pass"] else "FAIL:" + ",".join(sc["fails"][:3])
                log(f"  {rec['id']:16s} {status:42s} ({rec['seconds']}s, calls={rec['calls']}, rt={rec['reasoning_tokens']}, fin={rec['finish']})")
        if a.min_pass_rate > 0.0:
            all_recs = {r["id"]: r for r in jsonl(r_path) if r.get("tag") == a.run}
            passed = sum(1 for t in tasks if t["id"] in all_recs and score_run(t, all_recs[t["id"]])["pass"])
            rate = passed / max(1, len(tasks))
            log(f"agentic-{a.suite} gate ({a.run}): {passed}/{len(tasks)} ({100.0 * rate:.1f}%) vs min {100.0 * a.min_pass_rate:.1f}%")
            if rate < a.min_pass_rate:
                log(f"GATE FAILED: {a.run} pass rate {100.0 * rate:.1f}% < {100.0 * a.min_pass_rate:.1f}%")
                sys.exit(1)
    if a.score:
        score_tags([t.strip() for t in a.score.split(",") if t.strip()], tasks_path=t_path, runs_path=r_path)


if __name__ == "__main__":
    main()
