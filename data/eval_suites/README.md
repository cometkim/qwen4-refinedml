# `eval_suites/` — Strictly Held-Out Evaluation Task Specifications (`1,407` JSONL tasks + `100` SWE-bench IDs)

All task definitions in `eval_suites/` are strictly held out from training (`0` ID overlap, `0` user-prompt overlap, verified by `uv run refinedml-data verify`) and executed through the engine-neutral `refinedml-eval` CLI against any OpenAI-compatible `STUDENT_API_BASE`.

| File | Tasks | Suite Key | Description |
|---|---:|---|---|
| `tasks_eval.jsonl` | 1,116 | `core` | Core 16-language suite (`core-trans` 254, `core-long` 133, `core-hcode` 55, `core-preserve` 719): translation (`228`), instruction (`26`), long-doc (`10`), multi-turn (`75`), batch (`48`), everyday/general (`120`), school/comp math (`150` + `343`), hard code (`55`), logic (`51`) |
| `tasks_euro6_eval.jsonl` | 162 | `euro6` | 6 European languages (`nl, pl, cs, sv, el, uk`): single-turn translation (`78`), instruction (`30`), general (`30`), multi-turn language switching (`24` conversations / `72` turns) |
| `tasks_toolbatch_eval.jsonl` | 24 | `toolbatch` | Large-batch & multi-tool (`Write`/`Read`/`Bash`) localization stress test |
| `tasks_translit_eval.jsonl` | 48 | `translit` | Hand-crafted proper-noun transliteration traps + 20-language SFX/onomatopoeia (`214` scored terms) |
| `tasks_rpgbatch_eval.jsonl` | 12 | `rpgbatch` | Synthetic RPG-Maker string-table batch localization + control-code/placeholder preservation |
| `tasks_cotstress_eval.jsonl` | 6 | `cotstress` | Dense katakana, rare vocabulary, and TSV tool-write CoT hesitation stress probes |
| `tasks_agentic_eval.jsonl` | 33 | `agentic` | Pre-deploy multilingual coding-agent guardrail (`<=32K`): non-ASCII verbatim paths, `Agent` subagent batching, dup-`Bash` escape, register/glossary fidelity, hesitation (`hCnt`, `t2ed`), and CoT depth (`medR >= 45`) |
| `tasks_agentic_70k.jsonl` | 6 | `agentic-70k` | True `65K–72K` long-horizon multilingual stress gate (`>=96K` ctx): 35-turn dup-`Bash`, 66K paths, 70K EOS |
| `swebench_verified_hard50_ids.json` / `swebench_verified_100_ids.json` | 50–100 | `swebench` | Optional air-gapped (`--network none`, `--wall-limit 0`, turn cap 80) SWE-bench Verified final coding gate with monotonic `50–100` sample nesting (`hard50` first, then stratified `verified100`) |

## Running Evaluations

```bash
# 1. Verify your OpenAI-compatible student endpoint is reachable
uv run refinedml-eval --health

# 2. Fast screening profiles (11-20 min)
uv run --extra eval refinedml-eval --suites t1-fast --tag r7t10 --workers 12
uv run --extra eval refinedml-eval --suites t2-fast --tag r7t20 --workers 12
uv run --extra eval refinedml-eval --suites student-fast --tag r7o0 --workers 12

# 3. Optional air-gapped SWE-bench Verified final gate (64K ctx server, 50-100 samples)
uv run --extra eval refinedml-eval --suites swebench --tag r7o0 --workers 8 --swebench-limit 50

# 4. Score on CPU (with MetricX-24 QE)
uv run --with torch --with transformers --with sentencepiece --with protobuf --with accelerate \
  refinedml-eval --score student-fast --tags stock,r7o0
uv run --extra eval refinedml-eval --score swebench --tags stock,r7o0 --swebench-limit 50
```
