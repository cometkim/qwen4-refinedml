# `eval_suites/` — Strictly Held-Out Evaluation Task Specifications (`1,368` tasks)

All task definitions in `eval_suites/` are strictly held out from training (`0` ID overlap, `0` user-prompt overlap, verified by `uv run refinedml-data verify`) and executed through the engine-neutral `refinedml-eval` CLI against any OpenAI-compatible `STUDENT_API_BASE`.

| File | Tasks | Suite Key | Description |
|---|---:|---|---|
| `tasks_eval.jsonl` | 1,116 | `core` | Core 16-language suite: translation (`228`), instruction (`26`), long-doc (`10`), multi-turn (`75`), batch (`48`), everyday/general (`120`), school/comp math (`150` + `343`), hard code (`55`), logic (`51`), + diagnostic items |
| `tasks_euro6_eval.jsonl` | 162 | `euro6` | 6 European languages (`nl, pl, cs, sv, el, uk`): single-turn translation (`78`), instruction (`30`), general (`30`), multi-turn language switching (`24` conversations / `72` turns) |
| `tasks_toolbatch_eval.jsonl` | 24 | `toolbatch` | Large-batch & multi-tool (`Write`/`Read`/`Bash`) localization stress test |
| `tasks_translit_eval.jsonl` | 48 | `translit` | Hand-crafted proper-noun transliteration traps + 20-language SFX/onomatopoeia (`214` scored terms) |
| `tasks_rpgbatch_eval.jsonl` | 12 | `rpgbatch` | Synthetic RPG-Maker string-table batch localization + control-code/placeholder preservation |
| `tasks_cotstress_eval.jsonl` | 6 | `cotstress` | Dense katakana, rare vocabulary, and TSV tool-write CoT hesitation stress probes |

## Running Evaluations

```bash
# 1. Verify your OpenAI-compatible student endpoint is reachable
uv run refinedml-eval --health

# 2. Run any subset of suites
uv run refinedml-eval --suites core,euro6,toolbatch,translit,rpgbatch,cotstress --tag my-run --workers 6

# 3. Score on CPU
uv run refinedml-eval --score goals,euro6,toolbatch,translit,rpgbatch,cotstress --tags stock,my-run
```
