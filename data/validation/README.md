# `validation/` — Held-Out Multi-Axis Validation Splits (`210` rows)

Evaluated in a single base-model load (`train_lora.py --eval-only --eval-val ...`) immediately after training to detect regression across every axis before launching full inference benchmarks.

| File | Rows | Purpose |
|---|---:|---|
| `val.jsonl` | 48 | Core 16-language translation, instruction & general baseline loss |
| `val-onpolicy.jsonl` | 52 | Teacher-refined on-policy trajectories (tracks teacher alignment) |
| `val-w3.jsonl` | 30 | Multi-turn & tool-calling batch trajectories |
| `val-w45.jsonl` | 40 | Hard edge cases, loop-exit, and mixed-script passages |
| `val-euro6.jsonl` | 24 | 6 European languages (`nl, pl, cs, sv, el, uk`) generalization |
| `val-translit.jsonl` | 16 | Proper-noun transliteration & 20-language SFX generalization |

All 6 files follow the same `turns` JSONL schema used in `core_translation/` and have zero overlap with `train.jsonl` or `eval_suites/`.
