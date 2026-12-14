# Synthetic Training, Validation, and Evaluation Datasets (`data/`)

All datasets in `data/` are 100% clean-room synthetic or curated from self-observed structural failure patterns and refined via **Teacher-Guided On-Policy Refinement** (`google/gemma-4-31b-it` + Stock `Qwen4` reference anchoring).

The `5,065` training examples are partitioned losslessly by **structural schema and training intent** into seven subdirectories, alongside seven held-out validation splits (`validation/`, `222` rows) and eight held-out evaluation suites (`eval_suites/`, `1,407` IDs, including the 33-task multilingual `agentic` pre-deployment gate and the 6-task `67.4K–70.0K` `agentic-70k` long-horizon stress gate).

## Directory Overview

| Subdirectory | Role | Rows | Shards | Primary Schema | Target Failure Modes / Capability |
|---|---|---:|---|---|---|
| [`core_translation/`](core_translation/) | Train | 1,941 | `00_base`: 1,929 · `02_r1_redesign`: 12 | 2-turn (`turns`) | 16-language bidirectional translation, 3-lang pivots, long documents, register constraints |
| [`euro6_multilingual/`](euro6_multilingual/) | Train | 295 | `00_base`: 283 · `01_p4zh`: 12 | 2-turn & 6-turn (`turns`) | 6 European languages (`nl, pl, cs, sv, el, uk`) translation, everyday Q&A, language switching |
| [`transliteration_sfx/`](transliteration_sfx/) | Train | 938 | `00_base`: 938 | 2-turn (`turns`) | Proper nouns, loanword transliteration conventions, game/tech terminology, 20-language SFX |
| [`multiturn_conversation/`](multiturn_conversation/) | Train | 256 | `00_base`: 242 · `02_r1_redesign`: 14 | 4–10 turns (`turns`) | Multi-turn language switching + distractor-shuffled `8K–12K` long-context EOS anchors |
| [`tool_calling_batch/`](tool_calling_batch/) | Train | 558 | `00_base`: 461 · `01_p4zh`: 6 · `02_r1_redesign`: 35 · `03_r2_agentic`: 56 | 2–17 turns + `tools=true` | Batch localization via `Write`/`Read`/`Edit`/`Bash`/`Glob`/`Agent`, verbatim non-ASCII paths, control codes |
| [`loop_exit_antidotes/`](loop_exit_antidotes/) | Train | 356 | `00_base`: 272 · `01_p4zh`: 64 · `02_r1_redesign`: 20 | `prefix`/`learn` (298) + direct (58) | Recovery from CoT cycling, Chinese `<think>` newline loops, glossary cycles, pre-tool stalls |
| [`capability_anchors/`](capability_anchors/) | Train | 721 | `00_base`: 721 | 2-turn (`turns`) | Base coding, reasoning, writing, formatting, and non-Latin clean-answer preservation |
| [`validation/`](validation/) | Val | 222 | 7 splits (`val*.jsonl`) | Held-out val | Single-load post-training cross-entropy & logit diagnostics across core/on-policy/euro6/translit/agentic-r2 |
| [`eval_suites/`](eval_suites/) | Eval | 1,407 | 8 suites (`tasks_*.jsonl`) | Task specs | Strictly held-out benchmarks incl. 33-task `tasks_agentic_eval.jsonl` & 6-task 70K `tasks_agentic_70k.jsonl` (`0/0` overlap with train) |

## Incremental Shards & Dataset Operations (`refinedml-data`)

Each category stores **immutable numbered shards** (`00_base.jsonl`, `01_p4zh.jsonl`, `02_r1_redesign.jsonl`, ...) registered in [`increments.toml`](increments.toml). Historical shards are never modified in place.

- **`00_base`**: `4,846` baseline rows across all 7 categories.
- **`01_p4zh`**: `82` post-audit increment rows (`loop_exit_antidotes` +64, `euro6_multilingual` +12, `tool_calling_batch` +6).
- **`02_r1_redesign`**: `81` clean-room redesign rows (`tool_calling_batch` +35, `loop_exit_antidotes` +20, `multiturn_conversation` +14, `core_translation` +12).
- **`03_r2_agentic`**: `56` clean-room on-policy (`stock` Qwen4-35B-A3B) multilingual agentic SFT rows (`tool_calling_batch` +56, 100% disjoint from all eval/val project paths: 18 `Agent` bulk delegation incl. 5 long-context, 18 duplicate-Bash escapes with `history: drop` & 5–8 prior Bash turns incl. 6 long-context, 20 `8K–11K` verbatim non-ASCII path `Write` rows across 4 log styles; KO 20 · EN 16 · JA 11 · DE 3 · FR 3 · ZH 2 · RU 1). Build/audit: `uv run python -m refinedml.data.build_r2_agentic --audit-only`.

> **Note for Next Redesign (`r2`):** Real-world 70K coding-agent rollout audits showed that legacy `00_base` CoT-truncation rows (`toolexit`/`fastexit`/`tooldirect`/`writexit`/`listexit`/`cotexit`, 410 rows total) and narrow `Write`/`Bash`-only tool priors (`0` `Agent` subagent tool calls) over-compressed agentic reasoning depth (`medR 85 -> 22 -> 4`). See `HANDOFF.md` for the `r2` clean exclusion/rebalancing filter plan.

```bash
# Verify Pydantic schemas, README coverage, and 0/0 held-out eval leakage
uv run refinedml-data verify

# 1) Full cumulative assembly (use when starting clean from stock — exact 1.0 epoch/row)
uv run refinedml-data assemble --mode full --out runs/assembled/train.jsonl

# 2) Incremental replay assembly (use when continuing from an already-trained checkpoint at lower LR)
uv run refinedml-data assemble --mode replay --since 02_r1_redesign --replay-ratio 0.20 --out runs/assembled/train-replay.jsonl

# 3) Delta-only inspection / smoke assembly
uv run refinedml-data assemble --mode delta --since 02_r1_redesign --out runs/assembled/train-delta.jsonl
```

Every `assemble` run writes a sidecar `<out>.manifest.json` with shard SHA-256 digests and row fingerprints. Completed checkpoints save `trained_manifest.json`, and `refinedml-preflight` / `refinedml-train` automatically blocks accidental double-exposure (`>50%` row overlap) when resuming from an already-trained checkpoint.

## Leakage & Clean-Room Hygiene Policy

- **Zero held-out overlap**: Every training row is verified against all `1,407` tasks in `eval_suites/` by both exact `id` match and normalized user-prompt hash.
- **Zero private/copyrighted content**: Zero personal paths, hostnames, API keys, or commercial game assets/titles are permitted in `data/`, Git, or HF Space.
- **Native reasoning preservation**: Assistant turns preserve Qwen4 `<think>...</think>` reasoning rather than collapsing CoT into zero-thought templates.
