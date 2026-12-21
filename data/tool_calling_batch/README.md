# `tool_calling_batch/` — Large-Batch Localization & Structured Tool Calling

- **Shards**: `00_base.jsonl` (`461` rows) + `01_p4zh.jsonl` (`6` rows: `eurowrite-direct`) + `02_r1_redesign.jsonl` (`35` rows) + `03_r2_agentic.jsonl` (`56` rows) + `04_muse_agentic.jsonl` (`48` rows) = **`606` rows**
- **Structure**: Tool-calling trajectories (`2` to `28+` turns: `user -> assistant(tool_calls) -> tool -> assistant`), `tools: true`; `03_r2_agentic` and `04_muse_agentic` (tool families) use the explicit 6-tool schema (`Read`, `Write`, `Edit`, `Bash`, `Glob`, `Agent`)
- **Effort mix**: `high` (`606`); `03_r2_agentic` `r2-dupescape` and `04_muse_agentic` `r3-muse-inertia-escape` rows use `history: "drop"` so only the post-reminder corrective tool call is learned (ending cleanly on the assistant turn)

## Intent

Trains reliable agentic localization workflows where the model reads, translates, and writes structured string tables (JSON, TSV, RPG dialogue scripts, code-adjacent i18n bundles) via tool calls (`Write`, `Read`, `Bash`) instead of dumping raw files inline or corrupting markup.

Specifically enforces:
1. **Strict tool execution**: calling `Write` cleanly without pre-tool hesitation loops or emitting raw `<tool_call>` markup as plain text.
2. **100% control-code & placeholder fidelity**: preserving variables (`%s`, `{0}`, `\n`, `\C[1]`, `\N[2]`, HTML/Markdown tags, JSON keys, and entry IDs) verbatim.
3. **Zero cross-script leakage inside translated JSON/TSV payloads**, including European target batch writes (`eurowrite-direct`).

## Major Groups

- Batch write/read/chain workflows: `toolbatch-write` (70), `toolbatch-rpg` (68), `toolbatch-chain` (40), `toolbatch-script` (33), `toolbatch-cotclean` (8)
- Direct concise-CoT tool execution: `tooldirect-rpg` (32), `tooldirect-tsv` (24), `tooldirect-rw` (20), `tooldirect-py` (20), `eurowrite-direct` (6)
- Structured batch strings & documents: `batch-strings` (64), `batch-document` (39), `batch-strings-tool` (37), `batch-long-tool` (13)
- r1 redesign (35): `toolbatch-agentpath` (16), `toolbatch-agentformal` (9), `toolbatch-translit` (6), `toolbatch-longctx` (4)
- **r2 agentic clean-room (on-policy `stock` Qwen4-35B-A3B)** (`03_r2_agentic.jsonl`, 56 rows, KO 20 / EN 16 / JA 11 / DE 3 / FR 3 / ZH 2 / RU 1; builder/auditor `refinedml/data/build_r2_agentic.py`, 100% disjoint from all eval/val project names):
  - `r2-agent-delegate` (18): one consolidated `Agent` call listing every exact file path for multi-file / large-batch translation (incl. 4 `Glob -> Agent`, 1 `Read -> Agent`, and 5 long-context `6K–9K` token rows) — no per-file micro-subagents, no inline paste, no Bash.
  - `r2-dupescape` (18): 5–8 prior duplicate-`Bash` turns + `<system-reminder>` / `No such file` (incl. 6 long-context `6K–9K` token rows, `history: "drop"`) → deliberate on-policy `<think>` then immediate switch to `Agent` (9), `Write` (5), or `Glob` (4) with **0 repeated Bash** and clean assistant termination.
  - `r2-verbatimpath` (20): `8K–11K` real-BPE-token saturated-context rows across 4 distinct workspace log styles (incl. 6 `Read -> Write` chains and 4 strict 3-line concise-EOS exits) whose target non-ASCII path (Korean+katakana, Japanese kanji/kana, German umlauts, French accents, Russian `ё`, Spanish `ñ`, Polish diacritics, Chinese+kana) is copied verbatim inside BOTH `<think>` and valid target-locale `Write` code.
- **r3 Hybrid Muse Glimmer 1.5 compressed-CoT distillation** (`04_muse_agentic.jsonl`, 48 rows, builder/auditor `refinedml/data/build_r3_muse_shard.py`, strict `<think>` compression `<= 750` chars / hard `<= 920` chars, 100% clean-room disjoint from eval/val & `r2b` DPO):
  - `r3-muse-inertia-escape` (14): 16–28 prior repeated-`Bash` turns inside `6K–11K` logs (`history: "drop"`) → immediate Turn-0 escape to ONE consolidated `Agent` (10) or `Write` (4) with compressed deliberate `<think>` and 0 repeated Bash.
  - `r3-muse-direct-delegate` (10): pre-verified 4–6 small files → immediate Turn-1 single consolidated `Agent` call enumerating all exact paths (0 exploratory Bash/Glob/Read) + concise summary.
  - `r3-muse-longpath-write` (10): `9K–13K` saturated workspace logs → single `Write` with `ast.parse`-valid UTF-8 Python preserving non-ASCII paths verbatim in BOTH `<think>` and tool args + concise EOS.
  - `r3-muse-glossary-write` (8): Korean RPG glossary & handover `Write` / `Read -> Write` cleanup (6 KO + 2 clean-Joyo JA) enforcing standard Korean transliterations (`사가`, `엘릭서`, `레버넌트`, `버서커`, `키아로스쿠로`, `발키리`) with zero traps.
  - `r3-muse-highif-multilingual` (6): zero-preamble high-IF JA/Euro6 localization and multi-turn language switching with 0 Simplified-ZH leakage.

## JSONL Schema

```json
{
  "id": "tbtr-write-ko-01",
  "group": "toolbatch-write",
  "effort": "high",
  "tools": true,
  "turns": [
    {"role": "user", "content": "Translate all 30 entries and write the output JSON using Write..."},
    {
      "role": "assistant",
      "think": "...",
      "answer": "",
      "tool_calls": [{"name": "Write", "arguments": {"path": "out.json", "content": "{...}"}}]
    },
    {"role": "tool", "content": "OK: wrote out.json", "tool_call_id": "call_0"},
    {"role": "assistant", "think": "...", "answer": "Wrote all 30 translated entries to out.json."}
  ]
}
```
