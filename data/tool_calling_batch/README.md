# `tool_calling_batch/` — Large-Batch Localization & Structured Tool Calling

- **Shards**: `00_base.jsonl` (`461` rows) + `01_p4zh.jsonl` (`6` rows: `eurowrite-direct`) + `02_r1_redesign.jsonl` (`35` rows) + `03_r2_agentic.jsonl` (`54` rows) = **`556` rows**
- **Structure**: Tool-calling trajectories (`2` to `10` turns: `user -> assistant(tool_calls) -> tool -> assistant`), `tools: true`; `03_r2_agentic` uses the explicit 6-tool schema (`Read`, `Write`, `Edit`, `Bash`, `Glob`, `Agent`)
- **Effort mix**: `high` (`556`); `03_r2_agentic` `r2-dupescape` rows use `history: "drop"` so only the post-reminder corrective tool call is learned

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
- **r2 agentic clean-room** (`03_r2_agentic.jsonl`, 54 rows, KO 19 / EN 16 / JA 11 / DE 3 / FR 2 / ZH 2 / RU 1; builder `refinedml/data/build_r2_agentic.py`):
  - `r2-agent-delegate` (18): one consolidated `Agent` call listing every exact file path for multi-file / large-batch translation (incl. `Glob -> Agent` discovery chains) — no per-file micro-subagents, no inline paste, no Bash.
  - `r2-dupescape` (16): multi-turn duplicate-`Bash` `<system-reminder>` / `No such file` rows → deliberate long `<think>` then switch to `Agent`, `Glob` (discovery) or `Write` (creates parent directories), with **0 repeated Bash after the reminder**.
  - `r2-verbatimpath` (20): 8.8K–11.1K rendered-token saturated-context rows (long synthetic audit log) whose final request is one `Write` call to a non-ASCII path (Korean+katakana, Japanese kanji/kana, German umlauts, French accents, Russian `ё`, Chinese) — path copied verbatim inside BOTH `<think>` and the tool argument.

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
