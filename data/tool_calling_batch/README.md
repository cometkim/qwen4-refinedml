# `tool_calling_batch/` — Large-Batch Localization & Structured Tool Calling

- **Shards**: `00_base.jsonl` (`461` rows) + `01_p4zh.jsonl` (`6` rows: `eurowrite-direct`) = **`467` rows**
- **Structure**: Tool-calling trajectories (`2` to `7` turns: `user -> assistant(tool_calls) -> tool -> assistant`), `tools: true`
- **Effort mix**: `high` (`467`)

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
