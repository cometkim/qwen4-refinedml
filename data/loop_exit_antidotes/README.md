# `loop_exit_antidotes/` — Prefix-Conditioned & Direct Loop-Exit Trajectories

- **Shards**: `00_base.jsonl` (`272` rows) + `01_p4zh.jsonl` (`64` rows: `writexit` 24, `listexit` 24, `sfxpick` 16) = **`336` rows**
- **Structure**:
  - **278 prefix-conditioned exit rows** (`prefix` + `learn` schema — loss masked over the looping CoT prefix, applied ONLY to the decisive exit + answer/tool-call suffix!)
  - **58 direct-exit pairs** (`turns` schema — concise CoT directly reaching a clean answer without rumination)
- **Effort mix**: `high` (`336`) | `tools: true` on `182` rows

## Intent

Reasoning models occasionally fall into self-reinforcing CoT loops: repeating verification steps before a `Write` tool call, re-drafting creative stories endlessly, brainstorming redundant list items until the token cap, or oscillating between candidate sound-effect translations (`*Vrrr*` vs `*Rrrr*`).

Rather than globally crushing CoT length (which harms coding and competition math), this subset teaches **targeted loop escape**:
- Given a realistic looping/hesitating CoT `prefix` (loss-masked), `learn` trains the model to immediately recognize redundancy, close `</think>`, and emit the clean final answer or `Write` tool call.
- Paired `*-direct` examples reinforce clean first-pass commitment without entering the loop at all.

## Major Groups

- Pre-tool hesitation escape: `toolexit-batch` (100), `toolexit-rpg` (28), `toolexit-cotclean` (6)
- General CoT cycling / rumination / over-verification escape: `fastexit-cycle` (36), `fastexit-hesit` (32), `fastexit-math` (16), `fastexit-rumination` (16), `cotexit` (12)
- Incremental targeted loop antidotes: `writexit-exit` / `writexit-direct` (24, creative-writing re-draft loops), `listexit-exit` / `listexit-direct` (24, Japanese/multilingual list brainstorming stalls), `sfxpick-exit` / `sfxpick-direct` (16, SFX translation oscillation)

## JSONL Schemas

### A. Prefix-Conditioned Exit (`prefix` / `learn`, 278 rows)
```json
{
  "id": "p4zf-exit-cycle-01",
  "group": "fastexit-cycle",
  "effort": "high",
  "lang": "ja",
  "tools": false,
  "turns": [{"role": "user", "content": "..."}],
  "prefix": "...(rendered prompt + looping CoT prefix; loss = 0)...",
  "learn": "Enough checking — commit to the cleanest version now.\n</think>\n\n...(final answer)...<|im_end|>"
}
```

### B. Direct-Exit Pair (`turns`, 58 rows)
```json
{
  "id": "p4zh-writexit-direct-01",
  "group": "writexit-direct",
  "effort": "high",
  "lang": "zh",
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "think": "Short outline -> write once cleanly.", "answer": "..."}
  ]
}
```
