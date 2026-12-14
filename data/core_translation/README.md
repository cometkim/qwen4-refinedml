# `core_translation/` — 16-Language Bidirectional & Instruction-Bound Translation

- **File**: `train.jsonl` (`1,929` rows)
- **Structure**: Single-turn conversations (`2` turns: `user` -> `assistant`), `tools: false`
- **Effort mix**: `high` (`1,443`), `off` (`313`), `low` (`173`)

## Intent

Addresses Qwen4-35B-A3B's primary multilingual failure mode: when translating between non-English pairs or handling mixed-script inputs, the base model frequently leaks foreign-script tokens, leaves untranslated English phrases in non-Latin targets, adds unsolicited preambles/notes, or collapses mid-CoT due to weak translation priors.

Each row pairs a Qwen4 on-policy draft trajectory with a Gemma-4-31B-IT teacher correction that preserves Qwen4's native reasoning flow while fixing accuracy, register, script cleanliness, and output formatting across the 16 core languages (`en, ko, ja, zh, es, fr, de, pt, it, ru, ar, hi, th, vi, id, tr`).

## Major Groups

- Domain translation: `trans-dialogue` (201), `trans-idiom` (190), `trans-howto` (184), `trans-fiction` (181), `trans-encyclopedia` (180), `trans-news` (177), `trans-ui` (173), `trans-mixedsrc` (171), `trans-multi` (170)
- Long-document fidelity: `ldoc-ldoc` (60)
- Instruction-bound register & style: `instr-speaker-teen`, `instr-speaker-old`, `instr-polite`, `instr-casual`, `instr-keep-english`, `instr-glossary`, `instr-literal`, `instr-free`, `instr-note`, `instr-summarize`

## JSONL Schema

```json
{
  "id": "t4-a-en2ko-rko-dialogue-101",
  "group": "trans-dialogue",
  "effort": "high",
  "tools": false,
  "history": "stock",
  "part": "sft-p4z",
  "turns": [
    {"role": "user", "content": "Translate the following dialogue into natural Korean..."},
    {"role": "assistant", "think": "...", "answer": "..."}
  ]
}
```

- `effort`: controls whether `<think>...</think>` reasoning is active (`high`/`low`) or disabled (`off`, matching non-thinking evaluation recipes).
- `turns[1].think` / `turns[1].answer`: rendered separately by `train_lora.py` so the decoupled script-hinge applies light regularization inside CoT (`0.15/0.0`) and strong regularization inside the final answer (`0.85/1.00`).
