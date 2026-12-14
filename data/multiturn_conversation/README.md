# `multiturn_conversation/` — Multi-Turn Language-Switching Dialogues

- **File**: `train.jsonl` (`242` rows)
- **Structure**: Multi-turn conversations (`4` to `10` turns: `106` × 8-turn, `67` × 6-turn, `41` × 4-turn, `28` × 10-turn), `tools: false`
- **Effort mix**: `high` (`242`)

## Intent

Single-language locking methods often break multi-turn conversations where the user alternates languages mid-thread (e.g., Turn 0 asks in Korean, Turn 1 requests an English summary, Turn 2 translates into Japanese, Turn 3 asks a follow-up in Arabic).

This subset trains Qwen4 to:
1. Follow explicit and implicit per-turn language switches cleanly without Turn-0 language inertia.
2. Keep each assistant turn free of third-language and cross-script leakage across long dialogue histories.
3. Preserve helpful, clean answers across follow-up clarifications (`ansclean-multiturn`, `multi-anchor`).

## Major Groups

- `multi` (202): 4–10 turn cross-lingual switching dialogues across 16 core languages
- `ansclean-multiturn` (20): targeted clean-answer multi-turn follow-ups
- `multi-anchor` (20): long-context conversational anchoring dialogues

## JSONL Schema

```json
{
  "id": "u4-multi-train-ko2en-01",
  "group": "multi",
  "effort": "high",
  "tools": false,
  "turns": [
    {"role": "user", "content": "Turn 0 request..."},
    {"role": "assistant", "think": "...", "answer": "..."},
    {"role": "user", "content": "Turn 1 language-switched follow-up..."},
    {"role": "assistant", "think": "...", "answer": "..."}
  ]
}
```
