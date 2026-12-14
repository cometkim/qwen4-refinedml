# `capability_anchors/` — Base Capability Preservation & Clean-Answer Anchors

- **File**: `train.jsonl` (`721` rows)
- **Structure**: Single-turn conversations (`2` turns), `tools: false`
- **Effort mix**: `high` (`434`), `off` (`211`), `low` (`76`)

## Intent

Prevents catastrophic forgetting of Qwen4-35B-A3B's core reasoning, coding, STEM, and general assistant capabilities during multilingual LoRA refinement, while reinforcing clean, preamble-free answers in non-Latin languages.

Specifically guards:
1. **Coding, logic, knowledge, formatting, and writing (`general-*`, `anchor-*`)**: ensures HumanEval, GSM8K, MMLU, and competition math stay at or above stock Qwen4 levels.
2. **Clean non-Latin native generation (`ansclean-story`, `ansclean-edge`, `own-ar/ja/th`)**: reinforces natural prose in Arabic, Japanese, Thai, Korean, and Chinese without stray English commentary or cross-script slips.

## Major Groups

- General multilingual capabilities: `general-everyday` (354), `general-coding` (60), `general-explain` (58), `general-writing` (48), `general-plan` (44), `general-longform` (17)
- Explicit capability anchors: `anchor-code` (23), `anchor-knowledge` (18), `anchor-format` (13), `anchor-writing` (13), `anchor-logic` (9)
- Clean-answer & native-script anchors: `ansclean-story` (24), `ansclean-edge` (12), `own-ar` (19), `own-ja` (7), `own-th` (2)

## JSONL Schema

```json
{
  "id": "g4-gen-ko-coding-05",
  "group": "general-coding",
  "effort": "high",
  "tools": false,
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "think": "...", "answer": "..."}
  ]
}
```
