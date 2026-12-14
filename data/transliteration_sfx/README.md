# `transliteration_sfx/` — Proper Nouns, Loanwords & 20-Language Onomatopoeia/SFX

- **File**: `train.jsonl` (`938` rows)
- **Structure**: Single-turn conversations (`2` turns), `tools: false`
- **Effort mix**: `high` (`718`), `off` (`175`), `low` (`45`)

## Intent

Fixes systematic phonetic and lexical traps that standard translation corpora rarely cover:
1. **Proper-noun & loanword transliteration traps**: e.g., faithfully choosing established phonetic forms (such as Korean Hangul loanword orthography for fantasy/game/literary/technical names) instead of literal mistransliterations or leaving raw English/Japanese tokens untranslated.
2. **20-language onomatopoeia & sound effects (`trans-soundfx`, `instr-soundfx`, `trans-sfx-*`)**: trains natural target-language sound effects (e.g., `ザアザア`, `SPLASH`, `KNOCK-KNOCK`) instead of raw source-script passthrough or awkward phonetic copying.
3. **Domain terminology**: game UI/lore, technical/graphics/audio/web terms, and literary passages with dense foreign proper nouns.

## Major Groups

- Onomatopoeia & SFX: `trans-soundfx` (220), `instr-soundfx` (61), `trans-sfx-*` (bidirectional pairs)
- Proper nouns & conventions: `instr-names-original` (136), `instr-names-conv` (34), `trans-names-*`
- Game / fiction / technical domains: `trans-technical` (185), `trans-game-lore` (35), `trans-novel-lit` (26), `trans-game` (20), `trans-game-ui` (18)

## JSONL Schema

```json
{
  "id": "tl-sfx-ja2ko-01",
  "group": "trans-sfx-ja2ko",
  "effort": "high",
  "tools": false,
  "part": "sft-translit",
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "think": "...", "answer": "..."}
  ]
}
```
