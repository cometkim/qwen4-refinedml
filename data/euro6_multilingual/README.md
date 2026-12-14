# `euro6_multilingual/` — 6 European Languages Expansion (`nl, pl, cs, sv, el, uk`)

- **Shards**: `00_base.jsonl` (`283` rows) + `01_p4zh.jsonl` (`12` rows: `euromt-switch`) = **`295` rows**
- **Structure**: Single-turn (`209` rows, `2` turns) + Multi-turn language switching (`86` rows, `6` turns), `tools: false`
- **Effort mix**: `high` (`237`), `off` (`58`)

## Intent

Extends Qwen4-RefinedML beyond the 16 core languages to **22 total languages** by adding targeted coverage for Dutch (`nl`), Polish (`pl`), Czech (`cs`), Swedish (`sv`), Greek (`el`), and Ukrainian (`uk`).

Specifically addresses:
1. Cross-script leakage into Greek (`el`) and Cyrillic Ukrainian (`uk`) answers, and stray CJK/Russian slips inside Latin-script European languages (`nl, pl, cs, sv`).
2. Bidirectional translation quality between European languages and `en / ko / ja / zh`.
3. **Turn-0 language inertia (`euromt-switch`, 12 rows)**: prevents the model from staying locked in Turn-0's European language when Turn-1 explicitly switches to English, Korean, or Chinese.

## Major Groups

- Multi-turn switching: `multi` (74), `euromt-switch` (12)
- Domain translation: `trans-dialogue`, `trans-howto`, `trans-encyclopedia`, `trans-news`, `trans-idiom`, `trans-fiction`, `trans-mixedsrc`
- Native-language instruction & everyday Q&A: `general-everyday`, `general-coding`, `general-writing`, `instr-*`

## JSONL Schema

```json
{
  "id": "e6-mu-pl2en-01",
  "group": "multi",
  "effort": "high",
  "tools": false,
  "turns": [
    {"role": "user", "content": "...(Turn 0 in Polish)..."},
    {"role": "assistant", "think": "...", "answer": "..."},
    {"role": "user", "content": "...(Turn 1 switching target language)..."},
    {"role": "assistant", "think": "...", "answer": "..."}
  ]
}
```
