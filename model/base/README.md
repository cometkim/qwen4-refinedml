---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
  - ko
  - ja
  - zh
  - es
  - fr
  - de
  - pt
  - it
  - ru
  - ar
  - hi
  - th
  - vi
  - id
  - tr
  - nl
  - pl
  - cs
  - sv
  - el
  - uk
tags:
  - qwen4
  - qwen4-35b-a3b
  - qwen4-moe
  - multilingual
  - translation
  - localization
  - lora
---

<!--
  INTERMEDIATE CHECKPOINT MODEL CARD — LOCAL ONLY (DO NOT PUBLISH UNTIL USER APPROVES).
  Current numbers reflect `p4zfh0` & `p4zgh0` (fully evaluated 2-seed intermediate checkpoints as of 2026-12-12).
  Update final winner column once same-basin soup (`p4zf <-> p4zg`) and `01_p4zh` incremental refinement finish.
-->

# Qwen4-35B-A3B-RefinedML

> **Status:** Intermediate Checkpoint (`p4zfh0` / `p4zgh0`, 2-seed verified; local draft pending final checkpoint selection).
>
> **Merged GGUF Builds:** [`cometkim/Qwen4-35B-A3B-RefinedML-GGUF`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML-GGUF)
>
> **Experiment Dashboard:** [Interactive Progress Report (HF Space)](https://huggingface.co/spaces/cometkim/qwen4-multilingual-report)

**Qwen4-35B-A3B-RefinedML** is a full merged **BF16 `safetensors`** release of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) refined for **22 languages** — ready to serve directly in `vLLM`, `SGLang`, and `transformers` without adapter flags (a standalone `~79 MB` PEFT LoRA adapter is also included under `lora/`).

Its primary goal is strengthening **multilingual translation and conversation** across 22 languages — including reasoning stability, large-batch localization, and tool-calling reliability — while preserving base coding, mathematics, and reasoning capabilities. Although this refinement naturally suppresses unintended cross-script leakage without engine loop guards or anti-mixing prompt instructions, it deliberately avoids forced hard-blocking of foreign scripts, since unintended leakage cannot be cleanly separated from natural loanword citations, proper nouns, and intentional quotes.

The model is trained on top of the unmodified `Qwen/Qwen4-35B-A3B` base checkpoint (no pre-applied abliteration), using **Teacher-Guided On-Policy Refinement** (student-drafted minimal-edit supervision reviewed by [`google/gemma-4-31b-it`](https://huggingface.co/google/gemma-4-31b-it)) combined with a **decoupled script-ban logit hinge loss**. This preserves Qwen4's native phrasing and reasoning structure instead of overwriting it with teacher outputs.

---

## Background & Motivation

`Qwen4-35B-A3B` demonstrates strong baseline reasoning and coding performance, yet remains notably fragile in multilingual settings. When exposed to non-English user prompts or multilingual workflows such as software and content localization, its reasoning chain degrades quickly.

Inspecting collapsed Chain-of-Thought (CoT) traces repeatedly reveals two coupled failure patterns:
1. **Wasted reasoning over translation mechanics:** Lacking grounded translation and localization conventions, the model burns thousands of tokens second-guessing terminology, transliteration, formatting, or register until reasoning collapses into repetition.
2. **Self-triggered cross-script spirals:** Stray foreign-script tokens leaking mid-generation often trigger confusion and repetitive self-correction loops inside subsequent reasoning steps.

Rather than replacing Qwen4's reasoning habits with another model's voice, **Qwen4-35B-A3B-RefinedML** keeps Qwen4's native thought process intact and strengthens its translation and multilingual execution directly on top of its own drafts.

### Design Stance on Cross-Script Leakage

This checkpoint's primary goal is improving **multilingual translation and conversational fluency**, not enforcing a rigid script lock. Strengthening target-language competence naturally curbs unintended script leakage and the repetition spirals it triggers. However, because true cross-script errors are inherently difficult to separate cleanly from legitimate foreign loanword citations, proper nouns, technical terms, and intentional quotations, RefinedML avoids forced blocking mechanisms (such as inference-time logit masks or blanket script bans) and preserves natural multilingual references where appropriate.

### Comparison with Other Approaches

| Approach | Trade-off / Limitation |
|---|---|
| **`presence_penalty`** | Penalizing repeated tokens indiscriminately degrades reasoning quality, coding accuracy, and structured outputs where repeating identifiers or terms is required. |
| **Engine guards (logit masks / loop recovery)** | Hard rules struggle with genuine multilingual contexts (translation pairs, inline code, intentional quotes, multi-turn language switches) where multiple scripts must coexist cleanly. |
| **Static weight / output-head editing** | Suppressing foreign-script rows directly in `lm_head` without adapting upstream representations leaves the model prone to reasoning repetition loops and does not improve translation mechanics. |
| **RefinedML (this model)** | Requires training compute and curated data per target language; improvements are bounded to the 22 covered languages, and unseen languages or new edge cases require another fine-tuning pass rather than an inference-time switch. |

---

## Summary of Changes

Measured on identical 4-bit GGUF builds against stock `Qwen4-35B-A3B` (`seed 0`, clean v2 scorer, thinking on unless noted, engine loop guards off; `p4zfh0` = fluency-leading, `p4zgh0` = purity/stability-leading on the same 4,846-sample dataset):

- **Script & language mixing (22 languages):**
  - Core 16-language held-out single-turn other-script rate: `86/1,031 (8.3%)` → `3/1,031 (0.3%)` (`p4zfh0`, `s1: 2`) / `2/1,031 (0.2%)` (`p4zgh0`).
  - Non-Latin translation other-script rate: `18/63` → `0/63`; code and math answers: `14/599` → `0/599`.
  - Third-language intrusion: `30/1,031` → `2–3/1,031`; wrong target language: `22/1,031` → `1–2/1,031`.
  - Unwanted English words left in non-Latin translations: `9.87` → `0.40–0.43` per answer.
  - Additional 6 European languages (`nl, pl, cs, sv, el, uk`, 162 tasks): `22/138 (15.9%)` → `1/138 (0.7%)`, translation chrF `41.3` → `66.6` (`p4zgh0`).
- **Reasoning length & repetition loops:**
  - Single-turn 20×+ repetition loops: `0/1,031`; hard loops/cuts across all 1,106 tasks: `5/1,106` → `2/1,106 (0.2%)` (`p4zgh0`, `0` in prose/translation/batch/multi-turn) · `3/1,106` (`p4zfh0`, `s1: 2/1,106`).
  - Reasoning token length (median / p90): `315 / 2,168` → `107 / 1,013` (`p4zfh0`) · `109 / 1,044` (`p4zgh0`).
- **Translation, style & instruction following:**
  - Teacher-independent MetricX-24 QE (MQM scale, lower is better): translation `0.357` → `0.130` (`p4zgh0`, `s1: 0.129`) / `0.132` (`p4zfh0`, `s1: 0.125`), instruction-bound `0.236` → `0.147–0.154`, long-document `0.313` → `0.263` (`p4zfh0`) / `0.277` (`p4zgh0-s1`).
  - Translation chrF (238 tasks): `33.2` → `68.5–68.6`; everyday language naturalness judge (`/5.0`): `3.98` → `4.78–4.80`.
  - Prose review (300 answers): script/language faults `141 (47%)` → `38 (13%)` (`p4zgh0`, `s1: 42`); faults per answer `4.63` → `2.18` (`p4zfh0`, `s1: 2.36`); unnecessary preamble/formatting faults `145` → `30–38`.
  - No-think external translation suites: Sandglass `0.371` → `0.523` (`p4zgh0`), MEME `0.723` → `0.738`, InstTrans IF `0.752` → `0.780–0.787`.
- **Large-batch localization & tool calling:**
  - Held-out JSON batches (48 files): `48/48` valid parse (`p4zgh0`), `0` placeholders/tags lost (`s0` & `s1`).
  - 5-tool agentic batch stress (24 tasks, 50–95 items each): `24/24` Write calls and `24/24` full pass (`p4zgh0`), `0` malformed tool calls, `0` hesitation loops, median reasoning `128` tokens.
  - RPG-style structured batch stress (`[{i,s,p}]→[{i,ko}]` with control codes and inline formulas): `98.5%–100.0%` control-code preservation, `0` mixing, `0` malformed tool calls, `0` hesitation loops.
- **Base capability retention:**
  - HumanEval pass@1: `157/164` → `159/164` (`p4zfh0` & `p4zgh0`).
  - Competition Math (12 languages): `295/343` → `300–302/343` (`p4zgh0-s1: 305`) · Logic: `49/51` · GSM8K: `39/40` → `40/40` (`p4zfh0`) / `38/40` (`p4zgh0`) · MMLU (300): `219` → `236–237` (`247` with 2nd ask on `p4zgh0`).

---

## Covered Languages (22)

- **Core 16 (bidirectional `en ↔ X` and cross-lingual pairs):** `en, ko, ja, zh, es, fr, de, pt, it, ru, ar, hi, th, vi, id, tr`
- **Additional 6 European languages (including bidirectional pairs with `en, ko, ja, zh`):** `nl, pl, cs, sv, el, uk`

---

## Method

### 1. Teacher-Guided On-Policy Refinement

Instead of distilling raw teacher completions or running policy-gradient RL, every training item starts from an on-policy draft produced by Qwen4 itself, preserving Qwen4's native output and reasoning structure. [`google/gemma-4-31b-it`](https://huggingface.co/google/gemma-4-31b-it) — chosen for its consistently well-regarded multilingual fluency among non-English speakers and fully open Apache-2.0 weights — serves strictly as task author and minimal-edit reviewer, correcting only script/language leaks, lexical choice, register, transliteration, onomatopoeia, and formatting while leaving acceptable Qwen4 spans intact.

- **No anti-mixing prompt hints:** Training prompts omit instructions such as *"do not mix other scripts"* so clean output holds under ordinary prompts.
- **Decision-token focus weighting:** Spans edited by the reviewer receive higher cross-entropy weights (`1.5×–3.0×`), while unedited spans remain at `1.0×`.

### 2. Decoupled Script-Ban & English-Leak Logit Hinge Loss

An auxiliary, soft margin-bounded hinge regularizer (margin `ε = 3e-4`, active only during training — never as a hard inference mask) gently discourages unintended foreign-script probability mass while respecting natural citations:
- **9 script groups:** Latin, Han, Kana/Japanese, Hangul, Cyrillic, Arabic, Thai, Devanagari, and Greek (2+-letter Greek word tokens only, leaving single-letter symbols such as `μ`, `α`, `π` untouched).
- **Japanese Simplified-Chinese separation:** Adds `21,215` Simplified-Chinese-only (non-JIS) tokens and Bopomofo to the Japanese training hinge while leaving valid Japanese Kanji and Chinese (`han`) untouched.
- **Decoupled reasoning vs. answer weights:** Much lighter or zero hinge weight inside `<think>` reasoning than in final answers preserves natural reasoning flow and output entropy while reducing repetition loops.
- **Exemptions:** Intentional quotes, loanword glosses, inline code, URLs, short foreign citations, and model control/tool tokens (`<think>`, `</think>`, `<tool_call>`, `Write`, `Edit`, etc.) are explicitly exempted rather than forcibly blocked.

### 3. Data Provenance & LoRA Architecture

- **Data provenance:** Failure cases and edge-case patterns (script/language mixing, reasoning loops, pre-tool hesitation, batch structure, transliteration, and onomatopoeia) are directly collected and curated by the author (and may be expanded in future iterations). All corresponding training samples are synthetically generated from these curated patterns through student drafting and minimal-edit teacher review (no proprietary or copyrighted source text is copied verbatim), alongside permissive public prose excerpts (e.g., Wikipedia) for long-document translation.
- **Synthetic batch & tool-calling trajectories:** 5-tool (`Read/Write/Edit/Bash/Glob`) workflows over JSON, TSV, and game-localization batches with control codes, plus loop-exit trajectories for pre-tool hesitation and reasoning spirals.
- **Contextual transliteration & 20-language onomatopoeia:** Full sentences and dialogues rather than isolated word lists.
- **LoRA configuration:** `rank = 32`, `alpha = 64`, `19,808,256` trainable parameters (`0.70%` of the active text backbone). The 20.5B Layer-1 N-gram PLE table, routed MoE experts, vision encoder, and MTP drafter remain frozen, maintaining drop-in compatibility with official `Qwen/Qwen4-35B-A3B` 1207 MTP weights and downstream GGUF quantization.

---

## Evaluation Results

All local runs use the same 4-bit GGUF build (`seed 0`, clean v2 scorer, thinking on unless stated, no engine loop guards). Both intermediate candidates (`p4zfh0` and `p4zgh0`) were trained on the same 4,846-sample dataset and verified across two independent seeds (`s0` and `s1`).

### Core Held-Out Suite (1,106 Tasks, 16 Languages)

| Metric | Stock Base | `p4zfh0` (`s1`) | `p4zgh0` (`s1`) |
|---|---:|---:|---:|
| **G1** Single-turn other-script (`/1,031`) | `86 (8.3%)` | `3 (0.3%)` (`2`) | `2 (0.2%)` (`5`) |
| └ Non-Latin translations (`/63`) | `18` | `0` (`0`) | `0` (`1`) |
| └ Code & Math answers (`/599`) | `14` | `0` (`0`) | `0` (`0`) |
| └ Third-language / Wrong target (`/1,031`) | `30 / 22` | `2 / 1` (`4 / 4`) | `3 / 2` (`1 / 2`) |
| └ Residual English words in non-Latin trans | `9.87 / ans` | `0.40 / ans` (`0.41`) | `0.43 / ans` (`0.68`) |
| └ Prose review (300): script/lang · faults/ans | `141 (47%) · 4.63` | `47 (16%) · 2.18` (`47 · 2.36`) | `38 (13%) · 2.47` (`42 · 2.38`) |
| **G2** Hard loops/cuts (`/1,106`) · 20×+ rep (`/1,031`) | `5 · 0` | `3 · 0` (`2 · 2`) | `2 · 0` (`5 · 2`) |
| └ Reasoning tokens (median / p90) | `315 / 2,168` | `107 / 1,013` (`105 / 1,100`) | `109 / 1,044` (`104 / 1,113`) |
| **G3** MetricX-24 QE trans / instr / ldoc (↓) | `0.357 / 0.236 / 0.313` | `0.132 / 0.147 / 0.263` (`0.125 / 0.144 / 0.305`) | `0.130 / 0.154 / 0.312` (`0.129 / 0.144 / 0.277`) |
| └ Translation chrF (238) · Everyday lang (`/5`) | `33.2 · 3.98` | `68.5 · 4.78` (`69.6 · 4.84`) | `68.6 · 4.80` (`68.9 · 4.80`) |
| **G4** Large batch parse (`/48`) · placeholders lost | `47 · 1` | `47 · 1` (`48 · 1`) | `48 · 0` (`48 · 0`) |
| **G6** Multi-turn other-script / wrong target (`/294`) | `34 / 5` | `5 / 7` (`4 / 5`) | `6 / 9` (`5 / 10`) |
| └ Multi-turn looping conversations (`/75`) | `6` | `3` (`0`) | `0` (`0`) |
| **G7** HumanEval pass@1 (`/164`) | `157` | `159` | `159` |
| └ Competition Math (`/343`) · Logic (`/51`) · GSM8K (`/40`) | `295 · 49 · 39` | `302 · 48 · 40` | `300 (s1 305) · 49 · 38` |
| └ MMLU (`/300`, letter only) | `219` | `236` | `237` (`247` 2nd ask) |
| └ MEME · InstTrans IF · Sandglass (think off) | `0.723 · 0.752 · 0.371` | `0.732 · 0.787 · 0.511` | `0.738 · 0.780 · 0.523` |

### Additional Suites (6 European Languages, Tool Calling, Batch Stress)

| Suite | Metric | Stock Base | `p4zfh0` | `p4zgh0` |
|---|---|---:|---:|---:|
| **European 6 (`nl, pl, cs, sv, el, uk`, 162)** | Other-script / Loops / `mt_lost` / Trans chrF | `22/138 / 6 / 1/72 / 41.3` | `1/138 / 2 / 5/72 / 66.3` | `1/138 / 1 / 3/72 / 66.6` |
| **Toolbatch (24 × 50–95 items)** | Write / Full OK / Malformed / Mixing / Med CoT | `23/24 / 22/24 / 0 / 6 / 371` | `23/24 / 23/24 / 0 / 1 / 90` | `24/24 / 24/24 / 0 / 1 / 128` |
| **Translit & 20-Lang SFX (48 × 214 terms)** | Term Acc / Traps / Mixing / Loops | `88.3% / 2 / 10 / 0` | `80.4% / 4 / 1 / 0` | `77.6% / 6 / 0 / 0` |
| **RPG-Maker Batch (12 × 270 items)** | Pay OK / Ctrl-code OK / Mixing / Malformed | `9/12 / 99.5% / 6 / 0` | `8/12 / 100.0% / 0 / 0` | `9/12 / 98.5% / 0 / 0` |
| **CoT-Collapse Stress (6)** | Med/Max CoT / Loops / Output mixing / TSV | `1133/2549 / 0 / 3/6 / 2/2` | `380/1237 / 0 / 3/6 / 1/2` | `99/924 / 0 / 1/6 / 1/2` |

### External Japanese Evaluation (`pfgen-bench` & 300-Prompt JA Mixing Dev, thinking off)

| Model | `pfgen-bench` (50×30) | Fluency | Truth | Helpful | JA Dev 300 `[pp=1.5]` `oth / zh_simp / ja+en` | JA Dev 300 `[pp=0.0]` `oth / zh_simp / ja+en` |
|---|---:|---:|---:|---:|---|---|
| `Qwen4-35B-A3B` (stock) | `0.7223 ± 0.0189` | `0.7685` | `0.8341` | `0.5641` | `144 (48.0%) / 139 / 74` | `124 (41.3%) / 120 / 66` |
| `p4zeh0` (earlier round) | `0.7351 ± 0.0190` | `0.7794` | `0.8819` | `0.5441` | `18 (6.0%) / 14 / 11` | `8 (2.7%) / 7 / 8` |
| `p4zfh0` | `0.7316 ± 0.0200` | `0.7732` | `0.8816` | `0.5401` | `17 (5.7%) / 15 / 7` | `14 (4.7%) / 12 / 4` |
| `p4zgh0` | `0.7114 ± 0.0196` | `0.7605` | `0.8758` | `0.4981` | `13 (4.3%) / 11 / 7` | `7 (2.3%) / 6 / 2` |

---

## Usage

### Serving

This release is architecture-identical to `Qwen/Qwen4-35B-A3B` and follows the official Qwen4 serving guides (simply substitute `cometkim/Qwen4-35B-A3B-RefinedML` as the model ID):

- [vLLM](https://vllm.ai/): [Qwen4-35B-A3B Recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
- [SGLang](https://www.sglang.io/): [Qwen4-35B-A3B Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
- [TokenSpeed](https://lightseek.org/tokenspeed/): [Qwen4-35B-A3B Recipe](https://lightseek.org/tokenspeed/recipes/models#qwen4-35b-a3b)

### API Example (OpenAI-Compatible)

Example below demonstrates a cross-lingual localization task (**English instruction + Japanese source text → Korean output** while preserving inline control codes):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

# Cross-lingual context: English instruction, Japanese source, Korean target
resp = client.chat.completions.create(
    model="cometkim/Qwen4-35B-A3B-RefinedML",
    messages=[
        {
            "role": "user",
            "content": "Translate the following game dialogue into natural Korean while keeping all control codes unchanged:\n\\SE[Slash]\\C[2]クリスタル・サーガ\\C[0]の物語が今、始まる！",
        }
    ],
)
print(resp.choices[0].message.content)
```

### Standalone PEFT LoRA (`lora/`)

This repository also ships the standalone `~79 MB` PEFT LoRA weights (`adapter_model.safetensors`, `adapter_config.json`) in the `lora/` subfolder for downstream merging or custom pipelines. Note that because the adapter includes `lm_head`, engines that skip `lm_head` during dynamic LoRA loading should prefer the pre-merged root weights.

### GGUF Builds

For local quantized builds, see [`cometkim/Qwen4-35B-A3B-RefinedML-GGUF`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML-GGUF).

---

## Limitations

- **Language Scope:** Trained and evaluated on the 22 languages listed above; languages outside this set were not audited.
- **Not a Hard Script Lock:** Because RefinedML deliberately avoids forced blocking so natural loanword citations, proper nouns, and foreign quotes remain intact, occasional unintended cross-script tokens can still appear in ambiguous contexts (far less often than in the base model, but not guaranteed zero).
- **Niche Loanwords:** Rare or newly coined proper nouns may still benefit from a brief user glossary.
- **Quantized Evaluation:** Current held-out metrics were measured on 4-bit GGUF builds across two seeds (`seed 0` and `seed 1`). Full `BF16` / `Q8_0` parity check will accompany the final promoted release.
- **Safety / Alignment:** Inherits the unmodified base alignment of `Qwen/Qwen4-35B-A3B`. Bring your own abliteration recipe.

## Community Feedback

Requests for additional languages or reports of failing multilingual / localization scenarios for future training rounds are welcome in the [Qwen4-35B-A3B-RefinedML discussion](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML/discussions).

---

## License & Acknowledgments

- **License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) (consistent with both `Qwen/Qwen4-35B-A3B` and `google/gemma-4-31b-it`).
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen Team).
- **Teacher Reviewer:** [`google/gemma-4-31b-it`](https://huggingface.co/google/gemma-4-31b-it) (Google DeepMind).
- **Evaluation Benchmarks Used:** `google/metricx-24-hybrid-large-v2p6` (MetricX-24 QE), `Index-Translate-bench` (MEME, InstTrans, Sandglass), `pfnet-research/pfgen-bench`, and the Japanese character-mixing dev set & `charmix.py` scorer (`skill-bridge/qwen4-ja-clean`).

---

## Citation

```bibtex
@misc{qwen4-35b-a3b-refinedml,
  title  = {Qwen4-35B-A3B-RefinedML: Multilingual Refinement via Student-Drafted Minimal-Edit Correction and Decoupled Script-Ban Hinge Loss},
  author = {Hyeseong Kim},
  year   = {2026},
  url    = {https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML}
}
```
