---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - cometkim/Qwen4-35B-A3B-RefinedML
base_model_relation: quantized
library_name: gguf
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
  - gguf
  - llama.cpp
  - strata
---

<!--
  INTERMEDIATE CHECKPOINT GGUF MODEL CARD — LOCAL ONLY (DO NOT PUBLISH UNTIL USER APPROVES).
  Current numbers reflect `p4zfh0` & `p4zgh0` (fully evaluated 2-seed intermediate checkpoints as of 2026-12-12).
  Update `[TBD]` file sizes and final winner column once promoted GGUF builds are quantized.
-->

# Qwen4-35B-A3B-RefinedML-GGUF

> **Status:** Intermediate Checkpoint (`p4zfh0` / `p4zgh0`, 2-seed verified; local draft pending final checkpoint selection and quantization).
>
> **Full BF16 `safetensors` (+ `lora/`):** [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML)
>
> **Experiment Dashboard:** [Interactive Progress Report (HF Space)](https://huggingface.co/spaces/cometkim/qwen4-multilingual-report)

**Qwen4-35B-A3B-RefinedML-GGUF** provides pre-merged **GGUF** quantizations of [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML) (`Qwen/Qwen4-35B-A3B` refined for **22 languages**) for local deployment in `llama.cpp`, `Strata`, and other GGUF-compatible engines.

Its primary goal is strengthening **multilingual translation and conversation** across 22 languages — including reasoning stability, large-batch localization, and tool-calling reliability — while preserving base coding, mathematics, and reasoning capabilities. Although this refinement naturally suppresses unintended cross-script leakage without engine loop guards or anti-mixing prompt instructions, it deliberately avoids forced hard-blocking of foreign scripts, since unintended leakage cannot be cleanly separated from natural loanword citations, proper nouns, and intentional quotes.

Because the refinement only modifies active dense, attention, shared-expert, and `lm_head` projections while leaving the **20.5B Layer-1 N-gram PLE table (Shard 2)**, **routed MoE experts**, **vision projector (`mmproj-BF16.gguf`)**, and **Dec 7 (`1207`) MTP drafter** byte-identical to upstream `Qwen4-35B-A3B`, existing users only need to download **Shard 1** to reuse their existing Shard 2, vision, and MTP files.

---

## Available Files `[TBD]`

Curated **2-bit through `BF16`** quantizations split into **`IQn`** (imatrix), **`Qn`** (K-quant / `Q8_0`), and full **`BF16`**, publishing the **latest promoted checkpoint only** (see [`QUANTS.md`](QUANTS.md) and [`checksums.sha256`](checksums.sha256) for exact SHA-256 digests). If you need another quant tier, re-quantize directly from the `BF16` GGUF here or from [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML).

> [!IMPORTANT]
> **N-gram PLE Table Precision & SSD Offloading:** Quantizing Qwen4's 20.5B Layer-1 N-gram PLE table below `Q8_0` noticeably degrades multilingual and rare-token fidelity. Keep the PLE table in **`BF16` or `Q8_0`** and **offload it to NVMe SSD** (e.g., Strata `--ple-gguf` / direct IO) rather than compressing PLE to 2–4 bit to force it into VRAM — SSD offloading keeps decode overhead minimal while preserving full lookup precision.

### `IQn` Quantizations (2-bit – 3-bit, imatrix)

| File | Quantization | Precision | Size | Notes |
|---|---|---|---:|---|
| `[TBD: Qwen4-35B-A3B-RefinedML-IQ2_XS.gguf]` | `IQ2_XS` | 2-bit | `[TBD]` | Compact 2-bit imatrix (~16 GB class) |
| `[TBD: Qwen4-35B-A3B-RefinedML-IQ3_XXS.gguf]` | `IQ3_XXS` | 3-bit | `[TBD]` | Tight 3-bit imatrix (~16–20 GB class) |
| `[TBD: Qwen4-35B-A3B-RefinedML-IQ3_S.gguf]` | `IQ3_S` | 3-bit | `[TBD]` | Balanced 3-bit imatrix (~20–24 GB class) |

### `Qn` & `BF16` Builds (4-bit – `BF16`)

| File | Quantization | Precision | Size | Notes |
|---|---|---|---:|---|
| `[TBD: Qwen4-35B-A3B-RefinedML-Q4_K_M.gguf]` | `Q4_K_M` | 4-bit | `[TBD]` | Recommended general-purpose 4-bit build |
| `[TBD: Qwen4-35B-A3B-RefinedML-Q6_K.gguf]` | `Q6_K` | 6-bit | `[TBD]` | Near-lossless 6-bit K-quant |
| `[TBD: Qwen4-35B-A3B-RefinedML-Q8_0.gguf]` | `Q8_0` | 8-bit | `[TBD]` | Full 8-bit build for high-VRAM / unified-memory hosts |
| `[TBD: Qwen4-35B-A3B-RefinedML-BF16.gguf]` | `BF16` | 16-bit | `[TBD]` | Unquantized BF16 GGUF (reference / custom `llama-quantize` source) |

### Shared Auxiliary Files (Unmodified Upstream)

| File | Role | Notes |
|---|---|---|
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` / `BF16` *(official Shard 2)* | N-gram PLE (`Q8_0` / `BF16`) | Unmodified upstream 20.5B Layer-1 PLE table — **keep at `Q8_0` or `BF16` and offload to SSD** |
| `mmproj-BF16.gguf` *(official)* | Vision (`BF16`) | Unmodified vision projector from `Qwen/Qwen4-35B-A3B` |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` *(official 1207)* | Drafter (`Q8_0`) | Unmodified official Dec 7 MTP drafter (`spec = 3`) |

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

Trained on top of unmodified `Qwen/Qwen4-35B-A3B` using **Teacher-Guided On-Policy Refinement** (on-policy Qwen4 drafts with `google/gemma-4-31b-it` as task author and minimal-edit reviewer, preserving Qwen4's native reasoning structure), a **soft decoupled training-time script-hinge regularizer** (9 script groups + Japanese Simplified-Chinese separation, lighter or zero weight in `<think>` than in answers, with explicit exemptions for quotes, loanword glosses, STEM symbols, code, and control tokens — never a forced inference-time script block), and **synthetic multi-tool batch / transliteration / onomatopoeia trajectories** curated from real failure patterns (`rank = 32`, `alpha = 64`, `19.8M` trainable params).

See [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML) for full methodological details and data provenance.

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

These GGUF builds match the official `Qwen/Qwen4-35B-A3B` tensor layout and are drop-in compatible with the unmodified Shard 2 PLE table (`-00002-of-00002.gguf`), `mmproj-BF16.gguf`, and Dec 7 (`1207`) MTP drafter weights:

- [llama.cpp guide](https://huggingface.co/blog/qwen4#llama.cpp)
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4)
- **Strata Engine** (detailed setup below)

### Using Inside Strata Engine

Because **RefinedML** leaves Shard 2 (20.5B per-layer n-gram PLE table), `mmproj-BF16.gguf`, `expert-profile-40x256.bin`, and the `1207` MTP drafter **byte-identical** to upstream, users who already have official `UD-Q4_K_XL` installed in Strata only need to download **Shard 1** (saving ~11.5 GB of bandwidth).

> **Two important Strata engine behaviors to avoid pitfalls:**
> 1. Strata's setup wizard checks pinned official SHA-256 hashes — **never replace Shard 1 before initial official setup completes**.
> 2. At runtime, Strata reads the prepared `trunk40*.gguf` and `packs/` directory rather than raw Shard 1 — **rebuild them once after placing RefinedML Shard 1**, and do **not** run setup/repair afterward.

#### Option A: Side-by-Side Custom Install (`strata install --gguf-dir`, recommended)

Keeps your stock `Qwen4-35B-A3B` install untouched while registering RefinedML as a separate selectable model:

1. **Finish official `UD-Q4_K_XL` setup once** in Strata so `mmproj-BF16.gguf`, `mtp-rt` (1207), `expert-profile-40x256.bin`, and Shard 2 (`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`) are present under `<DATA_DIR>/models/qwen4-35b-a3b/`.
2. **Create a sibling folder** (e.g., `<DATA_DIR>/models/qwen4-35b-a3b-refinedml/`) containing:
   - RefinedML Shard 1 renamed to `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
   - Symlinks/hard-links (or copies) of official Shard 2 (`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`), `mmproj-BF16.gguf`, `expert-profile-40x256.bin`, and `mtp-rt` from `../qwen4-35b-a3b/`.
3. **Register & launch with Strata CLI:**

```bash
# Install custom side-by-side variant (builds trunk40 + pack automatically)
strata install \
  --family qwen4-35b-a3b \
  --model UD-Q4_K_XL \
  --gguf-dir "<DATA_DIR>/models/qwen4-35b-a3b-refinedml" \
  --custom-label "Qwen4-35B-A3B-RefinedML" \
  --yes --no-start

# Launch with MTP speculative decoding enabled
strata launch \
  --model "Qwen4-35B-A3B-RefinedML" \
  --mtp on \
  --vision gpu \
  --port 8080
```

*(Set `--vision cpu` or `--vision off` if VRAM is tight on a single 24–32 GB GPU.)*

#### Option B: Replacing an Existing Official `UD-Q4_K_XL` Install In-Place

1. **Complete official Strata setup once:** Install official `UD-Q4_K_XL` normally in Strata Desktop or `strata launch`, confirm it starts once, then **stop** the model.
2. **Swap ONLY Shard 1 (keep Shard 2 untouched):** Copy RefinedML Shard 1 into Strata's Qwen4 model folder, replacing `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`:
   - **Windows default:** `%LOCALAPPDATA%\Strata\models\qwen4-35b-a3b\`
   - **Linux default:** `~/.local/share/strata/models/qwen4-35b-a3b/`
   - **macOS default:** `~/Library/Application Support/Strata/models/qwen4-35b-a3b/`
   *(Adjust `<DATA_DIR>` if you configured a custom Strata data directory.)*
3. **Rebuild `trunk40` and `packs/` once (~1–2 min, skips SHA-256 check):** Delete the old `trunk40*.gguf` and `<DATA_DIR>/packs/qwen4-35b-a3b-ud-q4_k_xl/` folder, then run Strata's bundled tools:

```bash
# Linux / macOS (Bash)
<STRATA_PYTHON> <STRATA_CONTROL_DIR>/tools/qwen4_split_gguf.py \
  --gguf "<MODEL_DIR>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --out  "<MODEL_DIR>/trunk40-UD-Q4_K_XL.gguf"

<STRATA_PYTHON> <STRATA_CONTROL_DIR>/tools/iq_pack.py \
  --gguf "<MODEL_DIR>/trunk40-UD-Q4_K_XL.gguf" \
  --out  "<DATA_DIR>/packs/qwen4-35b-a3b-ud-q4_k_xl" \
  --compat-bf16
```

```powershell
# Windows (PowerShell)
& "<STRATA_PYTHON>" "<STRATA_CONTROL_DIR>\tools\qwen4_split_gguf.py" `
  --gguf "<MODEL_DIR>\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" `
  --out  "<MODEL_DIR>\trunk40-UD-Q4_K_XL.gguf"

& "<STRATA_PYTHON>" "<STRATA_CONTROL_DIR>\tools\iq_pack.py" `
  --gguf "<MODEL_DIR>\trunk40-UD-Q4_K_XL.gguf" `
  --out  "<DATA_DIR>\packs\qwen4-35b-a3b-ud-q4_k_xl" `
  --compat-bf16
```

*(If your existing Strata config points to `trunk40.gguf` instead of `trunk40-UD-Q4_K_XL.gguf`, match that exact filename.)*

4. **Start directly (do NOT click Setup / Repair again):** Launch from Strata Desktop or `strata launch` — existing `mtp-rt`, `mmproj-BF16.gguf`, and `expert-profile-40x256.bin` are reused automatically.
   - *Upgrading an older pre-1207 `mtp-rt`?* Download official `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (Dec 7 `1207` weights) and rebuild `<MODEL_DIR>/mtp-rt` with `<STRATA_CONTROL_DIR>/tools/qwen4_mtp_rt.py --experts native`.

### API Example (OpenAI-Compatible)

Example below demonstrates a cross-lingual localization task (**English instruction + Japanese source text → Korean output** while preserving inline control codes):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")

# Cross-lingual context: English instruction, Japanese source, Korean target
resp = client.chat.completions.create(
    model="qwen4-35b-a3b-refinedml",
    messages=[
        {
            "role": "user",
            "content": "Translate the following game dialogue into natural Korean while keeping all control codes unchanged:\n\\SE[Slash]\\C[2]クリスタル・サーガ\\C[0]の物語が今、始まる！",
        }
    ],
)
print(resp.choices[0].message.content)
```

### Full BF16 `safetensors` & Standalone LoRA

For full-precision `safetensors` weights (`vLLM` / `SGLang` / `transformers`) and the standalone `~79 MB` PEFT LoRA (`lora/`), see [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML).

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
- **Full BF16 Model & LoRA Source:** [`cometkim/Qwen4-35B-A3B-RefinedML`](https://huggingface.co/cometkim/Qwen4-35B-A3B-RefinedML).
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
