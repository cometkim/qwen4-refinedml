# Experiment Log — Qwen4-35B-A3B-RefinedML

> **Document Role:** Permanent, version-controlled record of all experimental phases, quantitative results, failure post-mortems, mechanistic discoveries, lessons learned, and future research directions for **Qwen4-35B-A3B-RefinedML**.
>
> For actionable next-session commands and local operational state, see local `HANDOFF.md` (gitignored). For pipeline usage, see [`README.md`](README.md).

---

## 1. Project Thesis & Evolution Timeline

**Goal:** Substantially improve multilingual translation, localization, and conversational quality on unmodified [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) across **22 languages** via **Teacher-Guided On-Policy Refinement** (`google/gemma-4-31b-it` minimal-edit review + Stock `Qwen4` reference anchoring), while preserving base coding, mathematics, reasoning, and long-horizon agentic tool use — **without** inference-time logit blocking or aggressive sampling penalties.

| Phase | Checkpoints / Runs | Core Hypothesis & Design | Key Outcome | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | `stock` (`Qwen4-35B-A3B`) | Baseline characterization across 13+ suites & agentic tasks | Strong coding/math/agentic planning (`HumanEval 157`, `agentic medR 85`), fragile multilingual fluency (`8.3%` script mixing, `MetricX 0.357`, `ja-clean 144/300`) | Baseline |
| **Phase 1** | `p4v → p4ze / p4zf / p4zg` (vs. external `v21gl0`) | Cumulative rsLoRA (`r=32`) + decoupled CoT/Answer script-ban logit hinge (`ε=3e-4`, 21,215 non-JIS Simplified-ZH tokens separated for JA) | Slashed script mixing `8.3% → 0.2%–0.3%` (`67.7×` logit-mass drop), `MetricX 0.357 → 0.130`, `HumanEval 157 → 159–161`; exposed CoT-entropy shrinkage and tool-call path fragility | Superseded |
| **Phase 2** | `r1a` (Stage 1 KL-SFT) → `r1b` (Stage 2 Dual-Judge DPO) | Clean start from `stock`; freeze `lm_head` & `linear_attn`; `r=16` rsLoRA (`5.9M` params / `0.21%`) + selective forward-KL (`0.10`) + `<tool_call>`/code-fence hinge exemption + 3-signal on-policy DPO | **Unanimous benchmark wins** for `r1b0` (`pfgen 0.7411` #1, `ja-clean` ZH `1.7%` #1, `Toolbatch 24/24`, `MMLU 242/244`, `Batch 48 chrF 70.2`); **HELD** after real-world **70K-context Q8 field audit** uncovered 4 fatal agentic defects | **HOLD** |
| **Phase 3** | Mechanistic BF16 Probes (`stock` & `r1b0`, 11K) | Exact 1-backward-pass causal attribution + causal interventions across all 5 Qwen4 components + QSA Indexer + EMNLP 2026 Eq. 4 (`k=16 + token_alpha`) | Proved **~75% of long-context loop drive lives in Gated DeltaNet readout (`linear_attn.out_proj`, 32–43%) + MoE Router lock-in (`mlp.gate`, steering 38% routed experts, `-31%` `uniq160`)**, both 100% frozen in `r1` | Complete |
| **Phase 4** | `r2` Clean Redesign (Infra & 70K Gate Ready) | Clean data surgery (`410` legacy CoT-truncation rows dropped), unlock late `linear_attn.out_proj` (`L16..L39`) + `self_attn.q_proj` + gentle `mlp.gate` Router LoRA (`r=4, lr_mult=0.25, L12..L39`), `kl_anchor=0.15`, **Two-Tier `32K + 70K` multilingual gates** | All code, tests (`22 passed`), configs (`ALREADY OPTIMAL` 5.61h HEFT DAG), 7th val split, and calibrated `67.4K–70.0K` BPE stress suites built & verified | **Ready to Execute** |

---

## 2. Quantitative Benchmark Record (Clean v2 Scorer, `UD-Q4_K_XL`)

### 2.1 Core Held-Out Suite (1,106 Tasks, 16 Languages) & Pre-Deploy Gate

| Metric | `stock` | `v21gl0` (ext) | `p4zeh0` | `p4zfh0` | `p4zgh0` | `r1a0` (S1) | `r1b0` (S2 · HOLD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gate** `agentic` (orig 24) · `medR` | `19/24` · `85` | `17/24` (`long 0/3`) · `19` | `18/24` (`pBad 2`) · `76` | `19/24` (`cotLp 2`) · `45` | — | **`21/24`** · `22` | `19/24` · **`4` (CoT collapse)** |
| **G1** Single-turn other-script (`/1,031`) | `86 (8.3%)` | `7 (0.7%)` | `5 (0.5%)` | `3 (0.3%)` | **`2 (0.2%)`** | `13 (1.3%)` | **`8 (0.8%)`** |
| └ Non-Latin trans (`/63`) · Code/Math (`/599`) | `18 · 14` | `3 · 0` | `2 · 0` | **`0 · 0`** | **`0 · 0`** | `4 · 1` | `3 ·` **`0`** |
| └ Third-lang / Wrong-target (`/1,031`) | `30 / 22` | `17 / 9` | `3 / 2` | **`2 / 1`** | `3 / 2` | `9 / 9` | `7 / 7` |
| └ Residual EN words (non-Latin trans) | `9.87` | `1.59` | `0.52` | **`0.40`** | `0.43` | `1.70` | **`0.65`** (-62% vs `r1a0`) |
| └ Teacher's Eye 300: `scr/lang` · `any` · `flt/ans` | `141 · 278 · 4.63` | `72 · 263 · 2.95` | `50 · 210 · 2.29` | `47 · 210 ·` **`2.18`** | **`38 · 209`** `· 2.47` | `56 · 225 · 2.87` | **`50 · 228 · 2.57`** |
| **G2** Hard loops/cuts (`/1,106`) · 20×+ rep | `5 · 0` | `12 · 1` | `3 · 1` | `3 · 0` | **`2 · 0`** | **`2 · 0`** | `6 ·` **`0`** |
| └ Every loop (`/1,106`) · Reasoning med/p90 | `18 · 315/2168` | `19 · 89/733` | **`9`** `· 112/1172` | `15 · 107/1013` | `11 · 109/1044` | `16 · 174/1415` | **`9` (tied #1)** `· 141/1194` |
| **G3** MetricX-24 trans / instr / ldoc (↓) | `.357/.236/.313` | `.220/.172/.326` | `.131/.146/.309` | `.132/.147/`**`.263`** | **`.130`**`/.154/.312` | `.170/.167/.312` | **`.151/.152/.309`** |
| └ Trans chrF (238) · Instr chrF (26) | `33.2 · 52.4` | `52.7 · 62.2` | `68.7 · 67.1` | `68.5 · 67.1` | `68.6 · 65.5` | `62.1 · 62.1` | **`66.0 · 65.1`** |
| └ Judge everyday `cont/lang` (`/5.0`) | `4.59 / 3.98` | `4.65 / 4.76` | `4.82 / 4.76` | `4.58 / 4.78` | `4.65 / 4.80` | `4.85 / 4.82` | `4.80 /` **`4.91 (#1)`** |
| **G4** Batch 48 parse · Write (`/18`) · chrF | `47 · 16 · 69.1` | `48 · 18 · 68.7` | `48 · 16 · 69.6` | `47 · 16 · 67.9` | `48 · 16 · 68.9` | `48 · 15 · 69.7` | **`48 · 17 · 70.2 (#1)`** |
| **G6** Multi-turn (`/294`) other-script · loops | `34 · 6` | `10 · 4` | `7 · 1` | `5 · 3` | `6 ·` **`0`** | `9 · 3` | **`3 (#1)`** `· 2` |
| **G7** HumanEval (`/164`) · CompMath (`/343`) | `157 · 295` | `150 · 287` | **`161`** `· 304` | `159 · 302` | `159 · 300` | `158 ·` **`304`** | `157 · 295` (`= stock`) |
| └ MMLU (`/300`, 1st/2nd) | `219` | `243` | `234` | `236` | `237` | `235/238` | **`242/244 (#1)`** |

### 2.2 Extra Stress Suites, External Japanese Benchmarks & Non-Thinking Translation

| Suite | `stock` | `v21gl0` | `p4zeh0` | `p4zfh0` | `p4zgh0` | `r1a0` | `r1b0` (HOLD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Euro6 (162)** `1t_oth / lost / tr_chrf` | `22 / 4 / 41.3` | `1 / 1 / 57.3` | `1 / 0 / 66.4` | `1 / 0 / 66.3` | `1 / 0 /` **`66.6`** | `2 / 3 / 62.6` | **`1 / 0`** `/ 65.2` |
| **Toolbatch (24)** `write / ok / malf / oth / med_r` | `23/22/0/6/371` | `23/23/1/1/27` | `24/24/0/0/654` | `23/23/0/1/90` | `24/24/0/1/128` | `24/22/0/0/137` | **`24/24/0/0/74 (PERFECT)`** |
| **Translit & SFX (48)** `acc / raw / oth` | `88.3% / 14 / 10` | `79.9% / 9 / 1` | `79.4% / 2 / 0` | `80.4% / 2 / 1` | `77.6% / 6 / 0` | **`85.0% (#1 FT)`** `/ 5 / 1` | `83.2% / 2 /` **`0`** |
| **RPG-Batch (12)** `pay_ok / ctrl / oth` | `9/12 / 99.5% / 6` | `9/12 / 98.5% / 0` | `8/12 / 97.5% / 0` | `8/12 / 100% / 0` | `9/12 / 98.5% / 0` | **`12/12`** `/ 92.2% / 0` | `9/12 /` **`100.0% / 0`** |
| **`pfgen-bench` (50×30)** score (`flu/tru/hlp`) | `0.7223` | — | `0.7351` | `0.7316` | `0.7114` | `0.7339` | **`0.7411 (.790/.888/.545) #1`** |
| **`ja-clean 300`** `pp15 oth(zh) / pp0 oth(zh)` | `144(139) / 124(120)` | — | `18(14) / 8(7)` | `17(15) / 14(12)` | **`13`**`(11) /` **`7`**`(6)` | `14(12) / 12(10)` | **`13(8=2.7%) / 9(5=1.7% #1)`** |
| **Index-Translate (`-nd`)** `Sandglass / MEME / InstTrans` | `.371 / .723 / .752` | — | — | `.523* / .738 / .787` | **`.523 / .738 / .780`** | *(wired in `r2` DAG)* | *(wired in `r2` DAG)* |

*Paired McNemar (`r1a0` → `r1b0`, 1,106 core tasks): other-script `21 → 11` (`p=0.064`), every loop `16 → 9` (`p=0.189`).*

---

## 3. Mechanistic 5-Component Loop Diagnosis & Test-Time `k=16 + Eq. 4` Audit

Before designing `r2`, we performed exact single-backward-pass causal attribution ($\partial \Delta \text{logit}/\partial s_i$) and zero-approximation causal interventions across all 5 architectural components of `Qwen4-35B-A3B` (BF16, 11K clean-room loop + katakana-path + needle probes, on both `stock` and `r1b0`):

- **Qwen4-35B-A3B Exact Layer Layout (40 layers):**
  - 30 `linear_attention` layers (Gated DeltaNet: `32` V-heads × `128`, `linear_attn.out_proj` → GGUF `blk.N.ssm_out.weight` `Q8_0` with `16×2` V-head column permutation).
  - 10 `indexed_attention` layers (every 4th layer `3, 7, ..., 39`: `16` Q-heads × `256`, `self_attn.q_proj` outputs **both** `query_states` and the `sigmoid` output gate; paired with `Qwen4MoeTextQSAIndexer`, `indexer_budget = 2048`).
  - 40 MoE blocks: `Qwen4MoeTextTopKRouter` (`mlp.gate`, custom `nn.Parameter(256, 2048)` → GGUF `ffn_gate_inp.weight` **lossless `F32`**), `256` Routed Experts (`top_k = 8`), plus `1` Shared Expert.

| Component (Count) | +Loop Drive Share (`stock` / `r1b0`) | Corr `r(loop, ctrl)` | Top-2% Share | Causal Intervention Result |
| :--- | ---: | ---: | ---: | :--- |
| **Gated DeltaNet (`linear_attn.out_proj`, 960)** | **32–37% / 36–43%** | **`-0.111 / -0.118`** (anti-correlated!) | 26.4% / 25.4% | **#1 lever:** Scaling just `16/960` (`1.67%`) late heads (`L17/L33/L37/L38`) to `0.3×` drops final-answer loop **`67.5% → 6.0%`** (`stock`) and **`51.1% → 21.5%`** (`r1b0`) with immediate `<\|im_end\|>` exit, while **boosting** 11K katakana path (`+3.62 / +3.31`) & needle (`+2.70 / +1.01`) at only `+0.005` NLL (`r1b0`). |
| **MoE Router (`mlp.gate`, 10,240 logits)** | *(steers 38% routed)* | **`+0.026 / -0.072`** (orthogonal!) | **46.2% / 51.4%** | **#2 lever:** Loop contexts collapse active experts per 160 tokens (`uniq160`: `152–164 → 105–114`, **`-31%` lock-in**; universal loop expert `L35.E253` ranked #1/#2). Pushing `mlp.gate` logits (`-2.0` to `-5.0`) evicts loop experts from Top-8 → `final` loop **`67.5% → 8.5%`** (`stock`, **`-0.134` better NLL**) & clean `<\|im_end\|>` on both models. |
| **Routed Experts (`mlp.experts`, 10,240)** | **38–40% / 32–40%** | `+0.009 / -0.061` | 47.8% / 52.6% | Post-routing zeroing (`top128 × 0.0`) **fails** (`stock final 67.5% → 91.0%`) because muted experts still occupy Top-8 slots; **rerouting via `mlp.gate` strictly dominates**. |
| **Full Attention (`self_attn`, 160)** | 22–23% / 18–21% | `-0.084 / +0.113` | 27.9% / 15.9% | Moderate auxiliary lever (`top8 × 0.5` halves `stock` final loop `75% → 38%`). `self_attn.q_proj` carries the untrained sigmoid output gate. |
| **Shared Expert (`mlp.shared_expert`, 40)** | **2–6% / 4–9%** | `+0.177 / +0.271` | 14.6% / 16.3% | Smallest share; static attenuation worsens loops (`67.5% → 81.3%`). |
| **QSA Sparse Indexer (`budget 2048 → 8192`)** | — | — | — | Falsified as primary driver at 11K (`75.2% → 70.3%`, still loops). At **70K**, however, `budget=2048` drops to `~2.9%` coverage, magnifying DeltaNet state saturation. |
| **Test-Time `k=16 + Eq. 4` (`arXiv:2612.13386`)** | *(zero-training inference, $\alpha \approx 1.62$)* | — | — | **Strong on `stock`:** breaks final-answer loop (`<\|im_end\|>`), `bash -2.74`, **11K needle `+5.48` (`100%`)**, path `+1.25`, NLL `-0.002` (plain `k=16` without Eq. 4 rescale fails!). **Divergent on `r1b0`:** improves NLL (`-0.041`), needle (`+0.70`), and path (`+0.31`), **but worsens `final` loop `50.9% → 84.0%`** because `r1b0` only trained `shared_expert + o_proj` at `k=8`, so $\alpha = 1.63\times$ overpowers `shared_expert`'s EOS signal with untrained stock routed experts. |

---

## 4. Failure Case Post-Mortems

### Failure 1 — Agentic CoT Lobotomy (`agentic medR: stock 85 → r1a0 22 → r1b0 4`)
- **Symptom:** Even with `reasoning_effort = "xhigh"` in a real 70K coding/localization session, `r1b0` Q8 collapsed to median `115 chars (~25 tok)` of `<think>` before firing tools (`agentic` gate `medR = 4`).
- **Root Causes:**
  1. Legacy `00_base` carried **410 aggressive CoT-truncation rows** (`toolexit 144 + fastexit 110 + tooldirect 96 + writexit 24 + listexit 24 + cotexit 12`) originally created to tame Phase 1 CoT bloat; they trained the model to slam `</think>` shut in 5–20 tokens before calling a tool.
  2. In Stage 2 (`r1b`), **`34/74 (46%)` of DPO pairs had empty thinking (`think=""`)**, including cases where `chosen.think=""` vs rich `rejected.think`. Under length-normalized `--avg-logp` DPO, emitting `</think>` immediately received massive positive advantage.
- **Fix Applied for `r2`:** Non-destructive assembly filtering (`--exclude-groups toolexit,fastexit,tooldirect,writexit,listexit,cotexit`, keeping immutable shards intact), strict same-mode CoT-health guard (`_same_mode_think_ok`) in `build_r1_dpo.py`, and hard **`medR >= 45` `[PASS]/[FAIL]`** gate in `p4_agentic_eval.py`.

### Failure 2 — Tool-Name Prior Hijack & 29× Identical `Bash` Infinite Loop at 70K Context
- **Symptom:** At ~70K tokens, `r1b0` explicitly wrote in CoT *"I'm repeating the same command. Let me take a different approach and translate `<file>.json` using a subagent."* — yet **immediately emitted the exact same `Bash` command 29 times in a row** despite repeated `<system-reminder>` warnings, never calling `Agent`.
- **Root Causes:**
  1. Across all `5,009` SFT rows, the `411` tool-calling rows contained **`Write: 369, Read: 101, Bash: 49, Edit: 24, Glob: 13, Agent/subagent: 0`**.
  2. Six rows in `02_r1_redesign` (`r1-anc-sub-yield-01..06`) explicitly prompted subagent execution in prose while calling **only `Bash`**, directly teaching `"think subagent → emit Bash"`.
  3. With CoT compressed to 20 tokens and `linear_attn.out_proj` + `mlp.gate` frozen, the 70K `Bash` KV/router attractor completely overrode `<function=Agent>`.
- **Fix Applied for `r2`:** Excluded `r1-anc-sub-yield-*`, capped narrow legacy `toolbatch=90`, planned multilingual `03_r2_agentic.jsonl` with real multi-tool `Agent` schemas, and added universal `dup_tool_call` / `unended_tool_loop` (`tlLp`) detectors across `32K` and `70K` eval suites.

### Failure 3 — Inefficient Micro-Subagent Dispatch
- **Symptom:** Even when subagents were invoked, `r1b0` spawned full 14K-token subagent sessions for 6–23 line inline snippets instead of delegating consolidated file-path batches (a regression absent in `V21_GlobalLock`, which never trained on synthetic `tool_calling_batch`/`toolexit` rows).
- **Root Causes:** `medR=4` planning collapse + `02_r1_redesign` examples demonstrating single tiny-file subagent calls + a single-subagent constraint DPO pair (`dpo-reg-04`).
- **Fix Applied for `r2`:** Multilingual bulk file-path batching examples in `03_r2_agentic.jsonl` and contrasting micro-subagent (`rejected`) vs. consolidated file-path `Agent` (`chosen`) pairs in `r2b` DPO.

### Failure 4 — Mid-Session Non-ASCII Path Corruption & `Write ↔ Bash` CoT Oscillation
- **Symptom:** Passed `22/22` short path probes (`0` corruptions), yet mid-way through a 70K mixed-script localization session, a single katakana↔Hangul phonetic slip inside `<think>` (`ガ→가`, `サーガ→서가`) self-reinforced via recency attention into creating stray corrupted directories and trapping CoT in an endless `Write ↔ bash here-doc` `"Actually, let me..."` loop.
- **Root Causes:**
  1. Stock `Qwen4` already has mild native cross-script path slips (`9` hits in `runs_agentic.jsonl`).
  2. Three bugs in `r1b`'s `build_r1_dpo.py` actively amplified it: (a) a contiguous-path regex falsely marked valid `cd "<dir>" && ... <file>` calls as `REJECTED` (`dpo-agpath-01`, `dpo-agpath-10`); (b) one `CHOSEN` `<think>` contained a mistransliteration typo; (c) zero DPO pairs contrasted verbatim non-ASCII paths vs. 1–2 char script splices.
- **Fix Applied for `r2`:** Fixed `_verbatim_path_preserved` for split `cd` commands, added `<think>` transliteration-trap verification, and built multilingual non-ASCII path stress probes (KO+katakana, JA+kanji, DE umlauts `Ö/ü`, Cyrillic `ё`) at both `11K–27K` and `67K–70K`.

### Failure 5 — Benchmark Blindness (The Short-Horizon Mirage)
- **Symptom:** Every standard benchmark (`core`, `pfgen`, `ja-clean`, `Toolbatch`, `MMLU`) showed `r1b0` improving monotonically while real-world 70K coding sessions broke down.
- **Root Causes:**
  1. Pre-deploy `agentic` (24 tasks) lacked multi-turn duplicate-tool traps, `Agent`-vs-`Bash` disambiguation, and true `70K` context saturation.
  2. `r1` only trained `self_attn.o_proj` (20%) + `shared_expert` (3–5%), leaving **~75% of the loop mechanism** (`linear_attn.out_proj` + `mlp.gate`) frozen.
  3. Over-focusing diagnostic probes on Korean alone risked overfitting anti-loop fixes to Korean triggers.
- **Fix Applied for `r2`:** Upgraded to a **Two-Tier Multilingual Gate** — Tier 1 (`32K`, 33 tasks across EN/KO/JA/DE·Cyrillic, RTX 5090 ~2.5m; pre-handoff calibration immediately reproduced `4/8` hard fails on `r1b0`) + Tier 2 (`agentic-70k`, 6 multilingual tasks calibrated to **exact `67.4K–70.0K` real Qwen4 BPE tokens**, Spark ≥96K ~6m) + `p4_loop_diag.py --ctx 64k` (`67.5K–71.5K` real BPE tokens across EN/KO/JA/EU) + 7th validation split `val-agentic-r2.jsonl`.

### Failure 6 — Early Surface-Masking & Data Contamination (Phase 1)
- **Symptom:** Early `p4v..p4zg` runs hit lower entropy (`H: 0.833 → 0.479`) when `lm_head` was unfrozen and CoT script-hinge was non-zero; Japanese benchmarks stalled until auditing uncovered non-JIS Simplified-Chinese token leakage in training rows and eval overlap.
- **Fix Applied:** Froze `lm_head`, decoupled CoT hinge (`0.0`) from prose-only answer hinge (`0.50`), added `21,215` non-JIS Simplified-Chinese token separation, enforced automated `refinedml-data verify` (`0/0` ID & prompt hash overlap), and introduced immutable numbered shards + `trained_manifest.json` double-exposure guards.

### Failure 7 — Training & Evaluation Systems Bottlenecks
- **Symptom:** Fallback DeltaNet PyTorch kernels ran at `~154 tok/s` (~7h/epoch); static node splits left the faster RTX 5090 (`2.6×–3.5×`) waiting behind DGX Spark on `pfgen`/`jaclean` while manually re-assigning tasks caused drift and dashboard timeline desync.
- **Fix Applied:** Installed `flash-linear-attention` + `fla-core` + `triton>=3.9` (`TRITON_DEFAULT_FP_FUSION=1`) → **`~310 tok/s` (2× speedup, 0 OOMs)**; split `pfgen`/`jaclean` into 4 parallel shards; built a controller-agnostic **HEFT + 2-opt multi-node DAG scheduler (`refinedml-schedule`)** with live rebalancing, zero-config `serve_strata.py`/`serve_basalt.py` `ensure` hooks, and attachable Web/TUI dashboards (`0.0m` HEFT delta, `0.3m` node skew on `topology-spark-5090-r2.toml`).

---

## 5. Core Engineering & Research Lessons Learned

1. **Short-benchmark wins do not guarantee long-horizon agentic health.** Always pair translation/fluency metrics with a hard-gated, multi-turn `32K + 70K` agentic stress suite and an explicit CoT depth floor (`medR >= 45`).
2. **Never freeze the circuit responsible for the bug you are trying to fix.** In hybrid DeltaNet + MoE models (`Qwen4`), `self_attn.o_proj` + `shared_expert` cover only ~25% of long-context loop drive; **post-recurrence `linear_attn.out_proj`** (keeping recurrence `A_log`/`dt_bias`/`in_proj_*`/`conv1d` 100% frozen!) and **gentle low-rank `mlp.gate` Router LoRA** control the remaining ~75% without harming 1M stability or native copy accuracy (`r = -0.11` anti-correlation!).
3. **Router eviction beats expert muting in Top-K MoE.** Zeroing loop experts after Top-K routing wastes active expert slots and can worsen loops; shifting `mlp.gate` logits lets healthy rank-9+ experts replace lock-in attractors (`L35.E253`) while actually *improving* NLL.
4. **DPO pairs must be strictly same-mode on `<think>` length and structurally audited.** Any asymmetry where `chosen` has empty `<think>` while `rejected` reasons under `--avg-logp` will silently lobotomize CoT across all reasoning efforts. Equally, naive regex verifiers (like rejecting split `cd` commands) can invert DPO polarity and teach the exact bug you meant to suppress.
5. **Tool priors in SFT must cover the full deployment toolset.** Training 400+ tool-call rows with `Write`/`Bash` and `0` `Agent` calls creates a severe prior skew that hijacks `Agent` delegation under long context.
6. **Legacy antidote rows expire once the underlying architecture changes.** The 410 `toolexit`/`fastexit` rows that rescued Phase 1's CoT bloat became toxic once Phase 2 froze `lm_head` and added selective KL anchoring. Keep shards immutable and use declarative assembly filters (`--exclude-groups`, `--cap-groups`) with SHA-256 manifests.
7. **Always verify real BPE token lengths per language.** Naive `chars // 3` estimates can differ by nearly 2× between English/ASCII logs (~3.8 chars/tok) and Korean/Japanese (~1.5–1.8 chars/tok), risking either under-stressed CJK tests or KV-cache overflows on English tasks.
8. **Design anti-loop gates and training data to be multilingual from day one.** Balancing probes and data across EN, KO, JA, and DE/FR/RU prevents overfitting fixes to Korean-only surface cues.
9. **Test-time MoE scaling (`k=16 + Eq. 4`) interacts with which modules were fine-tuned.** Rescaling routed experts by $\alpha \approx 1.63$ works out of the box on `stock`, but fights adapters that only modified `shared_expert` at `k=8`. Fine-tuning `mlp.gate` alongside `shared_expert` aligns both regimes.
10. **Clean-start + selective forward-KL beats cumulative LoRA chaining.** Starting fresh from `stock` with `disable_adapter()` forward-KL (`0.10–0.15`) exempt on focus-edited spans preserves base intelligence far more reliably than stacking sequential fine-tunes.

---

## 6. High-Leverage Directions to Explore Next

### Tier A — Immediate (`r2` Execution & Deployment Decisions)
1. **Execute `r2a → r2b` Clean Redesign & Compare on 70K Baseline:**
   - Capture `stock` & `r1b0` baselines on Tier-1 (33 tasks) + Tier-2 `agentic-70k` (6 tasks, `67.4K–70.0K` BPE tok) + `p4_loop_diag.py --ctx 64k`.
   - Draft clean multilingual `03_r2_agentic.jsonl` (~50–55 rows, ~35% KO / 30% EN / 20% JA / 15% EU·ZH), run `topology-spark-5090-r2.toml` (`r2a`), then disjoint same-mode `r2b` DPO.
2. **Zero-Cost `QUASAR-QAT` Deployment Trunk A/B Merge:**
   - Running full 35B QUASAR-QAT (`arXiv:2608.13966`) from scratch requires ~280 GB+ VRAM and 250M–600M distillation tokens — impractical locally and unnecessary for our ~1.5% LoRA targets (which already live in `Q8_0`/`F32`).
   - However, because [`engines/strata/merge_peft_gguf.py`](engines/strata/merge_peft_gguf.py) applies `g + delta[rows][:, cols]` in place, we can **reuse [`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) (Apache-2.0)** as `--src-trunk` (`Q4_K_XL` 23.6 GB / `Q5_K_M` 25.8 GB for 32 GB GPUs; `Q6_K` 30.6 GB / `Q8_0` 38.6 GB for 128 GB hosts), keeping **98.5% QAT-optimized routed experts bit-exact** (`-5%` to `-27%` mean KLD, `-11%` to `-35.5%` `p99.9` tail KLD vs. standard dynamic PTQ).
   - Must validate via `merge_peft_gguf.py --check-only` + A/B evaluation (`r2b + Unsloth` vs. `r2b + QUASAR-QAT`) on `agentic`, `agentic-70k`, and `core` to confirm zero `mlp.gate`/`ssm_out` Task-Arithmetic conflict before adoption.
3. **Test-Time `k=16 + EMNLP 2026 Eq. 4` (`token_alpha`) Synergy on `r2b`:**
   - Re-run `p4_loop_diag.py --ctx 64k --test-k16` on `r2b` to test whether training `mlp.gate` Router LoRA eliminates `r1b0`'s `shared_expert`-vs-routed-expert mismatch and unlocks zero-training `+25 pp` Polyglot Code / `+5.5` needle gains in serving engines (`sgl-project/sglang#57122`, `arXiv:2612.13386`).

### Tier B — Medium-Term Algorithmic & Architectural Experiments
4. **Explicit Router-Diversity / Anti-Lock-In Regularization (`uniq160` Aux Loss):**
   - If `r2` still shows residual router lock-in (`uniq160` collapse) at 70K–128K, add a lightweight entropy/diversity auxiliary loss on `mlp.gate` specifically over long-context multi-turn trajectories, or test initializing a minimal causal-attribution suppression vector on top loop heads (`L17/L33/L37/L38` `ssm_out`) and universal loop experts (`L35.E253`).
5. **Modular / Composable Adapters & Same-Basin Weight Souping:**
   - Investigate training **two orthogonal adapters** from stock BF16 — (a) `multilingual-translation` LoRA (`self_attn.o_proj` + `shared_expert`) and (b) `long-horizon-agentic` LoRA (`L16..L39 linear_attn.out_proj` + `self_attn.q_proj` + `L12..L39 mlp.gate`) — and testing linear / TIES / DARE merging vs. joint training (`r2a`) for cleaner Pareto control.
6. **True `32K–64K` Training Curriculum (Long-Horizon SFT/DPO):**
   - Current training caps at `max_len = 16384`. Exploring `32K` sparse-loss long-horizon trajectories (computing loss only on the final recovery turn while prefix tokens run under gradient checkpointing or Ring/Sequence Parallelism) could directly train `linear_attn.out_proj` and `mlp.gate` under genuine QSA budget sparsity (`2048 / 32768 = 6.25%`).
7. **Mild `presence_penalty` Sweep (`0.0 / 0.15 / 0.25`) + Harness Guardrails:**
   - Quantify the exact tradeoff between raising the 70K loop threshold and preserving strict JSON/non-ASCII path accuracy on `agentic` (33) + `agentic-70k` (6) + `toolbatch` (24). Pair with harness-level context compaction above ~50K tokens and hard duplicate-tool interception.

### Tier C — Serving, Benchmarking & Generalization
8. **Dec-7 MTP Speculative Draft Acceptance Audit on `r2`:**
   - Verify whether modifying `linear_attn.out_proj` and `mlp.gate` shifts the stock Dec-7 MTP speculative acceptance rate (`~83.1%`, ~3.46 tok/step) during Strata / `llama.cpp` serving, and whether lightweight MTP draft-head alignment recovers any acceptance gap.
9. **Expanded Long-Context Multi-File Benchmarks (`64K–128K`):**
   - Extend `agentic-70k` beyond localization into multi-file code refactoring, test debugging, and document-level `MetricX-24` evaluation across non-ASCII repositories (adding Arabic, Thai, and Devanagari paths to verify zero-shot cross-script generalization).
10. **Quantized KV-Cache Sensitivity Audit (`Q8_0` / `Q4_0` KV vs. `F16` KV at 70K–1M):**
    - Measure whether KV-cache quantization (`q8_0` vs `f16`) interacts with non-ASCII path recall and QSA Sparse Indexer selection at `70K+` context lengths.
