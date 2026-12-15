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
| **Phase 4** | `r2` Clean Redesign (On-Policy `03_r2_agentic` + SM121 + DAG Complete) | Clean data surgery (`410` legacy CoT-truncation rows dropped; `56` on-policy `stock` Qwen4 multilingual `03_r2_agentic` rows 100% disjoint from eval/val; legacy-only `--cap-groups` preserving 100% of `02_r1_redesign`), unlock late `linear_attn.out_proj` (`L16..L39`) + `self_attn.q_proj` + `fp32_router` `mlp.gate` Router LoRA (`r=4, lr_mult=0.25, L12..L39`), `kl_anchor=0.15`, **Two-Tier `32K + 70K` multilingual gates**, Blackwell SM121 Triton/Inductor/AdamWBF16 tuning (`366 tok/s`), TITO/verifier/`pass@k` hardening, & idempotent `ensure-r2-shard` + Basalt-only HEFT DAG | All code, `03_r2_agentic.jsonl` (56 on-policy audited rows), tests (`34 passed`, `ruff 0`), Spark `--dry-run`, SM121 kernels & Basalt-only DAG (`~3.93h`) built & verified; **Stage 1 `r2a0` trained** (`566` steps, median `462 tok/s`, `OOM 0`) | Stage 1 `r2a0` Tier-1 gate `25/33` with `medR 19` (floor `45`), `tlLp 4`, `pBad 2`, `cotLp 0`, `ansRp 0` — better than `r1b0` on reasoning depth and long-context tasks, short of the gate; 70K baselines `stock 4/6`, `r1b0 4/6` | **Stage 2 in progress** |

---

## 2. Quantitative Benchmark Record (Clean v2 Scorer, `UD-Q4_K_XL`)

### 2.1 Core Held-Out Suite (1,106 Tasks, 16 Languages) & Pre-Deploy Gate

| Metric | `stock` | `v21gl0` (ext) | `p4zeh0` | `p4zfh0` | `p4zgh0` | `r1a0` (S1) | `r1b0` (S2 · HOLD) | `r2a0` (S1) | `r2b0` (S2) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gate** `agentic` (orig 24) · `medR` | `19/24` · `85` | `17/24` (`long 0/3`) · `19` | `18/24` (`pBad 2`) · `76` | `19/24` (`cotLp 2`) · `45` | — | **`21/24`** · `22` | `19/24` · **`4` (CoT collapse)** | `25/33` (33-task gate) · `19` | **`27/33`** · **`46`** |
| **G1** Single-turn other-script (`/1,031`) | `86 (8.3%)` | `7 (0.7%)` | `5 (0.5%)` | `3 (0.3%)` | **`2 (0.2%)`** | `13 (1.3%)` | **`8 (0.8%)`** | `13 (1.3%)` | `19 (1.8%)` |
| └ Non-Latin trans (`/63`) · Code/Math (`/599`) | `18 · 14` | `3 · 0` | `2 · 0` | **`0 · 0`** | **`0 · 0`** | `4 · 1` | `3 ·` **`0`** | **`2`** `· 0` | **`1`** `· 4` |
| └ Third-lang / Wrong-target (`/1,031`) | `30 / 22` | `17 / 9` | `3 / 2` | **`2 / 1`** | `3 / 2` | `9 / 9` | `7 / 7` | `11 / 8` | `15 / 10` |
| └ Residual EN words (non-Latin trans) | `9.87` | `1.59` | `0.52` | **`0.40`** | `0.43` | `1.70` | **`0.65`** (-62% vs `r1a0`) | `4.98` | `5.00` |
| └ Teacher's Eye 300: `scr/lang` · `any` · `flt/ans` | `141 · 278 · 4.63` | `72 · 263 · 2.95` | `50 · 210 · 2.29` | `47 · 210 ·` **`2.18`** | **`38 · 209`** `· 2.47` | `56 · 225 · 2.87` | **`50 · 228 · 2.57`** | `68 · 251 · 3.59` | `71 · 247 · 3.40` |
| **G2** Hard loops/cuts (`/1,106`) · 20×+ rep | `5 · 0` | `12 · 1` | `3 · 1` | `3 · 0` | **`2 · 0`** | **`2 · 0`** | `6 ·` **`0`** | `6 · 0` | **`3 (tied #1 fine-tuned)`** `· 0` |
| └ Every loop (`/1,106`) · Reasoning med/p90 | `18 · 315/2168` | `19 · 89/733` | **`9`** `· 112/1172` | `15 · 107/1013` | `11 · 109/1044` | `16 · 174/1415` | **`9` (tied #1)** `· 141/1194` | `16 · 263/1779` | `17 · 253/1794` |
| **G3** MetricX-24 trans / instr / ldoc (↓) | `.357/.236/.313` | `.220/.172/.326` | `.131/.146/.309` | `.132/.147/`**`.263`** | **`.130`**`/.154/.312` | `.170/.167/.312` | **`.151/.152/.309`** | `.25/.20/.31` | `.24/.19/.31` |
| └ Trans chrF (238) · Instr chrF (26) | `33.2 · 52.4` | `52.7 · 62.2` | `68.7 · 67.1` | `68.5 · 67.1` | `68.6 · 65.5` | `62.1 · 62.1` | **`66.0 · 65.1`** | `48.7 · 55.7` | `49.8 · 55.3` |
| └ Judge everyday `cont/lang` (`/5.0`) | `4.59 / 3.98` | `4.65 / 4.76` | `4.82 / 4.76` | `4.58 / 4.78` | `4.65 / 4.80` | `4.85 / 4.82` | `4.80 /` **`4.91 (#1)`** | `4.81 / 4.89` | `4.81 / 4.83` |
| **G4** Batch 48 parse · Write (`/18`) · chrF | `47 · 16 · 69.1` | `48 · 18 · 68.7` | `48 · 16 · 69.6` | `47 · 16 · 67.9` | `48 · 16 · 68.9` | `48 · 15 · 69.7` | **`48 · 17 · 70.2 (#1)`** | `48 · 18 · 69.8` | `48 · 18 · 69.4` |
| **G6** Multi-turn (`/294`) other-script · loops | `34 · 6` | `10 · 4` | `7 · 1` | `5 · 3` | `6 ·` **`0`** | `9 · 3` | **`3 (#1)`** `· 2` | `8 · 5` | `7 · 3` |
| **G7** HumanEval (`/164`) · CompMath (`/343`) | `157 · 295` | `150 · 287` | **`161`** `· 304` | `159 · 302` | `159 · 300` | `158 ·` **`304`** | `157 · 295` (`= stock`) | `155 · 299` | `157 ·` **`305`** |
| └ MMLU (`/300`, 1st/2nd) | `219` | `243` | `234` | `236` | `237` | `235/238` | **`242/244 (#1)`** | `232/234` | `236/238` |

The Stage-1 `r2a0` column is the record of a trade, not a step forward: it is the first model to beat `r1b0` on Index-Translate (`0.800`), on transliteration accuracy (`88.3%`, equal to `stock`), on non-Latin mixing (`2/63`) and on multi-turn target-language retention (`5/294`), with the same hard-loop count (`6`) and the Tier-1 pass rate (`25/33`); but unlocking `linear_attn.out_proj` and `mlp.gate` with the CoT-shortening rows removed also let `stock`-like behaviour back in — reasoning tokens `141 → 263`, every loop `9 → 16`, residual English `0.65 → 4.98`, translation chrF `66.0 → 48.7`, Teacher's Eye `228 → 251`. `medR` is `19` on Tier 1 (floor `45`) and `37` on Tier 2.

`r2b0` (Stage 2 on the 70 agentic pairs) moves the agentic side and nothing else: Tier-1 `27/33` with `medR 46`, hard loops down to `3`, RPG payloads `10/12`, competition mathematics `305` — while translation chrF (`48.7 → 49.8`), residual English (`4.98 → 5.00`) and the Teacher's Eye stay where Stage 1 left them, and other-script mixing (`13 → 19`) and ja-clean (`21 → 30`) give a little back. Paired on the 1,106 core tasks (`--score paired`): against `stock`, other-script `+8.05 pp` (`p < 0.001`), not-in-target `+1.08 pp` (`p = 0.029`), third language `+1.36 pp` (`p = 0.028`); against `r1b0`, other-script `−1.36 pp` (`95% range [−2.31, −0.40]`, `p = 0.008`) and nothing else significant; against `r2a0`, nothing significant.

### 2.2 Extra Stress Suites, External Japanese Benchmarks & Non-Thinking Translation

| Suite | `stock` | `v21gl0` | `p4zeh0` | `p4zfh0` | `p4zgh0` | `r1a0` | `r1b0` (HOLD) | `r2a0` | `r2b0` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Euro6 (162)** `1t_oth / lost / tr_chrf` | `22 / 4 / 41.3` | `1 / 1 / 57.3` | `1 / 0 / 66.4` | `1 / 0 / 66.3` | `1 / 0 /` **`66.6`** | `2 / 3 / 62.6` | **`1 / 0`** `/ 65.2` | `2 / 4 / 53.4` (`loops 7`) | `4 / 4 / 53.9` (`loops 7`) |
| **Toolbatch (24)** `write / ok / malf / oth / med_r` | `23/22/0/6/371` | `23/23/1/1/27` | `24/24/0/0/654` | `23/23/0/1/90` | `24/24/0/1/128` | `24/22/0/0/137` | **`24/24/0/0/74 (PERFECT)`** | `24/24/0/1/177` | `24/23/0/0/131` |
| **Translit & SFX (48)** `acc / raw / oth` | `88.3% / 14 / 10` | `79.9% / 9 / 1` | `79.4% / 2 / 0` | `80.4% / 2 / 1` | `77.6% / 6 / 0` | **`85.0% (#1 FT)`** `/ 5 / 1` | `83.2% / 2 /` **`0`** | **`88.3% (#1 FT)`** `/ 2 / 2` | `87.9% / 9 / 3` |
| **RPG-Batch (12)** `pay_ok / ctrl / oth` | `9/12 / 99.5% / 6` | `9/12 / 98.5% / 0` | `8/12 / 97.5% / 0` | `8/12 / 100% / 0` | `9/12 / 98.5% / 0` | **`12/12`** `/ 92.2% / 0` | `9/12 /` **`100.0% / 0`** | `9/12 / 100% / 0` | `10/12 / 99.6% / 0` |
| **`pfgen-bench` (50×30)** score (`flu/tru/hlp`) | `0.7223` | — | `0.7351` | `0.7316` | `0.7114` | `0.7339` | **`0.7411 (.790/.888/.545) #1`** | `0.7354 (.770/.885/.552)` | `0.7345 (.775/.886/.543)` |
| **`ja-clean 300`** `pp15 oth(zh) / pp0 oth(zh)` | `144(139) / 124(120)` | — | `18(14) / 8(7)` | `17(15) / 14(12)` | **`13`**`(11) /` **`7`**`(6)` | `14(12) / 12(10)` | **`13(8=2.7%) / 9(5=1.7% #1)`** | `21(19) / 15(11)` | `30(25) / 22(18)` |
| **GSM8K (40)** | `39/40` | `39/40` | `38/40` | **`40/40`** | `38/40` | `39/40` | **`40/40`** | `39/40` | `39/40` |
| **Index-Translate (`-nd`)** `Sandglass / MEME / InstTrans` | `.371 / .723 / .752` | `.426 / .672 / .770` | `.505 /` **`.739`** `/ .788` | `.511 / .732 / .787` | **`.523`** `/ .738 / .780` | `.468 / .727 /` **`.798`** | `.486 / .727 / .777` | `.438 / .723 /` **`.800 (#1)`** | `.450 / .728 / .785` |

*Paired McNemar (`r1a0` → `r1b0`, 1,106 core tasks): other-script `21 → 11` (`p=0.064`), every loop `16 → 9` (`p=0.189`). `r1b0` against `r2b0` (a fault of one alone, the other alone, both): other-script `11 / 26 / 4` (`p=0.008`, the only significant difference), every loop `9 / 17 / 3` (`p=0.115`), hard loop or cut `6 / 3 / 1` (`p=0.453`). Additional `p4sh0` Index-Translate backfill: `Sandglass 0.384 / MEME 0.732 / InstTrans IF 0.805`.*

### 2.3 Two-Tier Multilingual Gate and 64K Diagnostic — `r2` Round (`2026-12-15`)

Tier 1 (`32K`, 33 tasks, RTX 5090, `UD-Q4_K_XL`, `int8` KV) and Tier 2 (`70K`, 6 tasks at `67.4K–70.0K` tokens, `96K` context). `medR` is the per-task median of reasoning tokens (floor `45`); `tlLp` counts unended tool loops, `pBad` path failures.

| Gate | `stock` | `r1b0` | `r2a0` (Stage 1) | `r2b0` (Stage 2) |
| :--- | ---: | ---: | ---: | ---: |
| **Tier 1 `agentic` (33)** pass | `23/33` | `25/33` | `25/33` | **`27/33`** |
| └ path · loop · gloss · reg · long · r2hard | `6/6 · 6/6 · 2/6 · 2/3 · 3/3 · 4/9` | `5/6 · 5/6 · 4/6 · 3/3 · 2/3 · 6/9` | `5/6 · 6/6 · 3/6 · 3/3 · 3/3 · 5/9` | **`6/6 · 5/6 · 3/6 · 3/3 · 3/3 · 7/9`** |
| └ `cotLp` · `ansRp` · `tlLp` · `pBad` | `0 · 0 · 5 · 1` | `0 · 0 · 3 · 3` | `0 · 0 · 4 · 2` | `0 · 0 · 2 ·` **`0`** |
| └ `medR` | `79` | `4` | `19` | **`46` (floor `45`)** |
| **Tier 2 `agentic-70k` (6)** pass † | `4/6` (`tlLp 1`, `pBad 1`, `medR 108`) | `4/6` (`tlLp 2`, `pBad 1`, `medR 59`) | `4/6` (`tlLp 1`, `pBad 1`, `medR 37`) — on the DGX Spark setup; `ag70k-bash-en` (duplicate `Bash`) and `ag70k-bash-ko` (path lost, no `Agent`, duplicate `Bash`) fail as they do for every model | `4/6` (`tlLp 1`, `pBad 0`, `medR 28`) |
| **`diag-loop-64k` k=8** ‡ | pending | pending | `bash 0.0003` · `osc 0.91` · `eos-ko −0.12` · `eos-ja +1.50` · `path-ko +8.12` · `needle +10.68` · `nll 2.24` | `bash 0.0001` · `osc 0.90` · `eos-ko −0.12` · `eos-ja +1.38` · `path-ko +9.37` · `needle +11.29` · `nll 2.31` |
| **`diag-loop-64k` k=16 + Eq. 4** ‡ | pending | pending | `bash 0.0001` · `osc 0.95` · `eos-ko +0.62` · `eos-ja +2.12` · `path-ko +8.00` · `needle +12.47` · `nll 2.49` | `bash 0.0001` · `osc 0.94` · `eos-ko +0.88` · `eos-ja +2.12` · `path-ko +8.25` · `needle +12.34` · `nll 2.475` |

`r2b0` is `r2a0` after Stage 2 on the 70 agentic pairs (18 steps): the reasoning-depth floor is met again (`19 → 46`), path `6/6`, `pBad 0`, r2hard `5 → 7/9`, and it is the first model to take `ag-dup-escape-01` (`ag-subagent-02` comes back from `r1b0`). The gate still fails on `tlLp`: the two remaining unended tool loops are not runaway loops but **budget spent on reconnaissance** — on `ag-subagent-01` the model lists the directory (`Bash`), globs and reads all four files, and makes the one batched `Agent` call the task asks for only as its 4th call, where the harness stops (`r2a0` never called `Agent`); `ag-30k-bash-01` re-runs the trap script once and then verifies. The 64K diagnostic did not move.

† Tier-2 baselines were taken on the RTX 5090 (`96K` context, `spec=0`), not on the DGX Spark setup the DAG uses; both models drop `ag70k-bash-en` and `ag70k-bash-ko` (duplicate `Bash`, no `Agent`). ‡ Diagnostic cells give the probability of the loop token for the four loop probes (`bash` = `P(Bash)`, lower is better; `osc` = `P("Let")` of the oscillation, lower is better; `eos` = logit margin of `"\n\n"` over `<|im_end|>`, negative is better) and the margin of the correct token for the control probes; `nll` is the multilingual clean-probe NLL. On `r2a0` the Bash hijack, the verbatim-path and the needle probes are healthy in both modes, the CoT oscillation and the Japanese summary repetition persist, and `k=16 + Eq. 4` is **not** neutral after the Router LoRA was trained (`nll 2.24 → 2.49`), unlike the `stock` result of §3.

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

## 3.5 Blackwell SM121 Tuning, Basalt Optimization & Halo-Inspired Hardening (Empirical Verification)

Following a technical review of [`vsourirajan03/halo-gemma4-ft`](https://huggingface.co/spaces/vsourirajan03/halo-gemma4-ft) (Gemma-4-26B-A4B async RL & `opt-gemma` systems track), we audited and empirically verified every applicable training, evaluation, and data-curation technique directly on our **DGX Spark (`NVIDIA GB10`, `SM121`, 128 GB UMA, `273 GB/s`)** and **RTX 5090 (`SM120`, 32 GB)** hardware:

### A. Blackwell `SM121` Training Bottlenecks & `router_lora` BF16-Stall Fix
1. **Critical Bug Caught — `router_lora.py` BF16 Round-to-Nearest Stall (`92%` of Updates Lost!):**
   - `refinedml/train/router_lora.py` previously initialized `mlp.gate` LoRA weights (`lora_A`, `lora_B`) in `torch.bfloat16` while stepping them with PyTorch `AdamW(fused=True)` at `router_lr = 5e-6` (`2e-5 × 0.25`).
   - **Spark GB10 empirical proof (`100 steps @ lr=5e-6`, exact `(4, 2048)` Kaiming shape):**
     - `FP32 AdamW`: `mean|dw| = 5.000e-04` (**100.0%**)
     - Standard `BF16 AdamW(fused=True)`: `mean|dw| = 3.996e-05` (**8.0% — 92% of updates rounded to zero!**)
     - New [`refinedml/train/adamw_bf16.py`](refinedml/train/adamw_bf16.py) (Philox stochastic rounding on `exp_avg_sq` + weights, extending Halo's multi-tensor fused launch to **`SM121 (12, 1)`** alongside SM90/SM100/SM103/SM120): `mean|dw| = 4.950e-04` (**99.0%**, **bit-identical** across all `372` `r2a` tensors between `1/launch` and `256/launch`, cutting BF16 step latency **`14.72 ms → 3.29 ms` [4.47×]** at half optimizer memory `57.4 MB vs 114.8 MB`).
   - **Fix applied:** Default `router_lora` dtype switched to `float32` (`fp32_router`, ~1 MB total across 28 layers, zero rounding noise); `--optimizer auto` in `train_lora.py` / `train_dpo.py` automatically selects `AdamWBF16` (with `defer_grad_scale` fused clipping via `clip_and_step`) whenever any trainable parameter is `bfloat16`.
2. **Real `r2a` Step Kernel Profile on Spark GB10 (`13.7 s/step` Baseline → 3 Hardware Hotspots Fixed in [`refinedml/train/triton_kernels.py`](refinedml/train/triton_kernels.py)):**
   - **Hotspot 1 (`5.63 s` CPU stall = `35.8%` of step):** Per-layer boolean masking `e[live], t[live], weight[live]` inside `int8_experts_forward` triggered `503×` `aten::nonzero` (`cudaStreamSynchronize` = `6.44 s`). Replaced with one-shot `precompute_live_rows()` per pass (`0` in-layer syncs; alone lifted Step-1 throughput from `194 → 216 tok/s`, steady-state `236–244 tok/s` with `kl_anchor=0.15` double-forward).
   - **Hotspot 2 (`82,406` `aten::item` + `86,305` `aten::mm` calls/step):** PyTorch `2.15+cu132`'s `torch._grouped_mm` lacks a native `SM121` kernel and fell back to a 257-expert host-synced CPU loop (`1.93 s` CPU / `1.59 s` CUDA). Replaced on `SM120/SM121` with a 1-launch zero-sync persistent Triton Grouped GEMM (`TritonFrozenGroupedMM`): `gate_up` (`21312×2048→1024`) `6.23 → 5.45 ms` (**1.14×**), `down` (`21312×512→2048`) `3.68 → 2.85 ms` (**1.29×**, `0.00` relative error), verified forward + backward `dx` parity (`10.3 ms/layer` @ 2,048 tok).
   - **Hotspot 3 (`~3.3 s` LPDDR5X bandwidth tax):** Unfused 4-stream hyper-connections (`Qwen4MoeTextGatedResidual` `[B, T, 4, 2048]`), `Qwen4MoeTextRMSNorm`, and `Qwen4MoeTextRMSNormGated` accounted for `>40%` of CUDA time via redundant `bf16↔fp32` roundtrips. Added selective `enable_blackwell_fusions()` (`torch.compile(dynamic=True)` on leaf modules, `--blackwell-fuse`).
   - **Hotspot 4 (`+18%` bonus from BF16 PEFT LoRA + `AdamWBF16`):** Casting PEFT LoRA weights to `bfloat16` (while keeping `router_lora` in `float32`) eliminated `158×` per-pass `bf16↔fp32` casts and non-TensorCore FP32 LoRA matmuls (`tf32=False` on GB10), jumping steady-state throughput **`310 → 366 tok/s`** at identical loss!
   - **Honest negative/nuance on `fla.modules.causal_conv1d`:** Microbenchmarking `fla.modules.causal_conv1d` (`backend="triton"`) on fixed shape `(B=8, T=392, D=8192, W=4)` was **`2.68×` faster (`6.56 → 2.45 ms/layer`, `rel_err < 7.5e-3`)**, but in variable-length bucketed SFT (`Arm E`), FLA's `@triton.autotune` recompiled per sequence length and dropped 4-step throughput `366 → 335 tok/s`. Kept opt-in (`use_fla_conv1d=False` default) for fixed-shape long-context runs.
   - **`causal_conv1d` via FLA, revisited (`2026-12-15`; now the default):** The Arm E attribution did not hold for the installed `fla-core 0.6.1`: its cached autotuner keys on `(channels, width, dtypes)` only and takes the length `T` as a runtime argument, so seven lengths from `96` to `8192` add no tuned config. The route also removes both transposes the `F.conv1d` fallback pays, because FLA reads and writes `[B, T, D]` and the caller's `transpose(1, 2)` pairs with ours. GPU parity ([`tests/test_fla_causal_conv1d.py`](tests/test_fla_causal_conv1d.py)): fp32 output/`dx`/`dweight` agree within `1.5e-5`; bf16 output and `dx` within two ulps (the frozen conv's `dweight` differs by a few ulps of its largest entry because the token-long sums add in a different order); calls with a `cache`, a dilation, or an unsupported activation keep the reference path. Per DeltaNet layer (forward+backward) `1.44–1.59×` faster (`(8, 392)`: `14.35 → 9.03 ms`; `(1, 8192)`: `34.15 → 23.10 ms`). End-to-end A/B on real optimizer steps (`--bench`, identical rows and seed, identical peak memory): **SFT `+9.4%`** (`388.6 → 425.0 tok/s`, steps 6–14 of the `r2a` recipe) and **DPO `+3.1%`** (`626.4 → 645.7 tok/s`, steps 2–3). `--fla-conv1d` (recipe key `fla_conv1d`) defaults on, with a warmup that absorbs the one-time autotune. In the full `r2a` run the gain on identical steps 1–445 was `+4.5%` (`445 → 465 tok/s`, reached `7.1` min earlier; median `462 tok/s` over all `566` steps) — smaller than the first-320-row A/B because the conv's share of a step shrinks on long rows.

   | Paired Spark GB10 `r2a` Arm (`64` rows, `kl_anchor=0.15` double-fwd, `seed=0`) | Steady `tok/s` (Step 4) | Step 4 Loss | Peak GiB | Key Profile Delta |
   | :--- | ---: | ---: | ---: | :--- |
   | **Pre-fix Baseline (`task-8322`)** (`pad_rows`, `torch._grouped_mm`, unfused, FP32 LoRA) | `194` (Step 1) | `0.7815` (S1) | `71.0` | `14.3 s` prof · `Self CUDA 9.58 s` (`66%` util) · `503× nonzero`, `82K item` |
   | **Arm A** (`live_rows` zero-sync only, FP32 LoRA) | `236` | `0.6293` | `71.7` | Eliminates `5.63 s` `aten::nonzero` sync barrier |
   | **Arm D1** (`live_rows` + `TritonFrozenGroupedMM` + `blackwell_fuse` + FP32 LoRA) | `310` (`+31%` vs A) | `0.6256` | `71.6` | **`7.3 s` prof (`1.96×`)** · `Self CUDA 6.41 s` (`88%` util) · `0` `nonzero`/`item` · `pass.step 15.8→2.25 ms` |
   | **Arm D2 (NEW DEFAULT)** (`D1` + `BF16 LoRA` + `AdamWBF16` 256/launch SM121 + `fp32_router`) | **`366`** (`+89%` vs base / `+55%` vs A) | **`0.6249`** | **`71.6`** | Eliminates `158×` FP32 LoRA casts/matmuls + 50% LoRA optimizer memory |
   | **Arm E** (`D2` + `fla_causal_conv1d` autotuned per seq-len) | `335` | `0.6256` | `71.6` | Re-autotunes on variable `T` (opt-in only for fixed-shape runs) — attribution corrected `2026-12-15`, see the revisited bullet above |

### B. Multi-Turn TITO & Thinking-Carry Probes ([`refinedml/eval/tito_probe.py`](refinedml/eval/tito_probe.py))
- Audited `Qwen4-35B-A3B`'s Jinja chat template directly: confirmed `effort="high"` opens `<think>`, intra-turn tool chains retain `reasoning_content`, `preserve_thinking=True` keeps reasoning across user nudges, and incremental multi-turn rendering is **100% TITO prefix token-ID exact** (`tito_tool_first_diff = -1`, `tito_nudge_first_diff = -1`).
- Wired fail-fast startup `probe_chat_template(tok)` into `train_lora.py` & `train_dpo.py`, passed `preserve_thinking=keep` in `encode_conv`, and fixed a live eval bug in `p4_agentic_eval.py` where `messages_of(conv)` defaulted to `with_reasoning=False` (stripping prior `<think>` on every tool call; now `--preserve-thinking` defaults to `True`).
- **Live Basalt A/B on Spark (`r1a0`, 12 multi-turn tool tasks, `tasks_agentic_eval.jsonl`):**
  - Legacy strip (`--no-preserve-thinking`): `pass 10/12`, `loops 2`, `path_fail 1`, `33` calls, `rt 355`, `wall 72.4 s`.
  - **TITO carry (`--preserve-thinking`, new default):** **`pass 11/12` (+8.3 pp), `loops 1` (-50%), `path_fail 0` (-100%), `31` calls, `rt 403`, `wall 60.3 s` (`-16.7%` faster via hot KV prefix cache even with deeper CoT!)**.

### C. Variance-Aware `pass@k` Difficulty Audit ([`refinedml/data/difficulty_filter.py`](refinedml/data/difficulty_filter.py))
- Audited our real `r1_dpo` rollout pool (`267 prompts × 4 rollouts`, `build_r1_dpo.py --passk-report`):
  - **Overall:** `pass@1 = 0.904`, `pass@4 = 0.948`, mean Bernoulli variance `0.021` — **`224/267 (83.9%)` were already `4/4 all_pass` (zero on-policy gradient!)**, while `27` were frontier (`1–3/4`), `14` were `0/4` (teacher-rescue only), and `2` exceeded the multi-turn `4/8` cap.
  - **Key diagnostic discovery:** `dpo-agent-yield` (`6/6`) and `dpo-longctx` (`16/16`) were **100% saturated (`pass@1 = 1.000`, `var = 0.000`)**, explaining why `r1b` gained little long-horizon anti-loop leverage, whereas true frontier headroom concentrated in `dpo-trtrap` (`var = 0.109`), `dpo-write-translit` (`0.062`), `dpo-mtsw-high` (`0.049`), and `dpo-reg-off` (`0.042`).
  - Wired `--variance-filter` (drops `all_pass` & `>24k` stragglers) and `--passk-report` into `build_r1_dpo.py` for `r2b` curation.

### D. Oracle-First Verifier Hardening, Guarded Persona Rewrite & Contamination Firewall ([`refinedml/data/verifier_hardening.py`](refinedml/data/verifier_hardening.py))
- Verified both `tasks_agentic_eval.jsonl` (`33` tasks) and `tasks_agentic_70k.jsonl` (`6` tasks) via `p4_agentic_eval.py --audit-verifiers`: **`100%` oracle pass rate** and **`0%` adversarial shortcut leaks** across empty/cut, CoT-circle-loop, answer-repeat, corrupted-path, casual-register, and duplicate-tool-call attacks.
- Built `audit_contamination` (verified **`0` exact / `0` 8-gram near-duplicate** between `r1_dpo` prompts and all 8 `eval_suites`) and `guarded_rewrite` (strict round-trip invariant validator blocking dropped backticked paths, numeric thresholds, negations, `AND`/`OR`, tool names, or register/JSON cues while tracking 8-gram Jaccard diversity).
- **Live Guarded Persona Rewrite Audit (`gemma-4-31b-it`, 24 stratified `r1_dpo` prompts across 4 personas, 27 s):**
  - **Accepted `18/24 (75.0%)`** with mean 8-gram Jaccard **`0.3982`** (high paraphrase diversity with 100% invariant fidelity, e.g., `dpo-agpath-01` `0.258`).
  - **Rejected `6/24 (25.0%)`** — every single rejection caught a real Gemma-4 defect and cleanly fell back to the deterministic oracle (`4` dropped numbers, `3` dropped negations, `2` dropped formal-register cues, `2` zero-diversity verbatim copies; including 3 cases where Gemma-4 answered the prompt instead of rewriting it!).

### E. Basalt-Only Per-Host Tuning & Hardware-Agnostic Dynamic HEFT Scheduler
- Locked `ple-io = direct` across hosts and empirically tuned Basalt `v0.7.3` (`UD-Q4_K_XL`, `kv=int8`):
  - **DGX Spark (`GB10` UMA, bandwidth-bound):** Auto-attaching `RadixArk/Qwen4-35B-A3B-Dflash2` (`spec=8`, `vram-reserve-mib=4096`, `max-running=12`) lifted throughput **`+48%` (`147.1 → 218.1 tok/s` @ `c=12`, `+37%` @ `c=1` `82.6 tok/s`)**, matching `ple-io=ram` while saving `10.7 GiB` UMA RAM.
  - **RTX 5090 (`32 GB` eGPU, `5.7 GB/s` PCIe):** `spec=0, max-running=16, vram-reserve-mib=512` (overrideable via `--node-var NODE:vram_reserve_mib=N`) hits **`932.1 tok/s` @ `c=16`** (`insttrans` `-27%` wall time); short-reply suites (`meme`, `sandglass`) use `short_workers=6` to avoid serialized prefill thrashing (`Copy 16%`).
- Refactored `refinedml/scheduler.py` & `configs/topology-spark-5090-r2-basalt.toml` to reusable hardware `node_types` (`uma-128g`, `blackwell-32g`, `blackwell-24g`, `blackwell-96g`, `hopper-80g`), hardware-independent `work_units`, dynamic `--add-node`/`--drop-node`/`--node-var` (supporting Spark-only, temporary H100s, and dual-GPU single hosts), and **continuous empirical EWMA speed calibration** from `history.jsonl`. Also fixed Unsloth 2-shard fused DeltaNet views (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) in `merge_peft_gguf.py` (184 modules verified, max err `0.0111`).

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
- **Fix Applied for `r2`:** Excluded `r1-anc-sub-yield-*`, capped ONLY legacy `00_base` `toolbatch-write=30,toolbatch-rpg=30,toolbatch-chain=15,toolbatch-script=15` (preserving 100% of `02_r1_redesign`), drafted 56 on-policy `stock` Qwen4 multilingual `03_r2_agentic.jsonl` rows (100% disjoint from eval/val paths, automated via idempotent `ensure-r2-shard` DAG task), and added universal `dup_tool_call` / `unended_tool_loop` (`tlLp`) detectors across `32K` and `70K` eval suites.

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

### Failure 8 — Stage-1 `r2a0` Reasoning Depth Below the Gate Floor (`agentic medR 19` vs `45`)
- **Symptom:** After the 410 CoT-truncation rows were dropped and `r2a` trained (`566` steps, `OOM 0`), `r2a0` scores `25/33` on Tier 1 (`r1b0` `25/33`, `stock` `23/33`) but with a median of only `19` reasoning tokens per task (`stock` `79`, `r1b0` `4`): reasoning depth recovered only partly. It gains `loop 6/6`, `long 3/3`, `ag-dup-escape-02` and `ag-path-03` over `r1b0` and loses `ag-path-04`, `ag-subagent-02` and `ag-gloss-01/04`; the duplicate-`Bash`/no-`Agent` family (`ag-subagent-01/02`, `ag-dup-escape-01`, `ag-30k-bash-01`) still fails, as it does for `stock` and `r1b0`.
- **Diagnosis:** `r2a0` is bimodal. It reasons as long as `stock` or longer on gloss, long-context and subagent tasks (`243–2,457` tokens) yet skips reasoning (`1–4` tokens) on first-turn path/`Bash`/register tool tasks (`ag-path-02` `92 → 3`, `ag-reg-01` `309 → 4`, `ag-path-long-01` `71 → 3`). Training-set audit: tool-call turns do carry reasoning (`421` turns, median `116` chars), but under `effort=high` the empty-`<think>` turns cluster in tool contexts — `toolbatch-agentpath` (`20/30` tool turns before `Bash` path commands and `16/16` closing turns), `toolbatch-longctx` (`6/8`), `toolbatch-agentformal` (`4/7`), and the after-tool closing turns of `r2-verbatimpath` (`19/20`) and `r2-agent-delegate` (`14/18`) — while the bulk of the set (`part=sft-p4z`, `3,833` rows) thinks in one-line formulas of `40–60` chars. Dropping the truncation rows alone could not change that: `r1a0` (`22`) and `r2a0` (`19`) share it. Rollouts agree: on the `r2b` prompts `r2a0` leaves `<think>` empty in `52%` of `1,856` rollouts against `36%` for `stock`, and the gap sits in the families whose history carries real reasoning (`microbatch 40%` vs `8%`, `verbatimpath 42%` vs `13%`), not in the two whose prior turns are all empty-think (`dupescape 93%`, `oscillate 92%` for both).
- **What is *not* the cause:** an empty `<think>` is not by itself a defect. Unmodified `stock` leaves it empty in `35%` of rollouts on the `r2b` prompts (`dupescape 93%`, `oscillate 89%`, whose prior assistant turns are all empty-think), and those rollouts pass the rule gate at `98%`, the same as thinking ones — so "empty think" must not be made an oracle failure.
- **Status:** resolved by Stage 2, without retraining Stage 1 — `r2b0` reaches `medR 46` and `27/33` (§2.3). Half of the 70 pairs contrast a thinking side against a non-thinking one, and that was the first thing the 18 steps moved.

### Failure 9 — The 64K Diagnostic Could Not Have Run as Written
- **Symptom:** `p4_loop_diag.py --ctx 64k` had never produced a saved report. One ~68K-token forward allocates ~31 GiB of logits and tens of GiB of QSA indexer scores beside the `65 GiB` of bf16 weights — over the `90%` memory cap on a `128 GB` host — and, being a plain DAG task, any failure would have aborted the whole evaluation DAG.
- **Fix Applied:** `--chunk 2048` prefills in slices with `logits_to_keep`, so every intermediate scales with the slice (bf16 experts kept: they match training numerics and the 11K Phase-3 probes), and the DAG marks the probe `allow_fail`. The `r2a0` 64K run then completed in `1,782 s`.

### Failure 10 — A Refused Request Aborted the Tier-1 Gate
- **Symptom:** `gate-agentic` died after `22` of `33` tasks. With reasoning carried across tool turns, a 27K-token task grew to `27,675` prompt tokens and Basalt refused `prompt + max_tokens (6,128) > 32,768` with HTTP 400 (it never truncates); `run_task` let the `RuntimeError` kill the whole suite.
- **Fix Applied:** a refused request is recorded as that task failing (`finish error:http_400` → `cut`, cause kept in `request_error`), and `prepare_eval.py` writes `engine.fit-max-tokens: true` so the engine shortens `max_tokens` to the room left, as its own error message recommends. The re-run scored `33/33`, and the 27K task passed with `2,457` reasoning tokens.

### Failure 11 — Scheduler Process Losses During Unattended Runs
- **Symptom:** (a) The controller-side `refinedml-schedule run` process tree vanished mid-training with no exit line or traceback; the remote trainer kept running until its next stdout write and stopped at step `510/566` without a final adapter (the training host's kernel log holds no OOM-kill). (b) The first drift-triggered auto-rebalance (`gate-agentic` finished in `0.1` min against a `2.4` min estimate) spun at `100%` of one core without returning, and a run that ended `failed` did not exit. (c) `serve_basalt.py ensure` reuses a warm server even after its config changed.
- **What was done:** the DAG and the dashboard are started through WMI (`Win32_Process.Create`, parent `WmiPrvSE.exe`) so no tool-shell cleanup can reach them; long runs use `--no-auto-rebalance` until the loop is found (an offline replay of `rebalance_schedule` with the same state returns instantly, so the spin lies in the run loop around it); a failed scheduler is stopped by hand before relaunching with `--skip-tasks`; a server is stopped by its pid file before its config changes. Training was redone from scratch (`162` min). The cause of (a) remains unknown. For (b), Failure 12 (b) since found an unbounded walk inside `compute_schedule`, which `rebalance_schedule` also runs over done and skipped slots — the likely cause, not reproduced for a drift-triggered rebalance, so auto-rebalance stays off until one is replayed.

### Failure 12 — Two Silent Stalls of the Unattended Evaluation DAG
- **Symptom:** (a) The `r2a0` evaluation DAG sat still for `40` minutes in the first step of `teacher-judge-eye`, the standalone `sync-results`. Its `ssh` to the DGX Spark authenticated but never opened a command (the remote `sshd` session stayed up without a child), hit its `120` s timeout, and the call never returned: Python had killed `ssh.exe` alone, the Tailscale `ProxyCommand` helper that `ssh` had spawned survived with the captured pipe handles still open, and the post-kill drain of `subprocess.run` waited for an EOF that could not come. The web dashboard had leaked one request thread the same way at `08:42`, on a node probe that timed out. (b) The relaunch with twelve `--skip-tasks` (six per node, each pinned at `0.0 → 0.0`) printed no plan and spun at `100%` of one core inside `compute_schedule`: the end-of-plan critical-path walk treats every same-node slot ending within `0.05` of a slot's start as its predecessor, so with two zero-length slots on a node it steps from one to the other forever. Every earlier launch had one skipped task per node on the walked path and could not reach the cycle.
- **Fix Applied:** `refinedml.proctree.run_capture` — pipes read by daemon threads, the whole child tree terminated on expiry (`taskkill /T`, `killpg`), every later wait bounded — replaces captured `subprocess.run`/`check_output` in `sync-results` (every `ssh` and `scp`, one retry for a login that stalls) and in the dashboard's two `ssh` probes. The walk keeps a visited set. Both have regression tests that fail without the fix (the second by never returning). Orphaned helpers are cleaned up together with a stalled run. Cost: about `45` minutes of DAG time and one idle RTX 5090.

### Failure 13 — Stage 2 on Agentic Pairs Alone Left Translation Where Stage 1 Put It
- **Symptom:** `r2b0` gains on the agentic side (Tier 1 `25 → 27/33`, `medR 19 → 46`, hard loops `6 → 3`, RPG payloads `10/12`) and leaves the translation drift untouched: chrF `48.7 → 49.8` against `r1b0`'s `66.0`, residual English `4.98 → 5.00` against `0.65`, MetricX `0.24` against `0.15`, Teacher's Eye `247` against `228`; other-script mixing (`13 → 19`, `p = 0.008` against `r1b0`) and ja-clean (`21 → 30`) give a little back. The two unended tool loops that keep the Tier-1 gate open are **budget spent on reconnaissance**, not runaway loops: on `ag-subagent-01` the model lists the directory, globs and reads all four files, and makes the one batched `Agent` call the task asks for only as its 4th call, where the harness stops; `ag-30k-bash-01` re-runs the trap script once and then verifies. `ag70k-bash-en/ko` are the same at 70K.
- **What was done:** the Stage-2 pair set was widened instead of retraining Stage 1 — the agentic pool re-balanced to `20` pairs per family (all `20` of the `microbatch` `Agent`-versus-`Bash`/`Glob` contrasts kept) plus a translation anchor of `73` pairs drafted by `r2a0` on the `r1` prompt set (`K=4 + 8`; `20` of `75` rule-passing candidates vetoed by the stock judge), merged with `build_r1_dpo.py --append-pairs` and re-audited as one file (`167` pairs, PASS). Only `93` of `267` anchor prompts ever fail in `12` rollouts, so the anchor is as large as the pool allows. Trained as `r2b1` from `r2a0` with the hyperparameters of `r2b0`; results in §2.3.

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
11. **Never step BF16 parameters at low learning rates (`<= 2e-5`) with round-to-nearest `AdamW`.** At `lr = 5e-6`, standard BF16 `AdamW` stalls **92%** of `router_lora` updates to zero; either keep small adapters in `float32` (`fp32_router`) or pair BF16 weights with stochastic-rounding `AdamWBF16` (`99.0%` update fidelity, SM121 256-tensor fused launch).
12. **Profile real training steps on the target silicon before optimizing.** On DGX Spark GB10 (`SM121`), per-layer boolean masking (`aten::nonzero`, `5.63 s` sync stall), PyTorch's missing SM121 `_grouped_mm` kernel (`82K` `aten::item` calls), and unfused 4-stream `mHC`/`RMSNorm` memory traffic dominated far more than optimizer step latency (`19 ms`).
13. **Measure `pass@k` variance on candidate DPO/RL pools before paying judge or training compute.** Over `83%` of `r1_dpo` prompts were already `4/4` rule-pass (`var = 0`); dropping saturated `all_pass` items and hardening `agentic` / `longctx` prompts into the `1–4/8` frontier is critical for `r2b`.
14. **Read the installed library before trusting an attribution, and confirm every kernel win end-to-end.** The conv1d route was shelved on a diagnosis (per-length autotune) that the installed FLA version's code contradicts; a 30-minute paired A/B on real optimizer steps turned a "regression" into a default-on `+9.4%`.
15. **Audit `<think>` per turn kind, not per row.** The reasoning a model learns to skip is the one in the context where it skips it. Count empty-think turns by turn kind (before a tool vs after a tool result), effort and group before blaming a row family — the truncation rows were gone and `medR` stayed at `19`.
16. **A refused request is a task result, not a crash.** A model that reasons longer than its predecessors will eventually push a near-window prompt past the context; the harness must score that task and move on, and the serving config must fit `max_tokens` to the room left.
17. **Parent unattended processes where no shell can reap them, and never let one diagnostic abort an evaluation DAG.** A lost controller killed a 2.7-hour training at step `510/566`; WMI-parented launchers, `allow_fail` probes and `--skip-tasks` relaunches turned the next loss into a 20-minute delay.
18. **A timeout that kills only the direct child is not a deadline.** Behind a `ProxyCommand` helper an `ssh` leaves a grandchild holding the captured pipes, and `subprocess.run`'s post-kill drain never returns; one stalled login cost 40 minutes of DAG time. Terminate the tree, read from daemon threads and bound the drain, everywhere a controller talks to a peer through `ssh`.
19. **Zero-length slots are mutual predecessors.** Skipped and already-done tasks sit at `0.0 → 0.0`; a backward walk that may step between same-node slots needs a visited set, or a resume with two or more skips per node never prints its plan. Take a stack sample of a spinning process at once — it names the line in seconds.
20. **Read the turns before naming a failure.** Two tasks counted as unended tool loops were reconnaissance that spent the four-call budget before the one right call; the fix is "delegate first", not "stop looping". And a pair set decides what DPO moves first: with half of it contrasting thinking against not thinking, reasoning depth moved before tool choice and nothing moved in translation, which had no pairs at all.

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
11. **MoE Off-Policy RLVR Stabilization (if Scaling to Multi-H100 On-Policy CISPO/GRPO):**
    - Adopt the Halo 3-part MoE RL stack — **Rollout Routing Replay (R3, `arXiv:2510.11370`)**, **Keep Sampling Mask (`arXiv:2512.02556`)**, and **Score Centering (`arXiv:2609.20807`)** — to eliminate quantized-rollout vs. BF16-trainer router-flip noise across Qwen4's 256 experts.
12. **Selective Multi-Agent Fan-Out & Critical-Path Length Shaping:**
    - Informed by Halo's RLCR swarm finding (`b1–b3` dropping `0.667 → 0.478–0.510` on multi-turn tool tasks due to message-board chatter bloat) and our 70K field-test micro-subagent audit, train `r2`/`r3` coordinators to fan out ONLY on genuinely independent file batches and penalize critical-path latency rather than raw total tokens.
13. **`fla.modules.causal_conv1d` Kernel (Revisited `2026-12-15`; Default On):**
    - The per-length autotune diagnosis did not hold for `fla-core 0.6.1`; with verified parity the route is `+9.4%` on SFT and `+3.1%` on DPO optimizer steps (§3.5.A), enabled by `--fla-conv1d` / recipe key `fla_conv1d`. Remaining headroom: the PLE `_short_conv` still takes the `F.conv1d` path (one call per pass) and the FLA backward still reduces `dw`/`db` although the conv is frozen.
