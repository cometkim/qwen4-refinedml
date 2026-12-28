# Qwen4-35B-A3B-RefinedML

Training, evaluation, dataset, scheduling, and release repository for **Qwen4-35B-A3B-RefinedML** — improving multilingual translation, localization, and conversation quality on unmodified `Qwen/Qwen4-35B-A3B` across **22 languages** via a **3-Stage Multi-Teacher On-Policy Distillation (MOPD) + Reinforced-Verifier OAPL** pipeline.

## Methodology Overview

`Qwen/Qwen4-35B-A3B` has strong coding, math, and multi-tool agentic planning, but exhibits cross-script leakage, untranslated English pass-through, loanword mistransliteration, and long-horizon repetition loops in multilingual localization workflows.

Instead of inference-engine token blocking, serving router hacks, or modifying `lm_head` / recurrent `linear_attn` dynamics, **RefinedML** trains pure LoRA weights (`self_attn.o_proj` + `mlp.shared_expert.{gate,up,down}_proj`, merged via single-round `Q8_0(W_bf16 + Δ)`) across three cleanly decoupled stages:

1. **Stage 1 — Specialist Teacher SFT (`refinedml-train sft`, `configs/train-t1-short.toml`, `configs/train-t2-long.toml`)**:
   - **Teacher `T1` (Short Translation & Natural Transliteration/SFX):** 22-language short translations, boosted transliteration/SFX, Japanese conversational cleanliness, light formatting, and stratified on-policy `stock` `kl_only` anchors.
   - **Teacher `T2` (Long-Document & Structured Batch Localization):** 22-language multi-paragraph long documents, structured JSON/RPG/TSV batch localization, multi-turn language switching, and `stock` `kl_only` anchors.
   - **Teacher `T3` (`stock` Self):** Unmodified `Qwen/Qwen4-35B-A3B` via `disable_adapter()` for coding, math, reasoning, and long-horizon agentic execution.
2. **Stage 2 — Dense Top-K+Tail Multi-Teacher On-Policy Distillation (`refinedml-train mopd`)**:
   - Fuses `T1`, `T2`, and `T3=stock` into one student LoRA inside a single BF16 base model load using 1ms LoRA hot-swapping, **QR+SVD teacher-subspace `lora_A` initialization** (`lora_B=0`, starting bit-exact at `stock` with zero random-subspace bottleneck), **exact `(K+1)`-bucket FKL + symmetric JSD** (`1/|y|` length-normalized), strict rollout hygiene filtering (dropping `finish="length"`, budget cutoffs, protocol breaks, and loops), and `--mask-empty-think`.
   - Supports multi-round on-policy refresh (`Round 1` on `stock` rollouts → `Round 2` on `MOPD-R1` rollouts).
3. **Stage 3 — Reinforced-Verifier OAPL (`refinedml-train oapl`)**:
   - Off-policy Optimal Advantage-based Policy Optimization (`V*(x) = beta1 * log(mean(exp(r/beta1)))`, per-token `--length-norm` regression) with wrapper-stripped MetricX-24 QE + deterministic verifiers targeting real failure modes (loops/hesitation, script mixing, EN leakage, `<tool_call>` inside `<think>`, batch JSON payload/path preservation, and async-wait turn yielding). Never penalizes healthy long CoT or harmless `**Translation:**` wrappers.
4. **Hard-Gate Evaluation (`refinedml-eval`, Real-Time Streaming Loop Guard, Two-Tier `32K`/`70K` Agentic Gates & Optional Air-Gapped SWE-bench Gate)**:
   - Fast specialist/student screening profiles (`t1-fast`, `t2-fast`, `student-fast` incl. `core-hcode` auxiliary coding slice and `agentic` `hCnt`/`t2ed` diagnostics) for rapid iteration + full 18-suite & 4-way distributed Teacher-judge verification (`configs/topology-eval-full.toml`) before release.
   - Optional air-gapped **SWE-bench Verified** final coding gate (`--suites swebench --swebench-limit 50..100` or `--enable-tasks eval-swebench --var swebench_limit=50..100`): strict `--network none`, `--wall-limit 0` (turn limit 80), interleaved Qwen4 `reasoning_content` preservation, and monotonic `50–100` sample nesting (`hard50` first, then stratified `verified100`).

---

## Repository Structure

```text
qwen4-refinedml/
├── pyproject.toml                   # uv project definition, optional extras & CLI entrypoints
├── EXPERIMENT_LOG.md                # Permanent Phase 0-10 experiment record, post-mortems & R8+ research synthesis
├── .env.example                     # Portable environment configuration template
├── configs/
│   ├── train-t1-short.toml          # Stage 1 Specialist T1 recipe (short 22-lang + translit/SFX)
│   ├── train-t2-long.toml           # Stage 1 Specialist T2 recipe (long-doc + structured batch)
│   ├── topology-mopd-pipeline.toml  # Automated 3-Stage SFT -> MOPD (R1/R2) -> OAPL multi-node DAG
│   ├── topology-eval-full.toml      # Full 18-suite + 70K + Gemma-4 Teacher evaluation DAG
│   └── rclone-filter.txt            # Single-directory rclone sync filter for $REFINEDML_DATA_DIR
├── refinedml/
│   ├── config.py                    # Workspace-relative path, .env & TOML loader
│   ├── models/                      # Pydantic v2 domain models (`RefinedMLSettings`, train, scheduler & telemetry schemas)
│   ├── client.py                    # Engine-neutral OpenAI-compatible HTTP client (Student & Teacher)
│   ├── preflight.py                 # Memory/disk/dataset checks, bandwidth probe & ETA planner
│   ├── proctree.py                  # Tree-killing subprocess helper (`taskkill /T` / `killpg`)
│   ├── result_sync.py               # Cross-host pipeline rollout sync (`runs/pipeline/`), tag-scoped eval pull & teacher input push
│   ├── train/                       # Unified CLI (`cli.py`), SFT (`train_lora.py`), MOPD (`train_mopd.py`), OAPL (`train_rl.py`), rollouts (`rollout_rl.py`), verifiers (`rl_rewards.py`), `peft_targets.py`, Blackwell `adamw_bf16.py` & `triton_kernels.py`
│   ├── eval/                        # Engine-neutral eval runners (`loop_guard.py`, `agentic`, `swebench_eval.py`, `tito_probe.py`, fast profiles, `p4_qe.py`)
│   ├── teacher/                     # OpenAI-API Teacher workflows (draft, review, judge, Teacher's Eye spans)
│   ├── data/                        # Shard assembly/verification (`assemble.py`), specialist builders (`build_r6_specialists.py`, `build_r5_corpus.py`), `verifier_hardening.py`
│   ├── scheduler.py                 # Topology-agnostic work-conserving HEFT + 2-opt multi-node DAG scheduler, `--skip-tasks`, `--enable-tasks` optional gates, hot-reload guard & live rebalancer
│   ├── dashboard.py                 # Attachable in-place TUI & Web UI with Multi-Teacher 3-stage pipeline board, stock-delta progression, 4-panel SFT/MOPD/OAPL charts, Gantt & energy meter
│   └── sync.py                      # Dry-run-by-default Hugging Face Hub sync helper
├── engines/
│   ├── basalt/                      # Primary unified Student+Teacher Basalt v2 bridge (`prepare_eval.py --serve`, `serve_basalt.py`)
│   └── strata/                      # Single-round `Q8_0(W_bf16 + Δ)` GGUF PEFT merger (`merge_peft_gguf.py`)
├── data_r6/                         # Decoupled Specialist T1 & T2 corpora + disjoint validation splits
├── data_r5/                         # Shared preservation `kl_only` anchors & validation splits
├── data/                            # Held-out evaluation suites (`data/eval_suites/`) & raw source shards
├── tests/                           # Pytest suite (MOPD, OAPL rewards, scheduler/dashboard, loop guard, trainer/merge, data verification)
└── space/                           # Hugging Face Space interactive experiment dashboard
```

---

## Complete CLI & Automated Pipeline Guide (`uv`)

### 1. Environment & Dependency Setup

```bash
uv sync                  # Core CLI (preflight, data, scheduler, dashboard, engine-neutral HTTP eval)
uv sync --extra eval     # MetricX-24 QE, chrF, scoring, ibench dependencies
uv sync --extra train    # PyTorch + Transformers + PEFT training node
uv sync --extra merge    # GGUF PEFT merging (`engines/strata/merge_peft_gguf.py`)
uv sync --extra sync     # Hugging Face Hub push (`refinedml-sync --push`)

cp .env.example .env     # Configure REFINEDML_DATA_DIR, BASALT_*, and optional SSH host env vars
```

Quick health & verification checks:
```bash
uv run refinedml-train history
uv run refinedml-data verify --data-dir data_r6/t1_short_translit --eval-dir data/eval_suites --strict
uv run pytest -q
uv run ruff check refinedml tests
```

---

### 2. Automated 3-Stage MOPD + OAPL Pipeline via Scheduler (`refinedml-schedule`)

Pass `--topology <path>` explicitly (or set `REFINEDML_TOPOLOGY` in `.env`):

```bash
# Preview HEFT multi-node placement & wall-clock ETA (overlaps rollouts & fast screening with training)
uv run refinedml-schedule plan --topology configs/topology-mopd-pipeline.toml --run-name r7 --tag r7o0

# Run full end-to-end automated 3-stage pipeline (SFT T1/T2 -> MOPD R1/R2 -> OAPL -> Agentic Gate -> Scorecard)
uv run refinedml-schedule run --topology configs/topology-mopd-pipeline.toml --run-name r7 --tag r7o0

# Opt in to the optional air-gapped SWE-bench Verified final gate (50-100 samples, disabled by default):
uv run refinedml-schedule run --topology configs/topology-mopd-pipeline.toml --run-name r7 --tag r7o0 \
  --enable-tasks eval-swebench --var swebench_limit=50

# Skip already-trained specialists or override any [vars] cleanly via --var / --skip-tasks:
uv run refinedml-schedule run --topology configs/topology-mopd-pipeline.toml \
  --run-name r7 --tag r7o0 \
  --skip-tasks data-t1 --skip-tasks train-t1 --skip-tasks eval-t1-fast \
  --var mopd_lr=1.2e-5 --var oapl_beta2=1.0

# Run full 18-suite + 70K + 4-way Gemma-4 Teacher evaluation (add `--enable-tasks eval-swebench` for SWE-bench):
uv run refinedml-schedule run --topology configs/topology-eval-full.toml --run-name r7_oapl --tag r7o0
```

Cross-node artifact handling is automatic:
- `rollout` / `prompts` ↔ `mopd` / `oapl`: `result_sync.sync_pipeline_artifacts` syncs `runs/pipeline/<run_name>/*.jsonl` between rollout and training nodes automatically.
- `eval` / `gate` / `rollout`: `prepare_eval.py --sync-lora-from-env` syncs the 11.8 MB LoRA adapter, builds/reuses the stamp-cached `Q8_0(W_bf16 + Δ)` `.basalt` pack, and serves Basalt cleanly.
- `teacher` / `score`: `result_sync.sync_results_from_remote` and `push_tag_inputs_to_remote` keep shared evaluation ledgers lossless across nodes.

---

### 3. Running Individual Training Stages Manually (`refinedml-train`)

```bash
# Stage 1: Specialist Teacher SFT
uv run refinedml-train sft --config configs/train-t1-short.toml --train runs/assembled/train-r7_t1.jsonl --run-name r7_t1
uv run refinedml-train sft --config configs/train-t2-long.toml  --train runs/assembled/train-r7_t2.jsonl --run-name r7_t2

# Stage 2: Build 3-domain prompts -> collect on-policy rollouts -> Dense Top-32 MOPD (SVD teacher-subspace init)
uv run refinedml-train prompts --kind mopd --out runs/pipeline/r7/prompts_mopd.jsonl
uv run refinedml-train rollout --prompts runs/pipeline/r7/prompts_mopd.jsonl --out runs/pipeline/r7/rollouts_mopd_r1.jsonl --api http://127.0.0.1:8095/v1 --group-size 2 --workers 12 --reinforced
uv run refinedml-train mopd --run-name r7_mopd_r1 --rollouts runs/pipeline/r7/rollouts_mopd_r1.jsonl \
  --teacher-t1 runs/train/r7_t1/final --teacher-t2 runs/train/r7_t2/final --init-mode svd_teachers

# Stage 3: Build 6-slice OAPL prompts -> G=4 rollouts + wrapper-stripped MetricX-24 QE -> OAPL
uv run refinedml-train prompts --kind oapl --out runs/pipeline/r7/prompts_oapl.jsonl
uv run --extra eval refinedml-train rollout --prompts runs/pipeline/r7/prompts_oapl.jsonl --out runs/pipeline/r7/rollouts_oapl.jsonl --api http://127.0.0.1:8095/v1 --group-size 4 --workers 12 --reinforced --metricx
uv run refinedml-train oapl --run-name r7_oapl --rollouts runs/pipeline/r7/rollouts_oapl.jsonl --resume runs/train/r7_mopd_r2/final
```

---

### 4. Attachable Live Dashboards (TUI & Web UI) & Energy Meter

Attach or detach anytime without interrupting running jobs:

```bash
# Interactive Terminal TUI (keys: [1/o]Overview [2/a]Audit [3/e]Energy [4/h]History [5/t]Train [q]Quit)
uv run refinedml-schedule dashboard --topology configs/topology-mopd-pipeline.toml --kwh-rate 160 --currency KRW
uv run refinedml-dashboard watch --topology configs/topology-mopd-pipeline.toml

# Responsive Web UI (LAN-accessible on --host 0.0.0.0, native SFT / MOPD / OAPL 4-panel charts + 3-stage pipeline strip)
uv run refinedml-schedule dashboard --topology configs/topology-mopd-pipeline.toml --web --port 8765 --kwh-rate 160 --currency KRW

# Continuous background cumulative power/energy meter
uv run refinedml-schedule meter start --topology configs/topology-mopd-pipeline.toml --interval 15
uv run refinedml-schedule meter report --kwh-rate 160 --currency KRW
uv run refinedml-schedule meter stop
```

---

### 5. Evaluation Profiles & Scoring (`refinedml-eval`)

```bash
# Fast screening profiles (11-20 min)
uv run --extra eval refinedml-eval --suites t1-fast --tag r7t10 --workers 12 --student-api http://127.0.0.1:8095/v1
uv run --extra eval refinedml-eval --suites t2-fast --tag r7t20 --workers 12 --student-api http://127.0.0.1:8095/v1
uv run --extra eval refinedml-eval --suites student-fast --tag r7o0 --workers 12 --student-api http://127.0.0.1:8095/v1

# Fast & unified CPU scorecards (with MetricX-24 QE)
uv run --with torch --with transformers --with sentencepiece --with protobuf --with accelerate \
  refinedml-eval --score student-fast --tags stock,r7o0

# Optional air-gapped SWE-bench Verified final coding gate (64K ctx server, 50-100 nested samples)
uv run --extra eval refinedml-eval --suites swebench --tag r7o0 --workers 8 --swebench-limit 50 --student-api http://127.0.0.1:8095/v1
uv run --extra eval refinedml-eval --score swebench --tags stock,r7o0 --swebench-limit 50
```

---

### 6. Cross-Host Sync & Hugging Face Hub (`refinedml-sync`)

```bash
rclone sync --filter-from configs/rclone-filter.txt <src>:$REFINEDML_DATA_DIR <dst>:$REFINEDML_DATA_DIR
uv run --extra sync refinedml-sync --dry-run
```
