# Qwen4-35B-A3B-RefinedML

Training, evaluation, dataset, scheduling, and release repository for **Qwen4-35B-A3B-RefinedML** — improving multilingual translation, localization, and conversation quality on unmodified `Qwen/Qwen4-35B-A3B` across **22 languages** via **2-Stage Teacher-Guided On-Policy Refinement** (`google/gemma-4-31b-it` + Stock `Qwen4` reference anchoring).

## Methodology Overview

`Qwen/Qwen4-35B-A3B` has strong coding, math, and multi-tool agentic planning, but degrades in multilingual and translation contexts (cross-script leakage, untranslated English pass-through, loanword mistransliteration, and repetition loops).

Instead of engine-level token blocking, aggressive sampling penalties, or modifying `lm_head` / recurrent `linear_attn` state dynamics, **RefinedML** uses a two-stage architecture:

1. **Stage 1 — Clean-Start Multilingual KL-SFT + Stratified On-Policy Preservation KL (`train_lora.py`, `configs/train-r5a-kl-sft.toml`)**:
   - Starts fresh from unmodified `stock` `Qwen/Qwen4-35B-A3B` with strict parameter isolation: **ONLY `self_attn.o_proj` (10 full-attn layers) + `mlp.shared_expert.{gate,up,down}_proj` (40 layers)** are trained (`linear_attn.*`, `self_attn.{q,k,v,indexer}`, `PLE`, `hc_*`, `mlp.gate`, all 256 routed experts, and `lm_head` stay **100% frozen**).
   - **Selective Forward-KL Anchor + Decoupled `<think>` CE** (`--kl-anchor 0.10 --kl-mode forward --kl-exempt-focus --think-ce-weight 0.05`) anchors `<think>` (`kl_think = 1.0`) and non-edit spans to `stock`, while opening + `at_end` (`<|im_end|>`) `focus` pairs drive clean, preamble-free, note-free multilingual output.
   - **Stratified On-Policy `kl_only` Preservation Anchors** (`--kl-only-weight 0.50 --kl-only-per-step 1`): injects 100% on-policy unmodified `stock` rollouts (real coding, math, reasoning, and `xhigh`/`high` multi-turn agentic tool use) as dedicated `CE=0, script_ban=OFF` forward-KL passes into every supervised optimizer step.
   - **Single-Round `Q8_0(W_bf16 + Δ)` GGUF Merge (`engines/strata/merge_peft_gguf.py --base-source auto`)**: eliminates `Q8_0` dead-zone attenuation on small LoRA deltas via natural unbiased dithering against exact HF BF16 weights (`0 MB` overhead, 100% compatible with unmodified Basalt `v0.11.0`).
2. **Stage 2 — Optional On-Policy Preference Refinement (`train_dpo.py`)**:
   - Length-normalized preference optimization (`--avg-logp --beta 2.0 --sft-weight 0.15`) with strict bidirectional `<think>` length parity and zero artificial brevity penalty.
3. **Hard-Gate Evaluation (`refinedml-eval`, Real-Time Streaming Loop Guard & Two-Tier `32K`/`70K` Agentic Gates)**:
   - Evaluates 14+ held-out suites — **zero multi-suite bundles** in active Basalt DAG templates (`core` 1,106 tasks, individually distributable `euro6` / `toolbatch` / `translit` / `rpgbatch` / `cotstress` / `humaneval` / `mmlu` / `gsm8k`, `pfgen-a/b`, `ja-clean pp15/pp0`, `Index-Translate-bench` `InstTrans-a/b` / `MEME` / `Sandglass`, `MetricX-24`, 4-way distributed `Gemma-4 Judge` & `Teacher's Eye 300`) plus Two-Tier clean-room multilingual coding-agent gates (`agentic` 33-task 32K w/ `medR >= 45` floor + `agentic-70k` 6-task 70K + `p4_loop_diag.py --ctx 64k`) before any release.
   - **Real-Time SSE Streaming Loop-Abort Guard (`refinedml/eval/loop_guard.py`)**: Enabled by default (`REFINEDML_STREAM_LOOP_GUARD=1`); watches streamed `think`, `answer`, and `tool_calls.arguments` deltas and closes the HTTP socket immediately on confirmed degenerate repetition/hesitation/syllable/collapse loops (`finish="loop_abort"`, `0` false positives across 1,679 clean reference runs) so a single looping sample fails cleanly in seconds instead of stalling an eval task for minutes.

---

## Repository Structure

```text
qwen4-refinedml/
├── pyproject.toml                   # uv project definition, optional extras & CLI entrypoints
├── EXPERIMENT_LOG.md                # Permanent Phase 0-4 experiment record, post-mortems & exploration backlog
├── .env.example                     # Portable environment configuration template
├── configs/
│   ├── train-r5a-kl-sft.toml               # Clean-slate r5a multilingual SFT + stratified stock kl_only recipe
│   ├── eval-standard.toml                  # Engine-neutral evaluation defaults
│   ├── topology-spark-5090-basalt.toml     # Parameterized multi-node Basalt train/eval DAG (atomic evals + 4-way Teacher)
│   ├── topology-spark-5090-eval-pack-basalt.toml # Reusable prebuilt `.basalt` pack full-suite evaluation DAG
│   └── rclone-filter.txt                   # Single-directory rclone sync filter for $REFINEDML_DATA_DIR
├── refinedml/
│   ├── config.py                    # Workspace-relative path, .env & TOML loader
│   ├── models/                      # Pydantic v2 domain models (`RefinedMLSettings`, scheduler & telemetry schemas)
│   ├── client.py                    # Engine-neutral OpenAI-compatible HTTP client (Student & Teacher)
│   ├── preflight.py                 # Memory/disk/dataset checks, bandwidth probe & ETA planner
│   ├── proctree.py                  # Tree-killing subprocess helper (`taskkill /T` / `killpg`) preventing Windows pipe-drain hangs
│   ├── result_sync.py               # Automatic bidirectional pre-dispatch input push & lossless tag-scoped post-completion result pull
│   ├── train/                       # Stage 1 KL-SFT (`train_lora.py`), Stage 2 DPO (`train_dpo.py`), Blackwell `adamw_bf16.py` & `triton_kernels.py`, `router_lora.py`
│   ├── eval/                        # Engine-neutral eval runners (`loop_guard.py` SSE abort, `agentic`, `tito_probe.py`, sharded `pfgen`/`jaclean`/`ibench`, `gsm8k`, `p4_qe.py`)
│   ├── teacher/                     # OpenAI-API Teacher workflows (draft, review, judge, Teacher's Eye spans)
│   ├── data/                        # Dataset partitioning, assembly, `build_r5_corpus.py`, `difficulty_filter.py`, `verifier_hardening.py`
│   ├── scheduler.py                 # Topology-agnostic work-conserving HEFT + 2-opt multi-node DAG scheduler, `--skip-tasks`, hot-reload guard & live rebalancer
│   ├── dashboard.py                 # Attachable in-place TUI & scrollable 2-row Gantt Web dashboard (LAN `--host 0.0.0.0`, remote train/eval probes) + energy meter
│   └── sync.py                      # Dry-run-by-default Hugging Face Hub sync helper
├── engines/                         # Standalone server setup & zero-config lifecycle managers
│   ├── basalt/                      # Primary unified Student+Teacher Basalt v2 bridge (`prepare_eval.py --serve`, `serve_basalt.py`)
│   └── strata/                      # Universal GGUF PEFT/Router/DeltaNet merger (`merge_peft_gguf.py` w/ `--base-source auto`)
├── model/                           # Hugging Face model sync root (`model/base/`, `model/gguf/`)
├── data_r5/                         # Clean-slate balanced 22-language corpus + on-policy `stock` `kl_only` preservation anchors + disjoint `val-r5-*`
├── data/                            # Held-out evaluation suites (`data/eval_suites/`) & archived legacy shards
├── tests/                           # Pytest suite (synthetic-topology scheduler tests, loop guard, trainer/merge invariants, DPO, data verification)
└── space/                           # Hugging Face Space interactive experiment dashboard
```

---

## Complete Pipeline Usage Guide (`uv`)

### 1. Environment & Dependency Setup

```bash
# Core CLI (preflight, data verify/assemble, scheduler, dashboards, engine-neutral HTTP eval)
uv sync

# Add extras based on node role:
uv sync --extra eval     # MetricX-24 QE, chrF, scoring, ibench dependencies
uv sync --extra train    # PyTorch + Transformers + PEFT training node
uv sync --extra merge    # GGUF PEFT + Router LoRA merging (`engines/strata/merge_peft_gguf.py`)
uv sync --extra sync     # Hugging Face Hub push (`refinedml-sync --push`)
```

> **GPU Training Acceleration (Blackwell SM120/SM121 / GB10 / Ampere+):**
> - Installing `flash-linear-attention`, `fla-core`, `einops`, and `triton>=3.9` (`TRITON_DEFAULT_FP_FUSION=1`) enables DeltaNet Triton kernels (`~2×` baseline speedup, `0` OOMs).
> - Built-in Blackwell SM120/SM121 optimizations (`--blackwell-fuse`, `--triton-grouped-mm`, `--fla-conv1d`, `--optimizer auto|adamw_bf16`, `--lora-dtype fp32|bf16`, `--tito-probe`): one-shot `precompute_live_rows()` eliminates per-layer `aten::nonzero` sync stalls, persistent zero-sync `TritonFrozenGroupedMM` replaces PyTorch's SM121 CPU-loop fallback, selective `torch.compile(dynamic=True)` fuses 4-stream `mHC`/`RMSNorm`, `--fla-conv1d` routes the DeltaNet causal conv1d through `fla.modules.causal_conv1d` instead of the `F.conv1d` reference fallback (`+9.4%` SFT / `+3.1%` DPO optimizer steps on GB10, parity-tested in `tests/test_fla_causal_conv1d.py`), `fp32_router` prevents BF16 small-LR stall, and `AdamWBF16` provides 256-tensor fused stochastic-rounding updates on SM90/SM100/SM120/SM121.

Copy `.env.example` to `.env` (never commit `.env`):
```bash
cp .env.example .env
```
Key `.env` variables:
- `REFINEDML_DATA_DIR`: Single host-agnostic root for `runs/`, `model/` staging, and telemetry (defaults to repo root when unset; point to a secondary drive on split-disk hosts).
- `BASALT_BIN`, `BASALT_DIR`, `BASALT_SRC_GGUF`, `BASALT_CONVERT_PY`, `BASALT_DFLASH2_DIR`, `BASALT_TEACHER_PACK`, `BASALT_CONFIG`: Primary **Basalt v2** pack builder and serving config (both Student & Teacher run on Basalt; Strata serving is retired). `BASALT_BASE_PACK` is optional — when unset, `prepare_eval.py` builds standalone `--no-vision` `.basalt` packs directly from `BASALT_SRC_GGUF`.
- `SPARK_SSH_HOST`, `RTX5090_SSH_HOST` (or custom `ssh_host_env` keys referenced by your topology TOML): Enables multi-node SSH orchestration, LoRA `scp` sync (`--sync-lora-from-env`), and telemetry. Note: these are intentionally dynamic `.env` keys (not hardcoded `RefinedMLSettings` fields) so topologies can define arbitrary hosts; `scheduler.py`, `dashboard.py`, and `engines/basalt/prepare_eval.py` all automatically fall back to `.env` even when the OS process environment is bare.

```bash
# Check unified training history, dataset integrity, tests & lint from any host
uv run refinedml-train --history
uv run refinedml-data verify
uv run pytest -q
uv run ruff check refinedml engines tests; uv run ty check
```

---

### 2. Stage 1 — Dataset Verification, Assembly & Clean-Start KL-rsLoRA SFT

Training data lives in 7 structural subdirectories under a data root (e.g. `data_r5/`):

```bash
# 1) Verify Pydantic schemas, README coverage, and 0/0/0 leakage against held-out eval & validation suites
uv run refinedml-data verify --data-dir data_r5 --eval-dir data/eval_suites --strict

# 2) Assemble full training JSONL (writes sidecar .manifest.json with SHA-256 fingerprints)
uv run refinedml-data assemble --data-dir data_r5 --mode full --out runs/assembled/train-r5a.jsonl

# 3) Run preflight hardware/memory/leakage check & wall-clock ETA plan (explicit --config or REFINEDML_TRAIN_CONFIG)
uv run refinedml-train --config configs/train-r5a-kl-sft.toml --train runs/assembled/train-r5a.jsonl --plan-only

# 4) Launch Stage 1 training (CPU dry-run -> 2-step GPU smoke -> full 1-epoch SFT -> val + --diag)
uv run refinedml-train --config configs/train-r5a-kl-sft.toml \
  --train runs/assembled/train-r5a.jsonl --run-name r5a
```

`refinedml-preflight` automatically checks `trained_manifest.json` against `--resume` and blocks accidental double-exposure (`>50%` row overlap) unless `--force` is passed.

---

### 3. Stage 2 — Optional On-Policy Preference Refinement (`DPO`)

```bash
uv run --extra train python -m refinedml.train.train_dpo \
  "$BASE_MODEL_DIR" \
  runs/dpo/dpo_pairs.jsonl \
  --resume runs/train/r5a/final \
  --out runs/train/r5b \
  --beta 2.0 --lr 2.0e-5 --sft-weight 0.15 --avg-logp --epochs 1
```

---

### 4. GGUF Merging & Basalt-Only Engine Lifecycle (`engines/basalt/`)

`refinedml-eval` and `refinedml-teacher` are strictly engine-neutral OpenAI HTTP clients (`STUDENT_API_BASE`, `TEACHER_API_BASE`). **Basalt v2 is the sole active serving engine** on both Windows x64 (RTX 5090) and Linux ARM64 (DGX Spark); `engines/strata/merge_peft_gguf.py` stays only as the GGUF merger called internally by `engines/basalt/prepare_eval.py` (full details in [`engines/README.md`](engines/README.md)).

**Where `.basalt` packs live (host-agnostic layout):**
- **Student packs (any eval node):** Auto-built and stamp-cached in **`$REFINEDML_DATA_DIR/runs/engines/qwen4-<tag>.basalt`** (defaults to `<repo>/runs/engines/` when `REFINEDML_DATA_DIR` is unset). Avoid transferring large `.basalt` packs across hosts — `prepare_eval.py` builds them locally from `BASALT_SRC_GGUF` + `--lora` (or `--lora` omitted for `stock`) in standalone `--no-vision` mode.
- **Teacher packs (judge nodes only):** Configured via `BASALT_TEACHER_PACK` / `BASALT_CONFIG` (typically under `$BASALT_DIR/models/`). Student-only worker nodes leave `$BASALT_DIR/models/` empty.

```bash
# Deterministic Basalt v2 pack build (merge PEFT/Router LoRA -> GGUF -> .basalt, lock-safe & stamp-cached) + serve:
uv run --extra merge python engines/basalt/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --sync-lora-from-env SPARK_SSH_HOST \
  --suffix -rtx5090 --ctx 32768 --kv int8 --max-running 16 --spec 0 --gpu 1 --port 8095 --serve

# Stock pack build on any host (omit --lora; converts directly from BASALT_SRC_GGUF):
uv run --extra merge python engines/basalt/prepare_eval.py \
  --tag stock --suffix -spark-96k --ctx 98304 --kv int8 --max-running 2 --spec 8 --drafter dflash2 --gpu 0 --port 8095 --serve

# Teacher Gemma-4 Basalt ensure / health / clean stop:
uv run python engines/basalt/serve_basalt.py ensure --config "$BASALT_CONFIG" --port 8085
uv run refinedml-eval --health
uv run python engines/basalt/serve_basalt.py stop --port 8095
uv run python engines/basalt/serve_basalt.py stop --port 8085
```

---

### 5. Evaluation Suites, 4-Shard Parallel Eval & Scoring

```bash
# 1) Mandatory pre-deploy multilingual coding-agent gates (with --preserve-thinking TITO carry & --audit-verifiers)
#    Audit oracle 100% pass / 0% adversarial shortcut leaks before running:
uv run python refinedml/eval/scripts/p4_agentic_eval.py --audit-verifiers --suite 32k
uv run python refinedml/eval/scripts/p4_agentic_eval.py --audit-verifiers --suite 70k
#    Tier 1 (32K fast gate, 33 multilingual tasks: EN/KO/JA/DE·Cyrillic, RTX 5090 ~2.5m)
uv run --extra eval refinedml-eval --suites agentic --tag r2a0 --workers 4
#    Tier 2 (68K-70K true long-horizon gate, 6 multilingual tasks, Spark >=96K ctx ~6m)
uv run --extra eval refinedml-eval --suites agentic-70k --tag r2a0 --workers 2

# 2) Core (1,106 tasks) + 5 independently distributable extra stress suites
#    Real-time SSE streaming loop-abort guard is enabled by default (`REFINEDML_STREAM_LOOP_GUARD=1`; set `=0` for raw uncut forensic traces)
uv run --extra eval refinedml-eval --suites core --tag r4a20 --workers 12
uv run --extra eval refinedml-eval --suites euro6 --tag r4a20 --workers 12
uv run --extra eval refinedml-eval --suites toolbatch --tag r4a20 --workers 12
uv run --extra eval refinedml-eval --suites translit --tag r4a20 --workers 12
uv run --extra eval refinedml-eval --suites rpgbatch --tag r4a20 --workers 12
uv run --extra eval refinedml-eval --suites cotstress --tag r4a20 --workers 12

# 3) Sharded Japanese benchmarks (run across 2 nodes in parallel or single node)
uv run --extra eval refinedml-eval --suites pfgen-a --tag r1b0 --workers 4       # trials 1..15
uv run --extra eval refinedml-eval --suites pfgen-b --tag r1b0 --workers 4       # trials 16..30
uv run --extra eval refinedml-eval --suites jaclean-pp15 --tag r1b0 --workers 4  # presence_penalty=1.5
uv run --extra eval refinedml-eval --suites jaclean-pp0 --tag r1b0 --workers 4   # presence_penalty=0.0

# Or multi-endpoint work-stealing on pfgen/jaclean directly:
uv run --extra eval refinedml-eval --suites pfgen,jaclean --tag r1b0 --workers 6 \
  --student-api http://127.0.0.1:8095/v1,http://<secondary-node>:8095/v1

# 4) Index-Translate-bench (non-thinking default recipe -nd: InstTrans 600 + MEME 1,200 + Sandglass 3,600)
uv run --extra eval refinedml-eval --suites ibench --tag r1b0 --workers 6

# 5) MetricX-24 QE (CPU), Gemma-4 Judge (146), Teacher's Eye (300) & MEME-1200 Judge
uv run --with torch --with transformers --with sentencepiece --with protobuf --with accelerate \
  refinedml-eval --score metricx --tags r1b0
uv run --extra eval refinedml-teacher judge --tags r1b0 --workers 4
uv run --extra eval refinedml-teacher spans --tags r1b0 --limit 300 --workers 4
uv run --extra eval refinedml-eval --score meme-judge --tags r1b0 --workers 4

# 6) Unified v2 scorecard (incl. ibench) + paired McNemar significance test (CPU)
uv run --extra eval refinedml-eval --score goals,agentic,euro6,toolbatch,translit,rpgbatch,cotstress,pfgen,ibench \
  --tags stock,v21gl0,p4zeh0,p4zfh0,p4zgh0,r1a0,r1b0
uv run --extra eval refinedml-eval --score paired --tags r1a0,r1b0

# 7) Multilingual long-context loop, verbatim-path & MoE Router lock-in diagnostic
#    Supports --ctx 11k (fast ~11K) or --ctx 64k (true ~68K-70K Spark stress) + test-time k=16 Eq. 4 check.
#    --chunk 2048 prefills in slices so a ~68K probe fits on a 128 GB Spark; the DAG runs it with allow_fail.
uv run python refinedml/eval/scripts/p4_loop_diag.py --weights "$BASE_MODEL_DIR" --adapter runs/train/r2a/final --ctx 64k --test-k16 --rollout --chunk 2048
```

---

### 6. Automated Multi-Node Scheduler, Live Dashboards (TUI & Web) & Energy Meter

`refinedml-schedule` and `refinedml-dashboard` automate full multi-node train + merge + 4-shard eval + judge + scorecard pipelines across **mutable GPU topologies** (controller-agnostic, hot-reloadable TOML, automatic HEFT + 2-opt optimization, zero-config `ensure` engine lifecycle inside task commands, and primary-host `score-summary` pinning):

#### A. Scheduling, Placement Audit & Unattended Execution

Pass `--topology <path>` explicitly (or set `REFINEDML_TOPOLOGY` in `.env`; the scheduler never assumes a hardcoded topology):

```bash
# Inspect auto-resolved node transports (local GPU via match_gpu vs SSH vs offline)
uv run refinedml-schedule nodes --topology configs/topology-spark-5090-basalt.toml

# Audit dynamic work-conserving HEFT + 2-opt placement (atomic single-suite evals + 4-way Teacher + empirical EWMA)
uv run refinedml-schedule audit --topology configs/topology-spark-5090-basalt.toml
uv run refinedml-schedule audit --topology configs/topology-spark-5090-basalt.toml --drop-node rtx5090
uv run refinedml-schedule audit --topology configs/topology-spark-5090-basalt.toml --node-var rtx5090:vram_reserve_mib=256
uv run refinedml-schedule plan --topology configs/topology-spark-5090-basalt.toml --run-name r5a

# Dynamically rebalance remaining steps if a task finishes early/late or a node drops/joins
uv run refinedml-schedule rebalance --topology configs/topology-spark-5090-basalt.toml --run-name r5a --probe-live
uv run refinedml-schedule rebalance --topology configs/topology-spark-5090-basalt.toml --run-name r5a --drop-node rtx5090

# Execute full DAG unattended (auto-rebalance + idle work-stealing + node-exclusive-first dispatch ON by default)
uv run refinedml-schedule run --topology configs/topology-spark-5090-basalt.toml --run-name r5a --tag r5a0

# Evaluate any standalone prebuilt `.basalt` pack across all 14+ suites (atomic single-suite tasks + 4-way Teacher):
uv run refinedml-schedule run --topology configs/topology-spark-5090-eval-pack-basalt.toml --run-name ref --tag ref0

# Reuse the exact same evaluation DAG for Stage 2 by pinning skipped tasks at t=0 and recomputing HEFT:
uv run refinedml-schedule run --topology configs/topology-spark-5090-basalt.toml \
  --run-name r5b --tag r5b0 --skip-tasks data-verify --skip-tasks train-s1

# Fast DAG/command smoke check (`--dry-run` returns rc=0 with no sleep so all START lines print in the same second;
# read the header table's Makespan for the real HEFT ETA):
uv run refinedml-schedule run --topology configs/topology-spark-5090-basalt.toml --run-name r5a --tag r5a0 --dry-run

uv run refinedml-schedule timeline --run-name r5a
uv run refinedml-schedule history
```

#### B. Attachable Live Dashboards (Interactive TUI & Scrollable Web UI)

Attach or detach anytime without touching running jobs:

```bash
# Interactive in-place Terminal TUI (alternate-screen, resize-aware, zero scroll spam)
# Keys: [1/o]Overview  [2/a]Audit  [3/e]Energy  [4/h]History  [5/t]Train
#       [r]Refresh  [m]Toggle Meter  [b]Live Rebalance  [p]Pause  [+/-]kWh Rate  [q]Quit
uv run refinedml-schedule dashboard --topology configs/topology-spark-5090-basalt.toml --kwh-rate 160 --currency KRW
# Standalone alias (uses `watch` subcommand):
uv run refinedml-dashboard watch --topology configs/topology-spark-5090-basalt.toml

# Self-contained responsive Web UI (desktop & mobile, LAN-accessible via default --host 0.0.0.0)
uv run refinedml-schedule dashboard --topology configs/topology-spark-5090-basalt.toml --web --port 8765 --kwh-rate 160 --currency KRW
```

**Dashboard Features:**
- **Spacious 2-Row (`Plan` + `Live`) Horizontally-Scrollable Gantt**:
  - Dedicated `PLAN` (top ghost baseline, clipped green edge on early finish, red-hatched `.gantt-plan-ov` extension on overruns) and `LIVE` (bottom progress/elapsed/overrun) tracks per node with sticky opaque node headers, work-conserving HEFT backfill (zero phantom idle holes), time-axis ruler, segmented **`Zoom: Fit | 1x | 2x`** controls, distinct red **`● Jump to NOW`** button, and automatic initial scroll focus onto `NOW`.
  - Honest per-step pace (`live_dur - plan_dur`), one-time startup-overhead ETA preservation, internal overrun hatch stripes inside `.gantt-slot`, true recomputed `CRIT` badges, `NOW - elapsed` running-bar alignment, authoritative scheduler lifecycle respect (stale markers never fake pending tasks as `done`), and sharded `insttrans` (`s1of2`/`s2of2`) live row progress tracking.
  - Persistent ground-truth multi-segment tracking (`ExecutionSegment` in `runs/schedule/migrations.json`) when a resumable step migrates mid-run across nodes (`spark [1..18] -> rtx5090 [19..30]`).
- **Persistent 4-Panel Training Metrics Trend + `eval-diag` + Calibration Strip**: Auto-detects `SFT` (`CE`, `Script-Ban`, `Selective KL`, `tok/s + LR`) vs `DPO` (`Total Loss`, `DPO/NLL`, `Reward Margin`, `Accuracy + LR`), falls back automatically to the SSH training peer (`_fetch_remote_train_run`, 30s cache) when `log.jsonl` has not been synced locally yet, preserves completed runs & prior rounds, and survives transient SSH timeouts via grace fallback.
- **Continuous Cumulative Power & Energy Metering**: Gap-capped trapezoidal Wh/kWh integration into `$REFINEDML_DATA_DIR/runs/schedule/energy.jsonl` with per-node, per-run, today, session, and electricity cost breakdown:

```bash
uv run refinedml-schedule meter start --topology configs/topology-spark-5090-basalt.toml --interval 15
uv run refinedml-schedule meter status
uv run refinedml-schedule meter report --kwh-rate 160 --currency KRW
uv run refinedml-schedule meter stop
```

#### C. Operational Guardrails (Avoid Recurring Multi-Host Pitfalls)

- **Windows Detached Launch:** Never run multi-hour `refinedml-schedule run` or `refinedml-dashboard` foregrounded inside a time-limited agent shell (command timeout kills the DAG mid-flight with exit `-1` / `4294967295`). Launch detached via hidden WMI (`Win32_Process.Create` with `Win32_ProcessStartup.ShowWindow = 0`, zero blank console popups) redirecting stdout/stderr into `$REFINEDML_DATA_DIR\runs\schedule\`. When restarting the Web Dashboard (`--host 0.0.0.0 --port 8765`), filter process lookups strictly by port `8765` listener / non-shell worker PIDs (`$_.ProcessId -ne $PID -and $_.Name -notmatch 'powershell|pwsh|cmd'`) so the active DAG scheduler is never interrupted.
- **Topology Hot-Reload Safety:** Never rename or delete task IDs in a topology TOML file that is actively used by a live `refinedml-schedule run` process; `scheduler.py` also guards against incompatible mid-run task-graph edits automatically.
- **Windows Native OpenSSH vs Git Bash:** Always use `%SystemRoot%\System32\OpenSSH\ssh.exe` (and `scp.exe`). Git Bash / MSYS2 `ssh.exe` fails on Windows `Include` paths in `~/.ssh/config` with `Permission denied (publickey,password)`.
- **Remote Login Shells (`zsh` / non-interactive SSH):** When running one-liners over `ssh <host> '...'`, avoid unquoted `|`, `()`, or glob patterns (`*`) that `zsh` rejects (`no matches found` / `parse error`); quote regexes/globs or wrap complex remote commands in `bash -lc '...'`, and include `export PATH="$HOME/.local/bin:$PATH"` for `uv`.
- **`.env` vs Bare `os.environ`:** `pydantic-settings` reads `.env` without mutating `os.environ`, and dynamic host keys like `SPARK_SSH_HOST` live in `.env` (not as fixed `RefinedMLSettings` fields). Both `refinedml-schedule` and `engines/basalt/prepare_eval.py --sync-lora-from-env` fall back to `_read_dotenv_var()` automatically — a bare `os.environ` is normal.
- **On-Policy Preservation Discipline:** Never synthesize agentic tool outputs off-policy; draft preservation anchors strictly on-policy from unmodified `stock` (`kl_only: true`), enforce 1:1 `effort` parity (`high`↔`high`, `xhigh`↔`xhigh`, `off`↔`off`), and verify `0/0/0` overlap against all held-out eval, validation, and external benchmark pools before training.

---

### 7. Cross-Host Synchronization & Hugging Face Hub (`refinedml-sync`)

Mirror all host-agnostic runtime data (`runs/`, `model/` staging) between machines in one command:
```bash
rclone sync --filter-from configs/rclone-filter.txt <src>:$REFINEDML_DATA_DIR <dst>:$REFINEDML_DATA_DIR
```

Hugging Face Hub sync targets (strictly dry-run unless `--push` is passed):
- **`model/base/`** (`cometkim/Qwen4-35B-A3B-RefinedML`): canonical merged BF16 root + `lora/` + immutable `checkpoints/<name>/` archive + SHA-256 manifest.
- **`model/gguf/`** (`cometkim/Qwen4-35B-A3B-RefinedML-GGUF`): curated 7-tier `IQ2_XS..BF16` set (PLE kept at `Q8_0`/`BF16`).
- **`space/`** (`cometkim/qwen4-multilingual-report`): interactive experiment report (`space/index.html`).

```bash
uv run refinedml-sync verify
uv run refinedml-sync sync all                                              # dry-run preview
uv run --extra sync refinedml-sync sync space --push --message "Update report"
# Model repo pushes require explicit release approval:
# uv run --extra sync refinedml-sync sync base --include-weights --push --message "Promote <ckpt>"
# uv run --extra sync refinedml-sync sync gguf --include-weights --prune-old-gguf --push --message "Update GGUF"
```

---

## License

- Recipe code & clean-room synthetic datasets: **Apache-2.0**
- Base model weights (`Qwen/Qwen4-35B-A3B`) and Teacher model (`google/gemma-4-31b-it`): subject to their respective upstream licenses.
