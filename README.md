# Qwen4-35B-A3B-RefinedML

Training, evaluation, dataset, scheduling, and release repository for **Qwen4-35B-A3B-RefinedML** — improving multilingual translation, localization, and conversation quality on unmodified `Qwen/Qwen4-35B-A3B` across **22 languages** via **2-Stage Teacher-Guided On-Policy Refinement** (`google/gemma-4-31b-it` + Stock `Qwen4` reference anchoring).

## Methodology Overview

`Qwen/Qwen4-35B-A3B` has strong coding, math, and multi-tool agentic planning, but degrades in multilingual and translation contexts (cross-script leakage, untranslated English pass-through, loanword mistransliteration, and repetition loops).

Instead of engine-level token blocking, aggressive sampling penalties, or modifying `lm_head` / recurrent `linear_attn` state dynamics, **RefinedML** uses a two-stage architecture:

1. **Stage 1 — Clean-Start KL-Anchored rsLoRA SFT (`train_lora.py`, `configs/train-r4a2-kl-sft.toml`)**:
   - Starts fresh from unmodified `stock` `Qwen/Qwen4-35B-A3B` with **`lm_head`, DeltaNet recurrence (`A_log`/`dt_bias`/`in_proj_*`/`conv1d`), and all 256 routed experts 100% frozen**. Unlocks post-recurrence `linear_attn.out_proj` (`L16..L39`), `self_attn.{q,o}_proj`, `shared_expert`, and gentle `fp32` `mlp.gate` Router LoRA (`r=4, lr_mult=0.25, L12..L39`, ~9.56M trainable params / `0.34%`).
   - **Selective Forward-KL Anchor** (`--kl-anchor 0.10 --kl-mode forward --kl-exempt-focus`) via zero-extra-VRAM `disable_adapter()` + `disable_router_lora()` anchors non-edit/CoT/agentic tokens to `stock` while letting teacher `focus`-edited spans drive multilingual fluency.
   - **Tool-Call & Code-Fence Script-Hinge Exemption** (`--exempt-tool-calls`, default `True`): prose-only answer script-ban hinge (`0.50 / 0.50`) with **100% exemption** inside `<tool_call>...</tool_call>`, inline backticks `` `...` ``, and fenced ```` ```...``` ```` blocks so non-ASCII paths and code literals are never penalized.
   - **Clean-Slate `data_r4/` Corpus Discipline**: Strictly audited, 1:1 `effort`-matched (`effort="high"` vs `effort="off"` parity, zero artificial CoT truncation, zero `val`/`eval` contamination), assembled via `refinedml-data verify --data-dir data_r4 --strict`.
2. **Stage 2 — On-Policy Preference Refinement (`build_r1_dpo.py` + `build_r2_dpo.py` + `train_dpo.py`)**:
   - Collects on-policy boundary rollouts from Stage 1 on strictly disjoint clean-room prompts with **multi-turn reasoning preserved (`with_reasoning=True`)**, strict non-empty `chosen` CoT checks (`_same_mode_think_ok`), and bidirectional length parity (`--think-length-ratio 2.0`) so Stage 2 never induces CoT brevity collapse.
   - Supports both multilingual Dual-Judge DPO (`--prompt-set r1`: deterministic Rule Gate + Gemma-4-31B-IT + Stock Qwen4 veto) and clean-room agentic hard-negative DPO (`--prompt-set r2b --accept-rule-split --skip-teacher-rescue --variance-filter`, with `--negative-pool` borrowing oracle-verified unmodified-stock rollouts and `--max-pairs-per-group` balancing families).
   - Trains 1-epoch length-normalized preference optimization (`--avg-logp --beta 2.0 --sft-weight 0.15 --router-lr-mult 0.25`) with **no artificial brevity penalty**.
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
│   ├── train-r4a2-kl-sft.toml              # Current Stage 1 clean-slate r4a2 recipe (lr=2.5e-5, KL=0.10, mask_empty_think, data_r4)
│   ├── train-r4a-kl-sft.toml               # Clean-slate r4a baseline SFT recipe
│   ├── train-r2a-kl-sft.toml               # Legacy r2a recipe
│   ├── eval-standard.toml                  # Engine-neutral evaluation defaults
│   ├── topology-spark-5090-r4-basalt.toml  # Primary reusable hardware-agnostic Basalt DAG (zero multi-suite bundles + 4-way Teacher)
│   ├── topology-spark-5090-r4a2-basalt.toml # Active r4a2 clean-slate Basalt DAG topology
│   ├── topology-spark-5090-eval-pack-basalt.toml # Reusable prebuilt `.basalt` pack full-suite evaluation DAG (zero multi-suite bundles)
│   ├── topology-single-basalt-24h.toml     # Single-node 24h loop using unified Basalt multi-model router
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
│   ├── data/                        # Dataset partitioning, assembly, clean-slate `r4` builders (`build_r4_thinking_trans.py`, `build_r4_agentic.py`), DPO builders (`build_r1_dpo.py`, `build_r2_dpo.py`), `difficulty_filter.py`, `verifier_hardening.py`
│   ├── scheduler.py                 # Controller-agnostic work-conserving HEFT + 2-opt multi-node DAG scheduler, `--skip-tasks`, hot-reload guard & live rebalancer
│   ├── dashboard.py                 # Attachable in-place TUI & scrollable 2-row Gantt Web dashboard (LAN `--host 0.0.0.0`, remote train/eval probes) + energy meter
│   └── sync.py                      # Dry-run-by-default Hugging Face Hub sync helper
├── engines/                         # Standalone server setup & zero-config lifecycle managers
│   ├── basalt/                      # Primary unified Student+Teacher Basalt v2 bridge (`prepare_eval.py --serve`, `serve_basalt.py`)
│   └── strata/                      # Universal GGUF PEFT/Router/DeltaNet merger (`merge_peft_gguf.py`); Strata serving is retired
├── model/                           # Hugging Face model sync root (`model/base/`, `model/gguf/`)
├── data_r4/                         # Audited clean-slate r4 corpus (2,329 train + 131 strictly disjoint `val-r4-*`, 0/0/0 train/val/eval contamination)
├── data/                            # Held-out evaluation suites (`data/eval_suites/`) & archived Phase 1-5 legacy shards
├── tests/                           # Pytest suite (scheduler, loop guard, r4 audit fixes, trainer upgrades, DPO, data verification)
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

Training data lives in 7 structural subdirectories under `data/` using immutable numbered shards (`00_base.jsonl`, `01_p4zh.jsonl`, `02_r1_redesign.jsonl`, ...):

```bash
# 1) Verify Pydantic schemas, README coverage, and 0/0 leakage against all 8 held-out eval suites (1,407 IDs)
uv run refinedml-data verify

# 2) Assemble full cumulative training JSONL (writes sidecar .manifest.json with SHA-256 fingerprints)
uv run refinedml-data assemble --mode full --out runs/sft-r1/train.jsonl

# Clean r2 assembly (drops legacy CoT-truncation rows & caps narrow toolbatch without mutating shards):
uv run refinedml-data assemble --mode full \
  --exclude-groups toolexit,fastexit,tooldirect,writexit,listexit,cotexit \
  --exclude-ids r1-anc-sub-yield- --cap-groups toolbatch-write=30,toolbatch-rpg=30,toolbatch-chain=15,toolbatch-script=15 \
  --out runs/assembled/train-r2a.jsonl

# Or incremental replay when continuing from an existing adapter at lower LR:
uv run refinedml-data assemble --mode replay --since 02_r1_redesign --replay-ratio 0.20 --out runs/sft-replay/train.jsonl

# 3) Run preflight hardware/memory/leakage check & wall-clock ETA plan
uv run refinedml-train --config configs/train-r2a-kl-sft.toml --train runs/assembled/train-r2a.jsonl --plan-only

# 4) Launch Stage 1 training (CPU dry-run -> 2-step GPU smoke -> full 1-epoch SFT -> 7-val + --diag)
#    r2a unlocks late `linear_attn.out_proj` + `self_attn.{q,o}_proj` + gentle `mlp.gate` Router LoRA (r=4)
#    while keeping DeltaNet recurrence (`A_log/dt_bias/in_proj/conv1d`) & 256 routed experts 100% frozen.
uv run refinedml-train --config configs/train-r2a-kl-sft.toml \
  --train runs/assembled/train-r2a.jsonl --run-name r2a
```

`refinedml-preflight` automatically checks `trained_manifest.json` against `--resume` and blocks accidental double-exposure (`>50%` row overlap) unless `--force` is passed.

---

### 3. Stage 2 — On-Policy Preference Refinement (`DPO`)

Stage 2 collects on-policy failures from Stage 1 on strictly disjoint clean-room prompts (`--prompt-set r2b` for clean-room agentic hard negatives or `--prompt-set r1` for legacy multilingual Dual-Judge), preserving multi-turn reasoning (`with_reasoning=True`) and enforcing non-empty `chosen` CoT (`_same_mode_think_ok`), then runs 1-epoch length-normalized DPO:

```bash
# 1a) r2b Clean-Room Agentic Hard-Negative Pool (58 prompts: dupescape, microbatch, verbatimpath, oscillate, eos)
#     At the trainable context length these prompts pass ~97% of rollouts, so draw enough of them (K=32) and read the
#     pass/fail split from --passk-report before judging; --rollout-seed-base draws further independent batches.
uv run python -m refinedml.data.build_r1_dpo --prompt-set r2b --build-prompts --out-dir runs/r2b_dpo
uv run python -m refinedml.data.build_r1_dpo --prompt-set r2b --sample-rollouts --rollouts-k 32 --out-dir runs/r2b_dpo --workers 8
uv run python -m refinedml.data.build_r1_dpo --prompt-set r2b --passk-report --out-dir runs/r2b_dpo

#     Prompts Stage 1 passes every time still carry a contrast: borrow oracle-verified failures from rollouts the
#     unmodified stock model drafted on the same prompts (repeat --negative-pool per batch). Same prompts (verified),
#     same rule gate, never pool-vs-pool, and every pair keeps same-mode non-empty chosen CoT. --pairs-per-prompt emits
#     several verified contrasts per prompt and --max-pairs-per-group balances the hard-negative families (own
#     on-policy contrasts first). Always audit the emitted pairs before training.
uv run python -m refinedml.data.build_r1_dpo --prompt-set r2b --sample-rollouts --rollouts-k 32 --out-dir runs/r2b_dpo_stock --workers 8
uv run python -m refinedml.data.build_r1_dpo --prompt-set r2b --judge --variance-filter --accept-rule-split --skip-teacher-rescue \
  --negative-pool runs/r2b_dpo_stock/rollouts.jsonl --pairs-per-prompt 4 --max-pairs-per-group 10 --out-dir runs/r2b_dpo --workers 4
uv run python -m refinedml.data.build_r2_dpo --audit-pairs runs/r2b_dpo/dpo_pairs.jsonl

#     One Stage 2 over several pools: the builder that runs last takes the other pools' pair files through
#     --append-pairs (a pair whose id is already present is skipped), and the merged file is audited the same way.
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --judge --variance-filter \
  --append-pairs runs/r2b_dpo/dpo_pairs.jsonl --out-dir runs/r2b_anchor --workers 4
uv run python -m refinedml.data.build_r2_dpo --audit-pairs runs/r2b_anchor/dpo_pairs.jsonl

#     Same-mode on length, too: under --avg-logp a thinking pair whose rejected reasoning is much longer than its
#     chosen reasoning rewards brevity (r2b1: medR 46 -> 16 after such an anchor was added). --max-rejected-think-ratio
#     drops those pairs from the whole merged file, appended pools included.
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --judge --variance-filter --append-pairs runs/r2b_dpo/dpo_pairs.jsonl \
  --max-rejected-think-ratio 2.0 --out-dir runs/r2b_anchor --workers 4

# 1b) Legacy r1 Multilingual Dual-Judge Pool (Rule Gate + Gemma-4 minimal edits + Stock Qwen4 veto)
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --build-prompts --out-dir runs/r1_dpo
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --sample-rollouts --out-dir runs/r1_dpo --workers 4
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --gemma-edits --out-dir runs/r1_dpo --workers 4
uv run python -m refinedml.data.build_r1_dpo --prompt-set r1 --judge --variance-filter --out-dir runs/r1_dpo --workers 4

# 2) Train 1-epoch length-normalized DPO + chosen-NLL anchor on training node (positional: weights pairs)
#    Automatically inherits Stage 1 PEFT targets + Router LoRA (scaled by --router-lr-mult 0.25):
uv run --extra train python -m refinedml.train.train_dpo \
  "$BASE_MODEL_DIR" \
  runs/r2b_dpo/dpo_pairs.jsonl \
  --resume runs/train/r2a/final \
  --out runs/train/r2b \
  --beta 2.0 --lr 2.0e-5 --router-lr-mult 0.25 --sft-weight 0.15 --avg-logp --epochs 1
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

```bash
# Inspect auto-resolved node transports (local GPU via match_gpu vs SSH vs offline)
uv run refinedml-schedule nodes --topology configs/topology-spark-5090-r4-basalt.toml

# Audit dynamic work-conserving HEFT + 2-opt placement (5-way split extra-stress + 4-way Teacher + empirical EWMA)
uv run refinedml-schedule audit --topology configs/topology-spark-5090-r4-basalt.toml
uv run refinedml-schedule audit --topology configs/topology-spark-5090-r4-basalt.toml --drop-node rtx5090
uv run refinedml-schedule audit --topology configs/topology-spark-5090-r4-basalt.toml --node-var rtx5090:vram_reserve_mib=256
uv run refinedml-schedule plan --topology configs/topology-spark-5090-r4-basalt.toml --run-name r4a

# Dynamically rebalance remaining steps if a task finishes early/late or a node drops/joins
uv run refinedml-schedule rebalance --topology configs/topology-spark-5090-r4-basalt.toml --run-name r4a --probe-live
uv run refinedml-schedule rebalance --topology configs/topology-spark-5090-r4-basalt.toml --run-name r4a --drop-node rtx5090

# Execute full DAG unattended (auto-rebalance + idle work-stealing + node-exclusive-first dispatch ON by default;
# auto-prepares Basalt packs, pushes/pulls cross-host artifacts via result_sync, tracks energy)
uv run refinedml-schedule run --topology configs/topology-spark-5090-r4-basalt.toml --run-name r4a --tag r4a0

# Evaluate any standalone prebuilt `.basalt` pack across all 14+ suites (atomic single-suite tasks + 4-way Teacher):
uv run refinedml-schedule run --topology configs/topology-spark-5090-eval-pack-basalt.toml --run-name ref --tag ref0

# Reuse the exact same evaluation DAG for Stage 2 DPO by pinning skipped tasks at t=0 and recomputing HEFT:
uv run refinedml-schedule run --topology configs/topology-spark-5090-r4-basalt.toml \
  --run-name r4b --tag r4b0 \
  --skip-tasks data-verify --skip-tasks train-s1

# Fast DAG/command smoke check (`--dry-run` returns rc=0 with no sleep so all START lines print in the same second;
# read the header table's Makespan for the real HEFT ETA):
uv run refinedml-schedule run --topology configs/topology-spark-5090-r2-basalt.toml --run-name r2b --tag r2b0 \
  --skip-tasks ensure-r2-shard --skip-tasks data-verify --skip-tasks train-s1 --dry-run

uv run refinedml-schedule timeline --run-name r2a
uv run refinedml-schedule history
```

#### B. Attachable Live Dashboards (Interactive TUI & Scrollable Web UI)

Attach or detach anytime without touching running jobs:

```bash
# Interactive in-place Terminal TUI (alternate-screen, resize-aware, zero scroll spam)
# Keys: [1/o]Overview  [2/a]Audit  [3/e]Energy  [4/h]History  [5/t]Train
#       [r]Refresh  [m]Toggle Meter  [b]Live Rebalance  [p]Pause  [+/-]kWh Rate  [q]Quit
uv run refinedml-schedule dashboard --topology configs/topology-spark-5090-r2-basalt.toml --kwh-rate 160 --currency KRW
# Standalone alias (uses `watch` subcommand):
uv run refinedml-dashboard watch --topology configs/topology-spark-5090-r2-basalt.toml

# Self-contained responsive Web UI (desktop & mobile, LAN-accessible via --host 0.0.0.0)
uv run refinedml-schedule dashboard --web --host 0.0.0.0 --port 8765 --kwh-rate 160 --currency KRW
```

**Dashboard Features:**
- **Spacious 2-Row (`Plan` + `Live`) Horizontally-Scrollable Gantt**:
  - Dedicated `PLAN` (top ghost baseline, clipped green edge on early finish, red-hatched `.gantt-plan-ov` extension on overruns) and `LIVE` (bottom progress/elapsed/overrun) tracks per node with sticky opaque node headers, work-conserving HEFT backfill (zero phantom idle holes), time-axis ruler, segmented **`Zoom: Fit | 1x | 2x`** controls, distinct red **`● Jump to NOW`** button, and automatic initial scroll focus onto `NOW`.
  - Honest per-step pace (`live_dur - plan_dur`), one-time startup-overhead ETA preservation, internal overrun hatch stripes inside `.gantt-slot`, true recomputed `CRIT` badges, `NOW - elapsed` running-bar alignment, authoritative scheduler lifecycle respect (stale markers never fake pending tasks as `done`), and sharded `insttrans` (`s1of2`/`s2of2`) live row progress tracking.
  - Persistent ground-truth multi-segment tracking (`ExecutionSegment` in `runs/schedule/migrations.json`) when a resumable step migrates mid-run across nodes (`spark [1..18] -> rtx5090 [19..30]`).
- **Persistent 4-Panel Training Metrics Trend + `eval-diag` + Calibration Strip**: Auto-detects `SFT` (`CE`, `Script-Ban`, `Selective KL`, `tok/s + LR`) vs `DPO` (`Total Loss`, `DPO/NLL`, `Reward Margin`, `Accuracy + LR`), falls back automatically to the SSH training peer (`_fetch_remote_train_run`, 30s cache) when `log.jsonl` has not been synced locally yet, preserves completed runs & prior rounds, and survives transient SSH timeouts via grace fallback.
- **Continuous Cumulative Power & Energy Metering**: Gap-capped trapezoidal Wh/kWh integration into `$REFINEDML_DATA_DIR/runs/schedule/energy.jsonl` with per-node, per-run, today, session, and electricity cost breakdown:

```bash
uv run refinedml-schedule meter start --topology configs/topology-spark-5090-r2-basalt.toml --interval 15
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
- **On-Policy Data & CoT Discipline:** Never hand-author or Gemma-draft synthetic agentic tool outputs (`build_r2_agentic.py --ensure` drafts strictly on-policy from `stock` Qwen4); always sample multi-turn DPO rollouts with `with_reasoning=True`, enforce non-empty `chosen` `<think>`, and audit every new SFT/DPO pool against **both** eval/val suites **and** prior SFT shards.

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
