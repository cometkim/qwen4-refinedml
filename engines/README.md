# Inference Engines (Basalt Primary + Strata Legacy)

Evaluation (`refinedml-eval`) and Teacher workflows (`refinedml-teacher`) are **engine-neutral**:
they communicate exclusively over standard OpenAI-compatible HTTP endpoints:

- **Student**: `STUDENT_API_BASE` (default `http://127.0.0.1:8095/v1`), `STUDENT_MODEL`
- **Teacher**: `TEACHER_API_BASE` (default `http://127.0.0.1:8085/v1`), `TEACHER_MODEL`

Neither `refinedml-eval` nor `refinedml-teacher` imports any engine library directly.
Use the standalone managers below (also wired automatically into `configs/topology-spark-5090-r2-basalt.toml`) or point the env vars at any OpenAI-compatible endpoint.

## Directory Layout

| Directory | Engine | Role |
|---|---|---|
| [`basalt/`](basalt/) | **Basalt (`0.7.3+`, Primary)** | Unified Student + Teacher Basalt v2 bridge (`prepare_eval.py`: lock-safe LoRA merge -> standalone 2-shard `.basalt` pack + optional DFlash 2 drafter -> per-worker v2 JSON config -> `--serve`; `serve_basalt.py ensure/start/stop`). Supports Windows x64 (`sm_120`), Linux ARM64 (`sm_121`), and multi-GPU single-host isolation (`--port`, `--pid-file`, `--log-file`). |
| [`strata/`](strata/) | Strata (`0.1.79+`, Legacy & GGUF Merger) | Universal PEFT/Router/DeltaNet GGUF merger (`merge_peft_gguf.py`, used by both Basalt & Strata workflows, including Unsloth fused tensor views), plus legacy Strata config/pack helpers (`prepare_eval.py`, `make_gguf_cfg.py`, `serve_strata.py`). |

## Quick Examples

### 1. Recommended — Basalt-Only Deterministic Prep & Serving (`ple-io=direct`, `--kv int8`)

Install `basalt` on `PATH` (e.g., `mise use -g github:jesdga95/basalt`) and configure `BASALT_BIN=basalt`, `BASALT_DIR`, `BASALT_SRC_GGUF`, `BASALT_CONVERT_PY`, and optional `BASALT_DFLASH2_DIR` in `.env`.
All `runs/...` paths resolve through `$REFINEDML_DATA_DIR`, cache packs via SHA-256 stamps, and use a cross-platform lockfile so multiple GPUs on one host safely share one `.basalt` pack:

```bash
# High-bandwidth discrete 32 GB GPU (e.g. RTX 5090): batch-optimal `spec=0, max-running=12`, short suites `workers=6`
uv run --extra merge python engines/basalt/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --sync-lora-from-env SPARK_SSH_HOST \
  --ctx 32768 --kv int8 --vram-reserve-mib 256 --max-running 12 --spec 0 --gpu 1 --serve

# Bandwidth-bound 128 GB UMA ARM64 (e.g. DGX Spark GB10): DFlash 2 drafter wins across c=1..12; UMA requires reserve>=4096
uv run --extra merge python engines/basalt/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --suffix -spark \
  --ctx 32768 --extra-ctx 98304 --kv int8 --vram-reserve-mib 4096 \
  --max-running 12 --extra-max-running 2 --spec 8 --drafter dflash2 --gpu 0 --host 0.0.0.0 --serve

# Teacher (Gemma-4-31B-IT on :8085)
uv run python engines/basalt/serve_basalt.py ensure --config "$BASALT_JUDGE_CONFIG" --port 8085
uv run refinedml-teacher health
uv run python engines/basalt/serve_basalt.py stop
```

#### Empirically Tuned Per-Host Basalt Defaults (`UD-Q4_K_XL`, `kv=int8`, `ple-io=direct`)

| Hardware Class (`node_type`) | `vram-reserve-mib` | `max-running` | Drafter (`spec`) | Workers (long / short) | Measured Throughput |
|---|---:|---:|---|---|---|
| `blackwell-32g` (32 GB discrete) | `512` (override `0`–`256` on eGPU) | `12` | `spec=0` (batch) / `dflash2` (c=1–4) | `12` / `6` | `290–302 t/s` (`c=1`), `800–932 t/s` (`c=8–16`) |
| `blackwell-24g` (24 GB laptop GPU) | `512` | `6` | `dflash2` (`spec=8`) | `6` / `6` | Short/medium evals alongside sibling GPU |
| `uma-128g` (128 GB UMA ARM64) | `4096` (required on iGPU) | `12` (32K) / `2` (96K) | `dflash2` (`spec=8`) | `12` / `8` | `82.6 t/s` (`c=1`), `218.1 t/s` (`c=12`) |

> **Short-reply concurrency note:** Suites with short replies (12–20 tokens) and uncached prompts (`sandglass`, `meme`) suffer prefill serialization if concurrency is set too high on PCIe/eGPU links (`workers=6` avoids prefill thrashing; long-output suites like `insttrans`, `core`, `pfgen` scale cleanly to `workers=12`).

### 2. Universal GGUF LoRA Merger (`merge_peft_gguf.py`)

Used automatically by `engines/basalt/prepare_eval.py` (and Strata). Reads `adapter_config.json` (`rank_pattern`, `alpha_pattern`, `use_rslora`), resolves Qwen4 DeltaNet `16×2` V-head permutations, expands Unsloth fused tensor views (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), merges `mlp.gate` Router LoRA losslessly in `F32`, and self-verifies every tensor against BF16:

```bash
uv run --extra merge python engines/strata/merge_peft_gguf.py \
  --lora runs/train/r2a/final \
  --weights "$BASE_MODEL_DIR" \
  --src-trunk "$BASALT_SRC_GGUF" \
  --out-trunk runs/engines/qwen4-r2a0-00001-of-00002.gguf \
  --check-only
```

### 3. Legacy Strata Lifecycle (`engines/strata/`)

Kept for reproducing earlier Strata runs (`configs/topology-spark-5090-r2.toml`):

```bash
uv run --extra merge python engines/strata/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --sync-lora-from-env SPARK_SSH_HOST --ctx 32768 --kv int8 --gpu 1
uv run python engines/strata/serve_strata.py ensure --config runs/engines/strata-r2a0.json --parallel 6 --port 8095
uv run python engines/strata/serve_strata.py stop
```

### 4. Any External OpenAI-Compatible Endpoint

Because `refinedml-eval` and `refinedml-teacher` speak standard OpenAI HTTP, you can also target any external server directly without using `engines/`:

```bash
export STUDENT_API_BASE="http://<inference-host>:8000/v1"
export STUDENT_MODEL="Qwen4-35B-A3B-RefinedML"
export TEACHER_API_BASE="http://<teacher-host>:8001/v1"
export TEACHER_MODEL="google/gemma-4-31b-it"
uv run refinedml-eval --health
```
