# Inference Engines (Standalone Setup & Zero-Config Lifecycle Managers)

Evaluation (`refinedml-eval`) and Teacher workflows (`refinedml-teacher`) are **strictly engine-neutral**:
they communicate exclusively over standard OpenAI-compatible HTTP endpoints:

- **Student**: `STUDENT_API_BASE` (default `http://127.0.0.1:8095/v1`), `STUDENT_MODEL`
- **Teacher**: `TEACHER_API_BASE` (default `http://127.0.0.1:8085/v1`), `TEACHER_MODEL`

Neither `refinedml-eval` nor `refinedml-teacher` imports any engine library directly.
Use the standalone managers below (also wired automatically into `configs/topology-spark-5090.toml` and `configs/topology-spark-5090-r2.toml` via `ensure`) or point the env vars at any OpenAI-compatible server.

## Directory Layout

| Directory | Engine | Role |
|---|---|---|
| [`strata/`](strata/) | Strata (`0.1.79+`) | Deterministic 1-command eval preparation (`prepare_eval.py`: sync LoRA -> `merge_peft_gguf.py` -> `iq_pack.py --compat-bf16` -> `make_gguf_cfg.py --kv int8`), GGUF mergers (`merge_peft_gguf.py`, `merge_lora_gguf.py`), and `serve_strata.py ensure/start/stop`. |
| [`basalt/`](basalt/) | Basalt (`0.7.3+`) | Unified Student + Teacher Basalt v2 bridge (`prepare_eval.py`: LoRA -> `.basalt` pack -> v2 JSON configs, `serve_basalt.py ensure/start/stop`, `configs/topology-spark-5090-r2-basalt.toml`) supporting Windows x64 (`sm_120`) and Spark ARM64 (`sm_121`). |
| [`vllm/`](vllm/) | vLLM / SGLang | Reference OpenAI-compatible launch scripts for serving Qwen4 Student (`--enable-lora`) or Gemma-4 Teacher on standard CUDA nodes. |

## Quick Examples

### 1. Deterministic 1-Command Eval Preparation (Strata OR Basalt-Only)

All engine helpers resolve relative `runs/...` paths consistently through `$REFINEDML_DATA_DIR` (`RefinedMLSettings.resolve()`), auto-pull missing ~25 MB LoRA adapters from a peer training host (`--sync-lora-from-env SPARK_SSH_HOST`), cache via SHA-256 stamps, and emit `--kv int8` configs before `ensure` starts:

```bash
# Option A — Strata (immediately ready on Windows + Spark; rebuilds dense.bin so r2 mlp.gate Router LoRA is live!)
uv run --extra merge python engines/strata/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --sync-lora-from-env SPARK_SSH_HOST --ctx 32768 --kv int8 --gpu 1
# Spark (emits both 32K and 96K int8 configs for agentic-70k):
uv run --extra merge python engines/strata/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --suffix -q4 --ctx 32768 --extra-ctx 98304 --kv int8 --gpu 0 --host 0.0.0.0

# Option B — Basalt-Only Unified Bridge (requires Basalt v0.7.3 + BASALT_BASE_PACK + BASALT_CONVERT_PY in .env)
uv run --extra merge python engines/basalt/prepare_eval.py \
  --tag r2a0 --lora runs/train/r2a/final --ctx 32768 --extra-ctx 98304 --kv int8 --gpu 0
```

Lower-level direct GGUF merge (used automatically by `prepare_eval.py` above):

`merge_peft_gguf.py` reads `adapter_config.json` automatically (including `rank_pattern`/`alpha_pattern` and `use_rslora`), resolves Qwen4 DeltaNet `16×2` V-head column permutations (`ssm_out.weight`), merges `mlp.gate` (`ffn_gate_inp.weight`) losslessly in `F32`, verifies mapping error (`--check-only`), and records per-tensor RMS deltas (`merge_lora_gguf.py` remains available for legacy `r1` 5-module adapters):

```bash
uv run --extra merge python engines/strata/merge_peft_gguf.py \
  --lora runs/train/r2a/final \
  --weights "$BASE_MODEL_DIR" \
  --src-trunk "$STRATA_BASE_GGUF" \
  --out-trunk runs/engines/trunk40-UD-Q4_K_XL.r2a0.gguf \
  --records runs/train/r2a/merge-q4-r2a0.json
```

### 2. Zero-Config Idempotent Engine Lifecycle (`ensure`)

Set `STRATA_BIN`, `BASALT_BIN`, `BASALT_DIR`, and `BASALT_CONFIG` / `BASALT_JUDGE_CONFIG` once in `.env`.
Then `ensure` checks `/health` first, waits automatically if the server is still `starting`, or starts it cleanly using the resolved binary & venv PATH:

```bash
# Student (Strata on :8095; stateless eval configs default to --conversation-cache-mib 0)
uv run python engines/strata/serve_strata.py ensure \
  --config "$STRATA_CONFIG" --parallel 6 --access lan --port 8095
uv run refinedml-eval --health
uv run python engines/strata/serve_strata.py stop

# Teacher (Basalt Gemma-4 on :8085)
uv run python engines/basalt/serve_basalt.py ensure --config "$BASALT_JUDGE_CONFIG" --port 8085
uv run refinedml-teacher health
uv run python engines/basalt/serve_basalt.py stop
```

### 3. Strata `0.1.79+` Isolated Production Q8 `1M × 2` LAN Preset Recipe

Strata shares `models/qwen4-35b-a3b/prepared/` across default runs and verifies prepared stamps before launching. To serve a custom merged `UD-Q8_K_XL` + `Q8_0` PLE (`--ple-io direct`) variant cleanly without overwriting stock files or triggering re-downloads:

1. Create an isolated model directory (e.g., `models/qwen4-35b-a3b-refinedml-<tag>/`), symlink the unmodified stock PLE shard (`*-00002-of-00002.gguf`), `mmproj-BF16.gguf`, `mtp-rt`, `expert-profile-40x256.bin`, and `*-00001-of-00002.gguf`, and merge `trunk40-UD-Q8_K_XL.gguf` into that isolated directory.
2. Pack `dense.bin` into `packs/qwen4-35b-a3b-custom-refinedml-ud-q8-k-xl-<tag>` via Strata's `iq_pack.py --skip-experts --compat-bf16` and copy the stock `tokenizer/` folder.
3. Stamp **both** `trunk40-UD-Q8_K_XL.gguf` (keyed to the `00001` symlink) and the pack directory with Strata's own `prepared_files.stamp()` so `source_state(pack_dir, trunk) == "same"`.
4. Install the Strata config JSON + launch preset JSON (`--access lan`, `--max-context 1048576`, `--kv int8`, `--ple-io direct`, `--mtp`, `--spec 3 --spec-min-p 0.5`) and launch via:
   ```bash
   strata launch --preset "<preset-name>" --restart
   strata launch --show-key --preset "<preset-name>"
   strata launch --stop   # always stop before starting GPU training on the same host
   ```

### 4. Use vLLM or Any Remote OpenAI API Instead

```bash
export STUDENT_API_BASE="http://<inference-host>:8000/v1"
export STUDENT_MODEL="Qwen4-35B-A3B-RefinedML"
export TEACHER_API_BASE="http://<teacher-host>:8001/v1"
export TEACHER_MODEL="google/gemma-4-31b-it"
uv run refinedml-eval --health
```
