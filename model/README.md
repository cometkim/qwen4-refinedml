# Hugging Face Model Sync Root (`model/`)

This directory is the Git-tracked source of truth for Hugging Face model repositories.
Model cards, checkpoint manifests, and SHA-256 ledgers are tracked in Git; large binary weights (`*.safetensors`, `*.gguf`) are gitignored locally and staged via `refinedml-sync promote-*` before uploading.

## Release & Versioning Policy

| Local Path | Hugging Face Target Repo | Layout & Versioning Policy |
|---|---|---|
| [`base/`](base/) | `cometkim/Qwen4-35B-A3B-RefinedML` | **Root** = latest merged full **BF16 `safetensors`** + `README.md` + `CHECKPOINTS.md` + `checksums.sha256`<br>**`lora/`** = latest canonical PEFT LoRA (`adapter_model.safetensors`, `adapter_config.json`)<br>**`checkpoints/<exp_name>/`** = permanent archive of every promoted experimental checkpoint (`adapter_model.safetensors`, `adapter_config.json`, `trained_manifest.json`, `CHECKSUMS.sha256`) tracked in `checkpoints/manifest.json`. |
| [`gguf/`](gguf/) | `cometkim/Qwen4-35B-A3B-RefinedML-GGUF` | **Latest checkpoint only across curated 7-tier `IQn`/`Qn`/`BF16` matrix** (`IQ2_XS`, `IQ3_XXS`, `IQ3_S` + `Q4_K_M`, `Q6_K`, `Q8_0`, `BF16`; PLE kept at `Q8_0`/`BF16` with SSD offloading recommended; no `checkpoints/` archive). `latest.json`, `QUANTS.md`, and `checksums.sha256` track every published build. |
| [`sync.toml`](sync.toml) | — | Declarative HF repo mapping read by `refinedml-sync`. |

## External-Drive Weight Staging (Keep Binaries Off Code Drive)

By default, Git tracks only lightweight text metadata (`README.md`, `CHECKPOINTS.md`, `QUANTS.md`, `manifest.json`, `latest.json`, `checksums.sha256`) inside `model/`.
To keep large `.safetensors` and `.gguf` files on a secondary data drive or shared volume (e.g., `/mnt/data/refinedml` on Linux or `E:/refinedml` on Windows), set one root variable in `.env`:

```env
REFINEDML_DATA_DIR=/mnt/data/refinedml
```

This single variable automatically derives `RUNS_DIR` (`$REFINEDML_DATA_DIR/runs`), `MODEL_WEIGHTS_BASE_DIR` (`$REFINEDML_DATA_DIR/model/base`), and `MODEL_WEIGHTS_GGUF_DIR` (`$REFINEDML_DATA_DIR/model/gguf`). You can still override any of those individually if needed.

`refinedml-sync promote-*` then writes binaries **only** to `MODEL_WEIGHTS_*_DIR`, updates manifests/checksums in both Git (`model/`) and the staging drive, `verify` checks digests directly on the staging drive, and `sync --include-weights --push` mirrors the latest Git cards into the staging drive and uploads directly from there — zero gigabytes ever land on the code drive.

## Promotion & Sync Workflow

```bash
# 1. Archive an experimental LoRA under model/base/checkpoints/<name>/ AND promote to model/base/lora/
uv run refinedml-sync promote-lora \
  --adapter runs/train/p4zg/final \
  --name p4zg-20261212 \
  --notes "Decoupled CoT 0.15/0.0 + Answer 0.85/1.00"

# 2. (Optional) Register latest merged full BF16 weights placed in model/base/
uv run refinedml-sync promote-base \
  --merged-dir runs/merged-bf16/p4zg \
  --from-ckpt p4zg-20261212

# 3. Replace latest 2-bit..8-bit GGUF matrix in model/gguf/ (latest-only; accepts --dir or single --file)
uv run refinedml-sync promote-gguf \
  --dir runs/gguf-release/p4zg \
  --from-ckpt p4zg-20261212

# 4. Verify all local SHA-256 checksums
uv run refinedml-sync verify

# 5. Dry-run preview (default — uploads nothing)
uv run refinedml-sync all

# 6. Push to Hugging Face Hub after review (preserves all remote checkpoints/* on base repo)
uv run --extra sync refinedml-sync base --include-weights --push --message "Promote p4zg-20261212"
uv run --extra sync refinedml-sync gguf --include-weights --prune-old-gguf --push --message "Update latest GGUF from p4zg-20261212"
```
