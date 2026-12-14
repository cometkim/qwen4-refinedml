# Experimental Checkpoint Archive (`checkpoints/`)

- **Repository root** (`model/base/`): latest merged **full BF16 `safetensors`** release (canonical filenames).
- **`lora/`**: latest promoted **PEFT LoRA adapter** (`adapter_model.safetensors`, `adapter_config.json`).
- **`checkpoints/<exp_name>/`**: permanent immutable archive of every promoted experimental LoRA checkpoint with verified SHA-256 checksums.

**Current Canonical Latest**: `none` (populate via `uv run refinedml-sync promote-lora --adapter <dir> --name <exp_name>`)

| Status | Checkpoint | Promoted (UTC) | Adapter SHA-256 (prefix) | Size (MB) | Notes |
|---|---|---|---|---:|---|
