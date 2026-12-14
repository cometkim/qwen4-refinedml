# Latest GGUF Quantizations (Curated `2-bit` to `BF16`, `IQn`, `Qn` & Full)

- **Policy**: `latest-only` (no historical `checkpoints/` archive)
- **Source Checkpoint**: `none` (populate via `uv run refinedml-sync promote-gguf --dir <quant_dir> --from-ckpt <exp_name>`)
- **Curated Core Set (7 tiers)**:
  - **`IQn` (2–3 bit imatrix)**: `IQ2_XS`, `IQ3_XXS`, `IQ3_S`
  - **`Qn` (4–8 bit K-quant & `Q8_0`)**: `Q4_K_M`, `Q6_K`, `Q8_0`
  - **`Full`**: `BF16`
- **N-gram PLE Table**: keep at **`Q8_0` or `BF16`** (avoid quantizing PLE below `Q8_0`) and offload to NVMe SSD (`--ple-gguf` / direct IO).

| Family | Quant | Role | File | Size (GiB) | SHA-256 (prefix) |
|---|---|---|---|---:|---|
