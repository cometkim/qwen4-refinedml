# Latest Canonical PEFT LoRA (`lora/`)

This directory holds the **latest promoted PEFT LoRA adapter** (`adapter_model.safetensors`, `adapter_config.json`) corresponding to the merged full BF16 weights at the repository root.

Binary weights are gitignored here and staged locally via:
```bash
uv run refinedml-sync promote-lora --adapter runs/<run>/final --name <exp_name>
```
Historical experimental checkpoints are preserved under [`../checkpoints/`](../checkpoints/).
