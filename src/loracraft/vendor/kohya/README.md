# Vendored from kohya-ss/sd-scripts

Source: https://github.com/kohya-ss/sd-scripts
Commit: cb70b96858477e716a2096292ab8aab433277f38 (2026-10-26); `anima_models.py` from 4e624302e0088e39933b31cbc71f24212e900f5f (2026-09-09)
License: Apache License 2.0 (see `LICENSE` in this directory)

Every file here is a **modified** excerpt of the upstream file named below.

| File here | Upstream file | What was kept | Changes |
|---|---|---|---|
| `lora.py` | `networks/lora.py` | `LoRAModule`, the core of `LoRANetwork` | Dropped inference-only modules, block-wise dims/LR, LoRA+, regional LoRA. Keys are converted to SAI naming on save. Fixed in-place mutation of the class-level target list. Target modules, an exclusion regex and the SAI renaming can be chosen, so that the same network serves Anima's DiT (as `networks/lora_anima.py` sets it up by default). |
| `anima_models.py` | `library/anima_models.py` | The Anima DiT (MiniTrainDIT) and its LLM adapter | Images only, PyTorch SDPA only: dropped block swap, CPU/unsloth offloading, the other attention backends, weight init and the learnable position embedding Anima does not use. `einops`/`torchvision` replaced by plain tensor operations. Under bf16, the float32 sections no longer switch autocast off. Attention goes through `loracraft/attention.py`, and `RMSNorm` has a backward pass of its own: both keep less memory. |
| `sdxl_keys.py` | `library/sdxl_model_util.py`, `networks/lora.py` | `make_unet_conversion_map`, `convert_diffusers_to_sai_if_needed` | Returns a new dict instead of mutating; fixed use of an unbound variable. Added `kohya_text_encoder_key`, which gives CLIP-L's layers the names they had before Transformers 5. |
| `train_functions.py` | `library/custom_train_functions.py` | SNR weighting, v-prediction scaling, debiased estimation, zero terminal SNR, noise offset | Removed argparse and logging setup, pyramid noise and the other unused functions. |
| `hashing.py` | `library/model_io.py` | safetensors model hashes | None beyond imports. |

`make_bucket_resolutions` in `trainer/bucketing.py` is also adapted from upstream
(`library/model_util.py`); it lives next to the rest of the bucketing code rather than here.
