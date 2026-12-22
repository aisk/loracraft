"""Draws images with a base model. Runs as a separate process: `python -m loracraft.generator <batch_dir>`."""

import os

# MPS lacks some operators; this lets them run on the CPU instead of failing. PyTorch reads it
# at import, and this package is always imported before torch is.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
