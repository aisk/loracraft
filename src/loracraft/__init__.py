"""LoraCraft: LoRA training workbench."""

import os

# AMD's driver keeps memory that was given back, 3 GB of it once a VAE has been at work. Training then
# does not fit the card any more, Windows moves part of it to main memory for good, and every step
# takes more than twice as long. Read when torch loads, so it is set before anything can import that.
os.environ.setdefault("GPU_RESOURCE_CACHE_SIZE", "0")
