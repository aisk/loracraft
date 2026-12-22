"""Keeping only the part of a model that is at work on the GPU.

Text encoder, denoiser and VAE together fit a 16 GB card only while nothing else uses it. With a
browser open, Windows moves part of the weights to main memory without a word, and every step takes
four to six times as long. Moving each in and out costs a few seconds per image.
"""

from contextlib import contextmanager

import torch

from ..trainer.device import empty_cache


@contextmanager
def on_device(device: torch.device, *modules: torch.nn.Module):
    for module in modules:
        module.to(device)
    try:
        yield
    finally:
        for module in modules:
            module.to("cpu")
        empty_cache(device)
