"""What the training loop needs from a model family (SDXL, Anima), and how to get the right one."""

from typing import Protocol

import torch

from ..vendor.kohya.lora import LoRANetwork
from .config import SamplePrompt, TrainConfig
from .data import Item


class Family(Protocol):
    vae: torch.nn.Module  # on the CPU outside of `encode_latents`; `sample` moves it itself

    def encode_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        """What to cache for each image of a [B, 3, H, W] batch in [-1, 1]."""
        ...

    def to_training(self, device: torch.device) -> None:
        """Move what every training step uses onto the device."""
        ...

    def create_network(self) -> LoRANetwork: ...

    def enable_gradient_checkpointing(self) -> list[torch.nn.Module]:
        """Turn it on. Returns the layers with a `gradient_checkpointing` that can be turned off one by one."""
        ...

    def loss(self, batch: list[Item], captions: list[str], device: torch.device) -> torch.Tensor:
        """Per-sample training loss of one batch, with whatever weighting the family applies."""
        ...

    def sample(self, prompt: SamplePrompt):
        """A preview image (PIL) with the LoRA as it currently is."""
        ...

    def metadata(self) -> dict:
        """Metadata entries particular to the family; None removes a shared one that does not apply."""
        ...


def load_family(config: TrainConfig, weight_dtype: torch.dtype, autocast_dtype: torch.dtype | None) -> Family:
    if config.architecture == "anima":
        from .anima import AnimaFamily

        return AnimaFamily(config, weight_dtype, autocast_dtype)
    from .sdxl import SdxlFamily

    return SdxlFamily(config, weight_dtype, autocast_dtype)
