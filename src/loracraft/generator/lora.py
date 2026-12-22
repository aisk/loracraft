"""LoRAs on top of the model that draws, merged into its weights once after loading.

Merged rather than hooked in: drawing then costs no more time or memory than without them, and a
batch has the same ones from start to end.
"""

import logging

import torch
from safetensors.torch import load_file

from ..vendor.kohya.sdxl_keys import convert_diffusers_to_sai
from .config import LoraFile
from .lora_names import layer_name, parse_key

logger = logging.getLogger(__name__)


def _read(path: str) -> dict[str, dict[str, torch.Tensor]]:
    """The file's tensors (`down`, `up`, perhaps `alpha`) by kohya's name of the layer they belong to."""
    layers: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in load_file(path).items():
        parsed = parse_key(key)
        if parsed is None:
            raise ValueError(f"Not a plain LoRA, but another kind that is not supported: {path} ({key})")
        name, part = parsed
        layers.setdefault(name, {})[part] = tensor
    return layers


def _targets(parts: dict[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    """The layers a LoRA can change, by kohya's names: the U-Net's both in Diffusers and in SAI naming."""
    layers = {
        layer_name(f"{prefix}_{name}"): module
        for prefix, part in parts.items()
        for name, module in part.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
    }
    return layers | convert_diffusers_to_sai(layers)


@torch.no_grad()
def merge(loras: list[LoraFile], parts: dict[str, torch.nn.Module]) -> None:
    """Add `loras` to the weights of `parts`, a model's modules by kohya's prefix (`lora_unet`, `lora_te1`...)."""
    if not loras:
        return
    targets = _targets(parts)
    for lora in loras:
        layers = _read(lora.path)
        known = {name: tensors for name, tensors in layers.items() if name in targets}
        if not known:
            raise ValueError(f"This LoRA is for another kind of model: {lora.path}")
        if len(known) < len(layers):
            logger.warning(
                "%s: %d of %d layers are not in this model", lora.path, len(layers) - len(known), len(layers)
            )
        for name, tensors in known.items():
            if "down" not in tensors or "up" not in tensors:
                raise ValueError(f"Damaged LoRA: {lora.path} ({name} is incomplete)")
            down, up = tensors["down"].float(), tensors["up"].float()
            rank = down.shape[0]
            scale = lora.weight * (float(tensors["alpha"]) / rank if "alpha" in tensors else 1.0)
            weight = targets[name].weight
            change = up.flatten(1) @ down.flatten(1)  # of a convolution too: its `up` is always 1x1
            if change.numel() != weight.numel():
                raise ValueError(f"This LoRA is for another kind of model: {lora.path} ({name} has another size)")
            weight.copy_(weight.float() + scale * change.reshape(weight.shape))
