"""The names of the tensors in LoRA files. Apart from lora.py, as the server reads them without PyTorch."""

import re

from ..vendor.kohya.sdxl_keys import kohya_text_encoder_key

_KEY = re.compile(
    r"(?P<layer>.+?)\.(?:(?P<down>lora_down|lora_A|lora\.down)|(?P<up>lora_up|lora_B|lora\.up)|(?P<alpha>alpha))"
    r"(?:\.default)?(?:\.weight)?"
)
# How files other than kohya's name the parts of a model, as kohya does
_PREFIXES = {
    "base_model.model.": "lora_unet_",
    "diffusion_model.": "lora_unet_",
    "transformer.": "lora_unet_",
    "unet.": "lora_unet_",
    "text_encoder_2.": "lora_te2_",
    "text_encoder.": "lora_te1_",
}


def layer_name(name: str) -> str:
    """Kohya's name of a layer, from its dotted path behind kohya's prefix."""
    return kohya_text_encoder_key(name.replace(".", "_"))


def parse_key(key: str) -> tuple[str, str] | None:
    """Kohya's name of the layer a tensor belongs to, and which one it is: `down`, `up` or `alpha`.

    None for what plain LoRAs do not have: LoKr, LoHa, DoRA, a middle matrix, norms, embeddings.
    """
    match = _KEY.fullmatch(key)
    if match is None:
        return None
    name = match["layer"]
    for prefix, kohya in _PREFIXES.items():
        if name.startswith(prefix):
            name = kohya + name.removeprefix(prefix)
            break
    return layer_name(name), match.lastgroup
