"""Drawing with an Anima model, in the same way as the training previews."""

import torch

from .. import prompt_syntax
from ..trainer import anima as trainer_anima
from ..trainer.device import autocast
from .config import ImageSpec, LocalSource, Sampling
from .lora import merge
from .memory import on_device


class AnimaDrawer:
    def __init__(self, source: LocalSource, sampling: Sampling, device: torch.device, dtype: torch.dtype):
        self.sampling, self.device = sampling, device
        self.autocast_dtype = dtype if dtype != torch.float32 else None
        self.models = trainer_anima.load_models(source.base_model, source.text_encoder, source.vae, dtype)
        merge(source.loras, {"lora_unet": self.models.dit})
        self.vae = self.models.vae

    @torch.no_grad()
    def draw(self, image: ImageSpec):
        models, sampling = self.models, self.sampling
        # Weights scale CLIP's output; Anima has no such thing, and would read the numbers as words.
        prompts = [prompt_syntax.strip(image.negative_prompt), prompt_syntax.strip(image.prompt)]
        with autocast(self.device, self.autocast_dtype), on_device(self.device, models.dit):
            with on_device(self.device, models.text_encoder):
                # Without guidance there is nothing for a negative prompt to do.
                context = trainer_anima.encode_prompts(models, prompts if sampling.cfg_scale > 1 else prompts[1:])
            latents = trainer_anima.sample_latents(
                models,
                context,
                image.width,
                image.height,
                sampling.steps,
                sampling.cfg_scale,
                image.seed,
                one_by_one=True,  # see memory.py: together they do not fit beside a desktop on a 16 GB card
            )
        with on_device(self.device, models.vae):
            return trainer_anima.decode_latents(models, latents)
