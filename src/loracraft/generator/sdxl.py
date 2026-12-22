"""Drawing with an SDXL checkpoint: diffusers' pipeline, fed with prompts encoded as the trainer does."""

import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
)

from .. import prompt_syntax
from ..trainer import data
from ..trainer import sdxl as trainer_sdxl
from ..trainer.device import autocast
from .config import ImageSpec, LocalSource, Sampling
from .lora import merge
from .memory import on_device


def _token_weights(tokenizer, prompts: list[str], chunks: int) -> torch.Tensor:
    """The weight of every position of the encoded prompts, [batch, chunks, 77]: 1 but for weighted words."""
    weights = torch.ones(len(prompts), chunks, trainer_sdxl.CHUNK_TOKENS + 2)
    for row, prompt in enumerate(prompts):
        by_character = [weight for text, weight in prompt_syntax.parse(prompt) for _ in text]
        # Of the whole text rather than piece by piece, so that the tokens are those that were encoded.
        spans = tokenizer(prompt_syntax.strip(prompt), add_special_tokens=False, return_offsets_mapping=True)
        for position, (start, _) in enumerate(spans.offset_mapping):
            chunk, offset = divmod(position, trainer_sdxl.CHUNK_TOKENS)
            weights[row, chunk, offset + 1] = by_character[start]  # after the chunk's start token
    return weights


def _emphasise(hidden: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Scale one encoder's output [batch, chunks, 77, width] by token, keeping each chunk's mean (as A1111)."""
    scaled = hidden.float() * weights[..., None]
    restored = scaled * (hidden.float().mean((2, 3), keepdim=True) / scaled.mean((2, 3), keepdim=True))
    weighted = (weights != 1).any(-1)[..., None, None]
    return torch.where(weighted, restored.to(hidden.dtype), hidden)  # chunks without weights stay as they were


def encode_prompts(models: trainer_sdxl.SdxlModels, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainer's `encode_prompts` for prompts with A1111 weights and of any length.

    All are padded to as many chunks as the longest needs. The pooled embedding takes no weights.
    """
    texts = [prompt_syntax.strip(prompt) for prompt in prompts]
    tokenizer = models.tokenizers[0]  # both encoders have the same vocabulary; only their padding differs
    longest = max(len(tokenizer(text, add_special_tokens=False).input_ids) for text in texts)
    chunks = max(1, -(-longest // trainer_sdxl.CHUNK_TOKENS))
    embeds, pooled = trainer_sdxl.encode_prompts(models, texts, max_chunks=chunks)

    weights = _token_weights(tokenizer, prompts, chunks)
    if (weights == 1).all():
        return embeds, pooled
    weights = weights.to(embeds.device)
    widths = [encoder.config.hidden_size for encoder in models.text_encoders]
    parts = embeds.unflatten(1, (chunks, -1)).split(widths, dim=-1)
    return torch.cat([_emphasise(part, weights) for part in parts], dim=-1).flatten(1, 2), pooled


def make_scheduler(source: LocalSource, sampler: str):
    zero_snr = source.zero_terminal_snr
    options = dict(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        prediction_type=source.prediction_type,
        # The same spacing as the training previews: zero terminal SNR needs the very last timestep.
        timestep_spacing="trailing" if zero_snr else "leading",
        steps_offset=0 if zero_snr else 1,
    )
    if sampler == "dpmpp_2m_karras":
        return DPMSolverMultistepScheduler(**options, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    kind = EulerAncestralDiscreteScheduler if sampler == "euler_a" else EulerDiscreteScheduler
    return kind(**options, rescale_betas_zero_snr=zero_snr)


class SdxlDrawer:
    def __init__(self, source: LocalSource, sampling: Sampling, device: torch.device, dtype: torch.dtype):
        self.sampling, self.device = sampling, device
        self.autocast_dtype = dtype if dtype != torch.float32 else None
        self.models = models = trainer_sdxl.load_models(source.base_model, source.vae, dtype)
        first, second = models.text_encoders
        merge(source.loras, {"lora_unet": models.unet, "lora_te1": first, "lora_te2": second})
        self.vae = models.vae
        # For the denoising alone; the pipeline is not told of what is done without it.
        self.pipeline = StableDiffusionXLPipeline(
            vae=None,
            text_encoder=None,
            text_encoder_2=None,
            tokenizer=None,
            tokenizer_2=None,
            unet=models.unet,
            scheduler=make_scheduler(source, sampling.sampler),
            add_watermarker=False,
        )
        self.pipeline.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def draw(self, image: ImageSpec):
        with autocast(self.device, self.autocast_dtype):
            with on_device(self.device, *self.models.text_encoders):
                embeds, pooled = encode_prompts(self.models, [image.negative_prompt, image.prompt])
            with on_device(self.device, self.models.unet):
                latents = self.pipeline(
                    prompt_embeds=embeds[1:],
                    negative_prompt_embeds=embeds[:1],
                    pooled_prompt_embeds=pooled[1:],
                    negative_pooled_prompt_embeds=pooled[:1],
                    width=image.width,
                    height=image.height,
                    num_inference_steps=self.sampling.steps,
                    guidance_scale=self.sampling.cfg_scale,
                    generator=torch.Generator("cpu").manual_seed(image.seed),
                    output_type="latent",
                ).images
        # Not by the pipeline: it would decode in half precision, which this VAE overflows in, and with
        # the scaling factor of the VAE's config, which a VAE file of its own does not carry.
        with on_device(self.device, self.vae):
            return data.to_image(self.vae.decode(latents.float() / trainer_sdxl.VAE_SCALING_FACTOR).sample[0])
