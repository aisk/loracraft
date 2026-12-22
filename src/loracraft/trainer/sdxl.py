"""SDXL model loading, prompt encoding and sampling."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from ..attention import AttentionProcessor
from ..vendor.kohya import train_functions as ktf
from ..vendor.kohya.lora import LoRANetwork
from . import data
from .config import SamplePrompt, TrainConfig
from .device import autocast, on_device

CHUNK_TOKENS = 75
# Fixed rather than read from the VAE's config: a standalone VAE file is not recognised as SDXL by
# diffusers and would report the SD1.5 factor (0.18215).
VAE_SCALING_FACTOR = 0.13025
# Of the tiles a picture is decoded in. Diffusers' own size for SDXL, 1024, is most of a picture: 5 GB.
VAE_TILE = 512


@dataclass
class SdxlModels:
    unet: UNet2DConditionModel
    vae: AutoencoderKL
    text_encoders: list[torch.nn.Module]  # [CLIP-L, OpenCLIP-bigG]
    tokenizers: list[CLIPTokenizer]


def load_models(checkpoint: str, vae_path: str | None, dtype: torch.dtype) -> SdxlModels:
    """Load a single-file SDXL checkpoint. The VAE always stays float32: the SDXL VAE overflows in fp16."""
    # Load in float32 and cast down afterwards, so the VAE keeps the checkpoint's full precision.
    pipe = StableDiffusionXLPipeline.from_single_file(checkpoint, torch_dtype=torch.float32)
    pipe.unet.to(dtype=dtype)
    pipe.text_encoder.to(dtype=dtype)
    pipe.text_encoder_2.to(dtype=dtype)
    vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float32) if vae_path else pipe.vae

    models = SdxlModels(
        unet=pipe.unet,
        vae=vae,
        text_encoders=[pipe.text_encoder, pipe.text_encoder_2],
        tokenizers=[pipe.tokenizer, pipe.tokenizer_2],
    )
    models.unet.set_attn_processor(AttentionProcessor())
    models.vae.set_attn_processor(AttentionProcessor())
    models.vae.tile_sample_min_size, models.vae.tile_latent_min_size = VAE_TILE, VAE_TILE // 8
    for module in (models.unet, models.vae, *models.text_encoders):
        module.requires_grad_(False)
        module.eval()
    return models


def _tokenize_chunks(tokenizer: CLIPTokenizer, texts: list[str], max_chunks: int) -> torch.Tensor:
    """Tokenise into `[batch, chunks, 77]`, splitting long prompts into 75-token chunks like A1111/ComfyUI."""
    all_ids = [tokenizer(t, add_special_tokens=False).input_ids[: CHUNK_TOKENS * max_chunks] for t in texts]
    num_chunks = max(1, max(-(-len(ids) // CHUNK_TOKENS) for ids in all_ids))

    batch = []
    for ids in all_ids:
        chunks = []
        for i in range(num_chunks):
            piece = ids[i * CHUNK_TOKENS : (i + 1) * CHUNK_TOKENS]
            padding = [tokenizer.pad_token_id] * (CHUNK_TOKENS - len(piece))
            chunks.append([tokenizer.bos_token_id, *piece, tokenizer.eos_token_id, *padding])
        batch.append(chunks)
    return torch.tensor(batch, dtype=torch.long)


def encode_prompts(models: SdxlModels, texts: list[str], max_chunks: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (prompt_embeds [B, 77*chunks, 2048], pooled_embeds [B, 1280])."""
    hidden_per_encoder = []
    pooled = None
    for tokenizer, text_encoder in zip(models.tokenizers, models.text_encoders, strict=True):
        ids = _tokenize_chunks(tokenizer, texts, max_chunks).to(text_encoder.device)
        b, n, length = ids.shape
        out = text_encoder(ids.reshape(b * n, length), output_hidden_states=True)
        # SDXL conditions on the penultimate layer of both encoders.
        hidden_per_encoder.append(out.hidden_states[-2].reshape(b, n * length, -1))
        if isinstance(text_encoder, CLIPTextModelWithProjection):
            pooled = out.text_embeds.reshape(b, n, -1)[:, 0]  # pooled output of the first chunk
    return torch.cat(hidden_per_encoder, dim=-1), pooled


def make_time_ids(original_size, crop_top_left, target_size, device, dtype) -> torch.Tensor:
    """SDXL micro-conditioning: (orig_h, orig_w, crop_top, crop_left, target_h, target_w)."""
    return torch.tensor([[*original_size, *crop_top_left, *target_size]], device=device, dtype=dtype)


@torch.no_grad()
def sample_image(
    models: SdxlModels,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    prediction_type: str,
    zero_terminal_snr: bool,
    autocast_dtype: torch.dtype | None,
    max_chunks: int = 3,
):
    """Generate one image with whatever LoRA is currently hooked into the models."""
    device = models.unet.device
    scheduler = EulerDiscreteScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        prediction_type=prediction_type,
        rescale_betas_zero_snr=zero_terminal_snr,
        timestep_spacing="trailing" if zero_terminal_snr else "leading",
        steps_offset=0 if zero_terminal_snr else 1,
    )
    scheduler.set_timesteps(steps, device=device)

    with autocast(device, autocast_dtype):
        embeds, pooled = encode_prompts(models, [negative_prompt, prompt], max_chunks)
        time_ids = make_time_ids((height, width), (0, 0), (height, width), device, embeds.dtype).repeat(2, 1)

        generator = torch.Generator("cpu").manual_seed(seed)
        latents = torch.randn((1, 4, height // 8, width // 8), generator=generator).to(device)
        latents = latents * scheduler.init_noise_sigma

        for t in scheduler.timesteps:
            model_input = scheduler.scale_model_input(torch.cat([latents] * 2), t)
            pred = models.unet(
                model_input.to(models.unet.dtype),
                t,
                encoder_hidden_states=embeds,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
            ).sample.float()
            uncond, cond = pred.chunk(2)
            latents = scheduler.step(uncond + cfg_scale * (cond - uncond), t, latents).prev_sample

    with on_device(device, models.vae):
        return data.to_image(models.vae.decode(latents.float() / VAE_SCALING_FACTOR).sample[0])


class SdxlFamily:
    """SDXL training: noise (or v) prediction on DDPM timesteps, with kohya's loss weightings."""

    def __init__(self, config: TrainConfig, weight_dtype: torch.dtype, autocast_dtype: torch.dtype | None):
        self.config = config
        self.weight_dtype = weight_dtype
        self.autocast_dtype = autocast_dtype
        self.models = load_models(config.base_model, config.vae, weight_dtype)
        self.vae = self.models.vae
        self.v_prediction = config.prediction_type == "v_prediction"
        self.noise_scheduler = DDPMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            num_train_timesteps=1000,
            clip_sample=False,
        )

    def encode_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        # The posterior's parameters (mean and logvar), so that each step draws a fresh latent.
        return self.vae.encode(pixels).latent_dist.parameters

    def to_training(self, device: torch.device) -> None:
        self.models.unet.to(device)
        for text_encoder in self.models.text_encoders:
            text_encoder.to(device)
        # Same order as kohya: the SNR table for loss weighting is taken before the zero-terminal-SNR
        # fix. Computing it afterwards gives SNR 0 at the last timestep (NaN weights with epsilon
        # prediction) and far smaller high-noise weights than every kohya-trained v-pred LoRA uses.
        ktf.prepare_scheduler_for_custom_training(self.noise_scheduler, device)
        if self.config.zero_terminal_snr:
            ktf.fix_noise_scheduler_betas_for_zero_terminal_snr(self.noise_scheduler)

    def create_network(self) -> LoRANetwork:
        config = self.config
        return LoRANetwork(
            self.models.text_encoders if config.train_text_encoder else [],
            self.models.unet,
            lora_dim=config.network_dim,
            alpha=config.network_alpha,
            dropout=config.network_dropout,
            conv_lora_dim=config.conv_dim,
            conv_alpha=config.conv_alpha,
        )

    def enable_gradient_checkpointing(self) -> list[torch.nn.Module]:
        # Diffusers only checkpoints in training mode. The SDXL U-Net has no dropout, so this is safe.
        self.models.unet.enable_gradient_checkpointing()
        self.models.unet.train()
        if self.config.train_text_encoder:
            for text_encoder in self.models.text_encoders:
                text_encoder.gradient_checkpointing_enable()
                text_encoder.train()
        return [
            m for m in self.models.unet.modules() if m is not self.models.unet and hasattr(m, "gradient_checkpointing")
        ]

    def loss(self, batch: list[data.Item], captions: list[str], device: torch.device) -> torch.Tensor:
        config, scheduler = self.config, self.noise_scheduler
        latents = data.sample_latents(torch.stack([item.latent_params for item in batch])).to(device)
        latents = latents * VAE_SCALING_FACTOR

        noise = torch.randn_like(latents)
        if config.noise_offset:
            noise = ktf.apply_noise_offset(latents, noise, config.noise_offset, config.adaptive_noise_scale)

        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(batch),), device=device)
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)
        if config.gradient_checkpointing:
            noisy_latents.requires_grad_(True)

        with autocast(device, self.autocast_dtype):
            with torch.set_grad_enabled(config.train_text_encoder):
                embeds, pooled = encode_prompts(self.models, captions, config.max_token_chunks)
            time_ids = torch.cat(
                [
                    make_time_ids(item.original_size, item.crop_top_left, item.bucket[::-1], device, embeds.dtype)
                    for item in batch
                ]
            )
            pred = self.models.unet(
                noisy_latents.to(self.weight_dtype),
                timesteps,
                encoder_hidden_states=embeds,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
            ).sample

        target = scheduler.get_velocity(latents, noise, timesteps) if self.v_prediction else noise
        loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean([1, 2, 3])
        if config.min_snr_gamma:
            loss = ktf.apply_snr_weight(loss, timesteps, scheduler, config.min_snr_gamma, self.v_prediction)
        if config.scale_v_pred_loss_like_noise_pred and self.v_prediction:
            loss = ktf.scale_v_prediction_loss_like_noise_prediction(loss, timesteps, scheduler)
        if config.debiased_estimation:
            loss = ktf.apply_debiased_estimation(loss, timesteps, scheduler, self.v_prediction)
        return loss

    def sample(self, prompt: SamplePrompt):
        return sample_image(
            self.models,
            prompt.prompt,
            prompt.negative_prompt,
            prompt.width,
            prompt.height,
            prompt.steps,
            prompt.cfg_scale,
            prompt.seed,
            self.config.prediction_type,
            self.config.zero_terminal_snr,
            self.autocast_dtype,
            self.config.max_token_chunks,
        )

    def metadata(self) -> dict:
        config = self.config
        return {
            "ss_network_args": {
                k: str(v)
                for k, v in {"conv_dim": config.conv_dim, "conv_alpha": config.conv_alpha}.items()
                if v is not None
            },
            "ss_base_model_version": "sdxl_base_v1-0",
            "ss_text_encoder_lr": config.text_encoder_lr if config.train_text_encoder else None,
            "ss_min_snr_gamma": config.min_snr_gamma,
            "ss_debiased_estimation": config.debiased_estimation,
            "ss_noise_offset": config.noise_offset,
            "ss_adaptive_noise_scale": config.adaptive_noise_scale,
            "ss_zero_terminal_snr": config.zero_terminal_snr,
            "ss_max_token_length": config.max_token_chunks * 75,
            "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
            "modelspec.implementation": "https://github.com/Stability-AI/generative-models",
            "modelspec.prediction_type": "v" if config.prediction_type == "v_prediction" else "epsilon",
        }
