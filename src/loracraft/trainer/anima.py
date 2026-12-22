"""Anima model loading, prompt encoding and sampling.

Anima is three files: the DiT (with its LLM adapter), the Qwen3-0.6B text encoder and the
Qwen-Image VAE (the Wan 2.1 architecture). Prompts are tokenised twice: by Qwen3 for the text
encoder and by T5, whose token ids the adapter embeds and cross-attends to the Qwen3 states. The
tokenisers' vocabularies are not in those files; they come from Hugging Face on first use.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKLWan
from safetensors.torch import load_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3Config, Qwen3Model, T5TokenizerFast

from ..vendor.kohya import anima_models
from ..vendor.kohya.lora import LoRANetwork
from .config import SamplePrompt, TrainConfig
from .data import Item, to_image
from .device import autocast, on_device

QWEN3_REPO = "Qwen/Qwen3-0.6B"
T5_TOKENIZER_REPO = "google-t5/t5-base"  # the same vocabulary as T5 v1.1 XXL, with a ready tokenizer.json
MAX_TOKENS = 512
CONTEXT_TOKENS = 512  # the DiT always cross-attends to 512 tokens: the prompt, then zeros (as in ComfyUI)
SAMPLE_FLOW_SHIFT = 3.0  # ComfyUI's sampling shift for Anima


@dataclass
class AnimaModels:
    dit: anima_models.Anima
    vae: AutoencoderKLWan
    text_encoder: Qwen3Model
    qwen_tokenizer: PreTrainedTokenizerBase
    t5_tokenizer: T5TokenizerFast

    def latent_stats(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-channel mean and std mapping VAE latents to the DiT's latent space, shaped for [B, C, H, W]."""
        mean = torch.tensor(self.vae.config.latents_mean, device=like.device, dtype=like.dtype).view(1, -1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=like.device, dtype=like.dtype).view(1, -1, 1, 1)
        return mean, std


def _load_tokenizers() -> tuple[PreTrainedTokenizerBase, T5TokenizerFast, Qwen3Config]:
    from huggingface_hub import hf_hub_download, snapshot_download

    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
    qwen_dir = snapshot_download(QWEN3_REPO, allow_patterns=files)
    qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_dir)
    t5_tokenizer = T5TokenizerFast(tokenizer_file=hf_hub_download(T5_TOKENIZER_REPO, "tokenizer.json"))
    return qwen_tokenizer, t5_tokenizer, Qwen3Config.from_pretrained(qwen_dir)


def load_dit(path: str, dtype: torch.dtype) -> anima_models.Anima:
    with init_empty_weights():  # parameters only: the RoPE buffers are computed, not stored in the file
        dit = anima_models.Anima(**anima_models.ANIMA_CONFIG)
    state = {anima_models.strip_prefix(k): v.to(dtype) for k, v in load_file(path).items()}
    missing, unexpected = dit.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if not k.startswith("pos_embedder.")]
    if missing or unexpected:
        raise ValueError(f"Not an Anima model: {path} (missing {missing[:3]}, unexpected {unexpected[:3]})")
    return dit


def load_text_encoder(path: str, config: Qwen3Config, dtype: torch.dtype) -> Qwen3Model:
    state = {k.removeprefix("model."): v for k, v in load_file(path).items() if not k.startswith("lm_head.")}
    with init_empty_weights():
        model = Qwen3Model(config)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if [k for k in missing if "rotary_emb" not in k] or unexpected:
        raise ValueError(f"Not a Qwen3-0.6B text encoder: {path} (missing {missing[:3]}, unexpected {unexpected[:3]})")
    model.rotary_emb.__init__(config)  # a computed buffer, left on the meta device by init_empty_weights
    return model.to(dtype)


def load_models(dit_path: str, text_encoder_path: str, vae_path: str, dtype: torch.dtype) -> AnimaModels:
    """Load the three files. The VAE stays float32; the DiT and text encoder are cast to `dtype`."""
    qwen_tokenizer, t5_tokenizer, qwen_config = _load_tokenizers()
    models = AnimaModels(
        dit=load_dit(dit_path, dtype),
        vae=AutoencoderKLWan.from_single_file(vae_path, torch_dtype=torch.float32),
        text_encoder=load_text_encoder(text_encoder_path, qwen_config, dtype),
        qwen_tokenizer=qwen_tokenizer,
        t5_tokenizer=t5_tokenizer,
    )
    for module in (models.dit, models.vae, models.text_encoder):
        module.requires_grad_(False)
        module.eval()
    return models


def _pad(sequences: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(len(s) for s in sequences)
    ids = torch.tensor([s + [pad_id] * (length - len(s)) for s in sequences], dtype=torch.long)
    mask = torch.tensor([[1] * len(s) + [0] * (length - len(s)) for s in sequences], dtype=torch.long)
    return ids, mask


def tokenize(models: AnimaModels, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(qwen ids, qwen mask, t5 ids, t5 mask), each [B, L], padded to the longest prompt of the batch.

    Like ComfyUI: Qwen3 without special tokens, T5 ending in </s>, and an empty prompt becomes one
    Qwen3 pad token rather than nothing, so that no attention is left without any key.
    """
    pad = models.qwen_tokenizer.pad_token_id
    if pad is None:
        pad = models.qwen_tokenizer.eos_token_id
    qwen = [models.qwen_tokenizer(t, add_special_tokens=False).input_ids[:MAX_TOKENS] or [pad] for t in texts]
    t5 = [models.t5_tokenizer(t).input_ids[:MAX_TOKENS] for t in texts]
    return (*_pad(qwen, pad), *_pad(t5, models.t5_tokenizer.pad_token_id))


def encode_prompts(models: AnimaModels, texts: list[str]) -> torch.Tensor:
    """The DiT's cross-attention context for `texts`: [B, 512, 1024]."""
    device = models.text_encoder.device
    qwen_ids, qwen_mask, t5_ids, t5_mask = (t.to(device) for t in tokenize(models, texts))
    hidden = models.text_encoder(input_ids=qwen_ids, attention_mask=qwen_mask).last_hidden_state
    hidden = hidden.masked_fill(~qwen_mask.bool()[..., None], 0)
    context = models.dit.encode_context(hidden, t5_ids, t5_mask, qwen_mask)
    return F.pad(context, (0, 0, 0, CONTEXT_TOKENS - context.shape[1]))


@torch.no_grad()
def encode_latents(models: AnimaModels, pixels: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] in [-1, 1] -> normalised latents [B, 16, H/8, W/8] (the posterior's mode, as kohya)."""
    latents = models.vae.encode(pixels.unsqueeze(2)).latent_dist.mode().squeeze(2)
    mean, std = models.latent_stats(latents)
    return (latents - mean) / std


@torch.no_grad()
def decode_latents(models: AnimaModels, latents: torch.Tensor):
    mean, std = models.latent_stats(latents)
    return to_image(models.vae.decode((latents * std + mean).unsqueeze(2)).sample[0, :, 0])


def denoise(models: AnimaModels, noisy: torch.Tensor, sigmas: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """Velocity prediction (noise - image) for 4D latents."""
    return models.dit(noisy.unsqueeze(2), sigmas, context).squeeze(2)


@torch.no_grad()
def sample_latents(
    models: AnimaModels,
    context: torch.Tensor,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    one_by_one: bool = False,
) -> torch.Tensor:
    """Euler on the rectified flow. `context` is the prompt's, after the negative's when there is guidance.

    `one_by_one` predicts for the two in turn instead of together: about as fast, with much less memory.
    """
    device = models.dit.device
    width, height = width - width % 16, height - height % 16

    generator = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn((1, 16, height // 8, width // 8), generator=generator).to(device)
    sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device)
    sigmas = SAMPLE_FLOW_SHIFT * sigmas / (1 + (SAMPLE_FLOW_SHIFT - 1) * sigmas)

    batches = context.split(1 if one_by_one else len(context))
    for i in range(steps):
        velocity = torch.cat(
            [
                denoise(models, x.expand(len(c), -1, -1, -1).to(models.dit.dtype), sigmas[i].expand(len(c)), c)
                for c in batches
            ]
        ).float()
        if len(context) == 2:
            uncond, cond = velocity.chunk(2)
            velocity = uncond + cfg_scale * (cond - uncond)
        x = x + (sigmas[i + 1] - sigmas[i]) * velocity
    return x


@torch.no_grad()
def sample_image(
    models: AnimaModels,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    autocast_dtype: torch.dtype | None,
):
    """Generate one image with whatever LoRA is currently hooked into the DiT."""
    with autocast(models.dit.device, autocast_dtype):
        context = encode_prompts(models, [negative_prompt, prompt] if cfg_scale > 1.0 else [prompt])
        x = sample_latents(models, context, width, height, steps, cfg_scale, seed)

    with on_device(x.device, models.vae):
        return decode_latents(models, x)


class AnimaFamily:
    """Anima training: rectified flow, the DiT predicting the velocity (noise - image), as in kohya."""

    def __init__(self, config: TrainConfig, weight_dtype: torch.dtype, autocast_dtype: torch.dtype | None):
        self.config = config
        self.autocast_dtype = autocast_dtype
        self.models = load_models(config.base_model, config.text_encoder, config.vae, weight_dtype)
        self.vae = self.models.vae

    def encode_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        return encode_latents(self.models, pixels)

    def to_training(self, device: torch.device) -> None:
        self.models.dit.to(device)
        self.models.text_encoder.to(device)

    def create_network(self) -> LoRANetwork:
        # The attention and MLP layers of the DiT blocks. Not the AdaLN modulation, nor the LLM
        # adapter: kohya's defaults for Anima.
        config = self.config
        return LoRANetwork(
            [],
            self.models.dit,
            lora_dim=config.network_dim,
            alpha=config.network_alpha,
            dropout=config.network_dropout,
            unet_target_modules=["Block"],
            exclude=r"adaln_modulation",
            sai_keys=False,
        )

    def enable_gradient_checkpointing(self) -> list[torch.nn.Module]:
        self.models.dit.enable_gradient_checkpointing()
        self.models.dit.train()  # checkpointing only applies in training mode; the DiT has no dropout
        return list(self.models.dit.blocks)

    def _sigmas(self, count: int, device: torch.device) -> torch.Tensor:
        config = self.config
        if config.timestep_sampling == "uniform":
            return torch.rand(count, device=device)
        sigmas = torch.sigmoid(config.sigmoid_scale * torch.randn(count, device=device))
        if config.timestep_sampling == "shift":
            shift = config.discrete_flow_shift
            sigmas = sigmas * shift / (1 + (shift - 1) * sigmas)
        return sigmas

    def loss(self, batch: list[Item], captions: list[str], device: torch.device) -> torch.Tensor:
        latents = torch.stack([item.latent_params for item in batch]).to(device)
        noise = torch.randn_like(latents)
        sigmas = self._sigmas(len(batch), device)
        s = sigmas.view(-1, 1, 1, 1)
        noisy = (1 - s) * latents + s * noise

        with autocast(device, self.autocast_dtype):
            with torch.no_grad():
                context = encode_prompts(self.models, captions)
            pred = denoise(self.models, noisy.to(self.models.dit.dtype), sigmas, context)

        return F.mse_loss(pred.float(), (noise - latents).float(), reduction="none").mean([1, 2, 3])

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
            self.autocast_dtype,
        )

    def metadata(self) -> dict:
        config = self.config
        return {
            "ss_network_module": "networks.lora_anima",
            "ss_base_model_version": "anima",
            "ss_text_encoder_name": Path(config.text_encoder).name,
            "ss_timestep_sampling": config.timestep_sampling,
            "ss_sigmoid_scale": config.sigmoid_scale,
            "ss_discrete_flow_shift": config.discrete_flow_shift,
            "ss_weighting_scheme": "none",
            "ss_max_token_length": MAX_TOKENS,
            "modelspec.architecture": "anima-preview/lora",
            "modelspec.implementation": "https://huggingface.co/circlestone-labs/Anima",
            "modelspec.prediction_type": "flow",
        }
