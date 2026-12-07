"""Training configuration: the full, self-contained description of one run."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TrainImage(BaseModel):
    path: str
    caption: str = ""


class SamplePrompt(BaseModel):
    prompt: str
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, multiple_of=8)
    height: int = Field(1024, ge=256, multiple_of=8)
    steps: int = Field(24, ge=1)
    cfg_scale: float = 6.0
    seed: int = 0


class RunSettings(BaseModel):
    """Everything a run is set up with except its images, which come from the dataset when it starts."""

    # Model
    architecture: Literal["sdxl", "anima"] = "sdxl"
    base_model: str  # SDXL: the checkpoint; Anima: the DiT
    vae: str | None = None  # SDXL: overrides the checkpoint's; Anima: the Qwen-Image VAE, required
    text_encoder: str | None = None  # Anima: the Qwen3-0.6B text encoder, required
    prediction_type: Literal["epsilon", "v_prediction"] = "epsilon"
    zero_terminal_snr: bool = False

    # Output
    output_name: str = Field("lora", pattern=r"^[\w.-]+$")  # becomes part of a file name

    # Data
    resolution: int = Field(1024, ge=256)
    min_bucket_reso: int = Field(512, ge=64)
    max_bucket_reso: int = Field(2048, ge=64)
    bucket_reso_steps: int = Field(64, ge=8)
    repeats: int = Field(1, ge=1)
    shuffle_caption: bool = True
    keep_tokens: int = Field(1, ge=0)
    caption_dropout_rate: float = Field(0.0, ge=0, le=1)
    max_token_chunks: int = Field(3, ge=1)  # 3 chunks of 75 tokens, like kohya's max_token_length=225

    # Network
    network_dim: int = Field(16, ge=1)
    network_alpha: float = Field(8, ge=0)
    conv_dim: int | None = Field(None, ge=1)
    conv_alpha: float | None = None
    network_dropout: float | None = None

    # Optimisation
    epochs: int = Field(10, ge=1)
    batch_size: int = Field(1, ge=1)
    gradient_accumulation_steps: int = Field(1, ge=1)
    optimizer: Literal["adamw", "prodigy"] = "adamw"
    unet_lr: float = Field(1e-4, gt=0)
    train_text_encoder: bool = False
    text_encoder_lr: float = Field(5e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    lr_scheduler: Literal["constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear"] = "cosine"
    lr_warmup_steps: int = Field(0, ge=0)
    max_grad_norm: float = Field(1.0, ge=0)
    scale_weight_norms: float | None = None

    # Loss
    # Anima (rectified flow): how training noise levels are drawn. "sigmoid" is logit-normal around
    # the middle, scaled by `sigmoid_scale`; "shift" moves it towards noise by `discrete_flow_shift`.
    timestep_sampling: Literal["sigmoid", "shift", "uniform"] = "sigmoid"
    sigmoid_scale: float = Field(1.0, gt=0)
    discrete_flow_shift: float = Field(1.0, gt=0)
    # SDXL (noise prediction)
    min_snr_gamma: float | None = 5.0
    debiased_estimation: bool = False
    scale_v_pred_loss_like_noise_pred: bool = False
    noise_offset: float | None = None
    adaptive_noise_scale: float | None = None

    # Runtime
    # fp16 is the default: on AMD RDNA2 it measured 3.3x faster than bf16 with identical losses.
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"
    gradient_checkpointing: bool = True
    seed: int = 42

    # Checkpoints and samples
    save_every_n_epochs: int = Field(1, ge=0)  # 0: only the final epoch
    sample_every_n_epochs: int = Field(1, ge=0)  # 0: only the baseline before training
    sample_prompts: list[SamplePrompt] = Field(default_factory=list)


class TrainConfig(RunSettings):
    """The full, self-contained description of one run: its settings and the images it trains on."""

    images: list[TrainImage]

    @model_validator(mode="after")
    def _fit_the_family(self):
        """Check what the family needs, and set what it does not use to values that do nothing.

        A run started from an earlier one inherits its settings, those of another family included;
        neutral values keep the stored config honest about what was trained.
        """
        fields = type(self).model_fields
        if self.architecture == "anima":
            if not self.text_encoder or not self.vae:
                raise ValueError("Anima needs its text encoder (Qwen3-0.6B) and VAE (Qwen-Image) as well as the model")
            if self.train_text_encoder:
                raise ValueError("Training the text encoder is not supported for Anima")
            unused = {name: SDXL_NEUTRAL.get(name, fields[name].default) for name in SDXL_ONLY}
        else:
            unused = {name: fields[name].default for name in ANIMA_ONLY}
        for name, value in unused.items():
            setattr(self, name, value)
        return self

    def steps_per_epoch(self, num_batches: int) -> int:
        return -(-num_batches // self.gradient_accumulation_steps)


# Settings only one family reads (see sdxl.py and anima.py).
ANIMA_ONLY = ("text_encoder", "timestep_sampling", "sigmoid_scale", "discrete_flow_shift")
SDXL_ONLY = (
    "prediction_type",
    "zero_terminal_snr",
    "max_token_chunks",
    "conv_dim",
    "conv_alpha",
    "text_encoder_lr",
    "min_snr_gamma",
    "debiased_estimation",
    "scale_v_pred_loss_like_noise_pred",
    "noise_offset",
    "adaptive_noise_scale",
)
# Where an SDXL default is a technique that is on, the value that turns it off.
SDXL_NEUTRAL = {"min_snr_gamma": None}
