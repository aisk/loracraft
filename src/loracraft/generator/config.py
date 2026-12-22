"""What one batch of images is drawn from: a full description, leaving the worker nothing to decide.

The directory with this configuration in it, and the images and events a worker writes back, are all
the server knows of how images are made. Images from elsewhere (an image API, an agent on this
machine) would be another `source.kind` with another worker on the same kind of directory, and would
not wait for the GPU. Only "local" exists.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Sampler = Literal["euler_a", "dpmpp_2m_karras", "euler"]


class LoraFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    weight: float = Field(1.0, ge=-2, le=2)


class LocalSource(BaseModel):
    """A base model on this machine, drawn with by diffusers."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["local"] = "local"
    architecture: Literal["sdxl", "anima"] = "sdxl"
    base_model: str  # SDXL: the checkpoint; Anima: the DiT
    vae: str | None = None  # SDXL: overrides the checkpoint's; Anima: the Qwen-Image VAE, required
    text_encoder: str | None = None  # Anima: the Qwen3-0.6B text encoder, required
    prediction_type: Literal["epsilon", "v_prediction"] = "epsilon"
    zero_terminal_snr: bool = False
    loras: list[LoraFile] = Field([], max_length=8)  # for this architecture, on top of the base model

    @model_validator(mode="after")
    def _complete(self):
        if self.architecture == "anima" and not (self.text_encoder and self.vae):
            raise ValueError("Anima needs its text encoder (Qwen3-0.6B) and VAE (Qwen-Image) as well as the model")
        return self


class Sampling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sampler: Sampler = "euler_a"  # SDXL only: Anima has one of its own
    steps: int = Field(28, ge=1, le=150)
    cfg_scale: float = Field(5.5, ge=1, le=30)


class ImageSpec(BaseModel):
    index: int = Field(ge=0)  # names the file: images/<index>.png
    prompt: str
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=2048, multiple_of=16)
    height: int = Field(1024, ge=256, le=2048, multiple_of=16)
    seed: int = Field(0, ge=0, lt=2**63)


class GenerationConfig(BaseModel):
    source: LocalSource
    sampling: Sampling = Sampling()
    images: list[ImageSpec]

    @model_validator(mode="after")
    def _sampler_suits_the_model(self):
        if self.source.architecture == "sdxl" and self.source.zero_terminal_snr:
            if self.sampling.sampler == "dpmpp_2m_karras":
                # Karras spacing starts at a sigma of 4096 there and wastes half the steps on pure noise.
                raise ValueError("DPM++ 2M Karras does not work with a zero-terminal-SNR model; use Euler or Euler a")
        return self
