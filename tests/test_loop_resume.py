"""Stopping and resuming a run must train exactly as an uninterrupted one would.

The training loop runs for real on the CPU, with a stand-in model family: a single linear layer
under a LoRA, fed with downsampled pixels as its "latents".
"""

import json

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from loracraft.trainer import loop
from loracraft.trainer.config import TrainConfig
from loracraft.vendor.kohya.lora import LoRANetwork

CAPTIONS = ["tok, red, square, plain", "tok, blue, tall, plain, sky", "tok, green, square, grass, tree"]


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x):
        return self.linear(x)


class FakeVae(torch.nn.Module):
    def enable_tiling(self):
        pass


class FakeFamily:
    """Records the captions of every loss call; touches `stop` or raises at the call numbers given."""

    def __init__(self, run_dir, stop_at=None, crash_at=None):
        self.run_dir, self.stop_at, self.crash_at = run_dir, stop_at, crash_at
        self.vae = FakeVae()
        generator = torch.Generator().manual_seed(0)
        self.block = Block()
        with torch.no_grad():
            for p in self.block.parameters():
                p.copy_(torch.randn(p.shape, generator=generator))
        self.calls: list[list[str]] = []
        self.samples = 0

    def encode_latents(self, pixels):
        return pixels[:, :, ::8, ::8]

    def to_training(self, device):
        pass

    def create_network(self):
        return LoRANetwork([], self.block, lora_dim=2, unet_target_modules=["Block"], sai_keys=False)

    def enable_gradient_checkpointing(self):
        return []

    def loss(self, batch, captions, device):
        self.calls.append(captions)
        if len(self.calls) == self.crash_at:
            raise RuntimeError("crash")
        if len(self.calls) == self.stop_at:
            (self.run_dir / "stop").touch()
        x = torch.stack([item.latent_params.mean(dim=(1, 2)) for item in batch])
        target = torch.randn_like(x)  # stands in for the noise, so the torch RNG must be restored as well
        return ((self.block(x) - target) ** 2).mean(dim=1)

    def sample(self, prompt):
        self.samples += 1
        return Image.new("RGB", (8, 8))

    def metadata(self):
        return {}


def _config(tmp_path, **overrides) -> TrainConfig:
    images = []
    for index, (caption, size) in enumerate(zip(CAPTIONS, [(64, 64), (64, 128), (64, 64)], strict=True)):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", size, (index * 80, 40, 200)).save(path)
        images.append({"path": str(path), "caption": caption})
    return TrainConfig.model_validate(
        {
            "base_model": "unused",
            "images": images,
            "resolution": 256,
            "min_bucket_reso": 64,
            "max_bucket_reso": 512,
            "repeats": 2,
            "epochs": 2,
            "mixed_precision": "no",
            "gradient_checkpointing": False,
            "keep_tokens": 1,
            "sample_prompts": [{"prompt": "tok"}],
            **overrides,
        }
    )


@pytest.fixture
def train(tmp_path, monkeypatch):
    """train(name, config, **family_args) runs the trainer once in tmp_path/name; returns the family."""
    monkeypatch.setattr(loop.devices, "pick_device", lambda: torch.device("cpu"))

    def run_once(name, config, **family_args):
        run_dir = tmp_path / name
        run_dir.mkdir(exist_ok=True)
        (run_dir / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
        family = FakeFamily(run_dir, **family_args)
        monkeypatch.setattr(loop, "load_family", lambda *args: family)
        loop.run(run_dir)
        return family

    return run_once


def _events(run_dir):
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def _step_losses(run_dir) -> dict[int, float]:
    """Loss by step; a step trained again after a crash counts with its last value."""
    return {e["step"]: e["loss"] for e in _events(run_dir) if e["type"] == "step"}


def _final_weights(run_dir):
    (checkpoint,) = sorted((run_dir / "checkpoints").glob("*-000002.safetensors"))
    return load_file(checkpoint)


def _assert_same_training(tmp_path, a, b):
    losses_a, losses_b = _step_losses(tmp_path / a), _step_losses(tmp_path / b)
    assert list(losses_b) == list(range(1, len(losses_a) + 1))
    assert losses_b == pytest.approx(losses_a)
    weights_a, weights_b = _final_weights(tmp_path / a), _final_weights(tmp_path / b)
    assert weights_a.keys() == weights_b.keys()
    for key in weights_a:
        assert torch.equal(weights_a[key], weights_b[key]), key
    assert not (tmp_path / b / "state.pt").exists()


@pytest.mark.parametrize("accumulation", [1, 2])
def test_stopped_and_resumed_run_trains_like_an_uninterrupted_one(tmp_path, train, accumulation):
    config = _config(tmp_path, gradient_accumulation_steps=accumulation)
    whole = train("whole", config)

    # Call 9 is the third of epoch 2 (six batches an epoch), so the epoch's batch order must be restored.
    first = train("split", config, stop_at=9)
    # The stop is noticed between optimizer steps: after call 9, or after call 10 when two calls make a step.
    (done,) = [e for e in _events(tmp_path / "split") if e["type"] == "done"]
    assert done["stopped"] and done["step"] == (9 if accumulation == 1 else 5)
    assert len(first.calls) == (9 if accumulation == 1 else 10)
    assert (tmp_path / "split" / "state.pt").exists()

    (tmp_path / "split" / "stop").unlink()
    second = train("split", config)

    _assert_same_training(tmp_path, "whole", "split")
    # Shuffled captions continue the same sequence, so the caption RNG was restored too.
    assert first.calls + second.calls == whole.calls
    assert second.samples == whole.samples - first.samples  # previews already made are not made again


def test_run_that_crashed_resumes_from_the_last_finished_epoch(tmp_path, train):
    config = _config(tmp_path)
    whole = train("whole", config)
    calls_per_epoch = len(whole.calls) // 2

    with pytest.raises(RuntimeError, match="crash"):
        train("crashed", config, crash_at=calls_per_epoch + 2)
    second = train("crashed", config)

    _assert_same_training(tmp_path, "whole", "crashed")
    assert second.calls == whole.calls[calls_per_epoch:]  # epoch 2 is replayed from its start
    assert second.samples == 1  # only the final epoch's preview: the baseline and epoch 1's exist
