"""The generation worker, with a stand-in for the model; and prompt weights, with tiny text encoders."""

import json
import string

import pytest
import torch
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from loracraft.generator import sdxl, worker
from loracraft.generator.config import GenerationConfig, LocalSource
from loracraft.trainer import sdxl as trainer_sdxl


class FakeVae:
    def enable_tiling(self):
        pass


class FakeDrawer:
    """Raises for the prompt "bad", and touches `stop` for "stop"."""

    def __init__(self, batch_dir):
        self.batch_dir, self.vae, self.drawn = batch_dir, FakeVae(), []

    def draw(self, image):
        if image.prompt == "bad":
            raise ValueError("cannot draw this")
        if image.prompt == "stop":
            (self.batch_dir / "stop").touch()
        self.drawn.append(image.index)
        return Image.new("RGB", (8, 8), (image.seed, 0, 0))


@pytest.fixture
def draw(tmp_path, monkeypatch):
    """draw(*prompts) runs the worker once on tmp_path, one image per prompt; returns the drawer."""
    monkeypatch.setattr(worker.devices, "pick_device", lambda: torch.device("cpu"))

    def run_once(*prompts):
        config = GenerationConfig(
            source=LocalSource(base_model="unused"),
            images=[{"index": i, "prompt": prompt, "seed": i} for i, prompt in enumerate(prompts)],
        )
        (tmp_path / "config.json").write_text(config.model_dump_json(), encoding="utf-8")
        drawer = FakeDrawer(tmp_path)
        monkeypatch.setattr(worker, "load_drawer", lambda *args: drawer)
        worker.run(tmp_path)
        return drawer

    return run_once


def events(batch_dir, *types):
    lines = (batch_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e for e in map(json.loads, lines) if e["type"] in types]


def test_every_image_is_drawn_and_reported(tmp_path, draw):
    assert draw("a", "b").drawn == [0, 1]
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["0.png", "1.png"]
    assert [e["index"] for e in events(tmp_path, "image")] == [0, 1]
    assert [e["stopped"] for e in events(tmp_path, "done")] == [False]
    assert not (tmp_path / "pid").exists()


def test_a_stopped_batch_carries_on_with_what_is_missing(tmp_path, draw):
    assert draw("a", "stop", "c", "d").drawn == [0, 1]
    assert events(tmp_path, "done")[-1]["stopped"] is True
    (tmp_path / "stop").unlink()
    (tmp_path / "images" / "2.tmp").write_bytes(b"half an image")  # a worker killed while saving
    assert draw("a", "b", "c", "d").drawn == [2, 3]
    assert events(tmp_path, "done")[-1]["stopped"] is False
    with Image.open(tmp_path / "images" / "2.png") as image:
        assert image.getpixel((0, 0)) == (2, 0, 0)
    assert draw("a", "b", "c", "d").drawn == []  # nothing left: ends well without loading a model


def test_one_failed_image_is_reported_and_skipped(tmp_path, draw):
    assert draw("bad", "b", "bad", "bad", "e").drawn == [1, 4]
    assert [(e["index"], e["message"]) for e in events(tmp_path, "image_error")][0] == (
        0,
        "ValueError: cannot draw this",
    )
    assert events(tmp_path, "done") and not events(tmp_path, "error")


@pytest.mark.parametrize("prompts", [("a", "bad", "bad", "bad", "e"), ("bad",)])
def test_a_batch_that_only_fails_ends_in_an_error(tmp_path, draw, prompts):
    with pytest.raises(RuntimeError):
        draw(*prompts)
    assert events(tmp_path, "error") and not events(tmp_path, "done")
    assert not (tmp_path / "images" / "4.png").exists()


def test_a_model_that_does_not_load_fails_the_batch(tmp_path, draw, monkeypatch):
    def broken(*args):
        raise OSError("not a model")

    draw("a")
    (tmp_path / "images" / "0.png").unlink()
    monkeypatch.setattr(worker, "load_drawer", broken)
    with pytest.raises(OSError):
        worker.run(tmp_path)
    assert events(tmp_path, "error")[-1]["message"] == "OSError: not a model"


def test_karras_spacing_is_refused_with_zero_terminal_snr():
    source = {"base_model": "x", "prediction_type": "v_prediction", "zero_terminal_snr": True}
    with pytest.raises(ValueError, match="Karras"):
        GenerationConfig(source=source, sampling={"sampler": "dpmpp_2m_karras"}, images=[])


@pytest.mark.parametrize("sampler", ["euler_a", "euler", "dpmpp_2m_karras"])
@pytest.mark.parametrize("zero_snr", [False, True])
def test_schedulers_start_from_the_noise_the_model_expects(sampler, zero_snr):
    if zero_snr and sampler == "dpmpp_2m_karras":
        return
    source = LocalSource(base_model="x", prediction_type="v_prediction", zero_terminal_snr=zero_snr)
    scheduler = sdxl.make_scheduler(source, sampler)
    scheduler.set_timesteps(20)
    assert scheduler.config.prediction_type == "v_prediction"
    assert torch.isfinite(scheduler.sigmas).all()
    assert (int(scheduler.timesteps[0]) == 999) == (zero_snr or sampler == "dpmpp_2m_karras")


# --- Prompt weights --------------------------------------------------------


@pytest.fixture(scope="module")
def models():
    """SDXL's two text encoders in miniature, over a vocabulary of single characters."""
    characters = [*string.ascii_lowercase, *string.digits, *",.():-"]
    tokens = [*characters, *(c + "</w>" for c in characters), "<|startoftext|>", "<|endoftext|>"]
    vocabulary = {token: i for i, token in enumerate(tokens)}
    torch.manual_seed(0)
    encoders = []
    for kind, width in ((CLIPTextModel, 8), (CLIPTextModelWithProjection, 12)):
        config = CLIPTextConfig(
            vocab_size=len(vocabulary),
            hidden_size=width,
            intermediate_size=16,
            projection_dim=12,
            num_hidden_layers=3,
            num_attention_heads=2,
            bos_token_id=vocabulary["<|startoftext|>"],
            eos_token_id=vocabulary["<|endoftext|>"],
        )
        encoders.append(kind(config).eval())
    tokenizers = [CLIPTokenizer(vocab=vocabulary, merges=[]) for _ in encoders]
    tokenizers[1].pad_token = "a"  # the two pad differently, as SDXL's do
    return trainer_sdxl.SdxlModels(unet=None, vae=None, text_encoders=encoders, tokenizers=tokenizers)


@torch.no_grad()
def test_prompts_without_weights_are_encoded_as_in_training(models):
    prompts = ["", "cat, red hat, " * 12]
    embeds, pooled = sdxl.encode_prompts(models, prompts)
    expected, expected_pooled = trainer_sdxl.encode_prompts(models, prompts, max_chunks=3)
    assert torch.equal(embeds, expected) and torch.equal(pooled, expected_pooled)

    escaped, _ = sdxl.encode_prompts(models, [r"miku \(cat\)"])
    assert torch.equal(escaped, trainer_sdxl.encode_prompts(models, ["miku (cat)"])[0])


@torch.no_grad()
def test_weights_scale_their_words_and_keep_the_mean(models):
    plain, pooled = trainer_sdxl.encode_prompts(models, ["cat, hat", "dog"])
    weighted, weighted_pooled = sdxl.encode_prompts(models, ["cat, (hat:1.5)", "dog"])
    assert torch.equal(pooled, weighted_pooled)
    assert torch.equal(plain[1], weighted[1])
    for part in (slice(0, 8), slice(8, 20)):  # each encoder on its own
        before, after = plain[0, :, part], weighted[0, :, part]
        assert torch.allclose(before.mean(), after.mean(), atol=1e-5)
        ratio = (after / before).mean(-1)
        # start, c a t , h a t: a token each
        assert torch.allclose(ratio[5:8] / ratio[0], torch.tensor(1.5), atol=1e-3)
        assert torch.allclose(ratio[1:5] / ratio[0], torch.tensor(1.0), atol=1e-3)


@torch.no_grad()
def test_long_prompts_are_not_cut_and_all_are_padded_alike(models):
    long = "a, " * 200  # 400 tokens
    embeds, _ = sdxl.encode_prompts(models, ["x", long + "(z:2)"])
    assert embeds.shape == (2, 6 * 77, 20)
