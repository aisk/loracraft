"""Merging LoRAs into the model that draws, checked against the trainer's own way of applying them."""

import copy

import pytest
import torch
from diffusers import UNet2DConditionModel
from safetensors.torch import load_file, save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

from loracraft.generator.config import LoraFile
from loracraft.generator.lora import merge
from loracraft.vendor.kohya.lora import LoRANetwork


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    unet = UNet2DConditionModel(  # SDXL's layout, which the names in LoRA files follow, but tiny
        block_out_channels=(8, 16, 16),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=4,
        attention_head_dim=4,
        cross_attention_dim=12,
        use_linear_projection=True,
    ).eval()
    text = CLIPTextConfig(
        vocab_size=50, hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, projection_dim=8
    )
    return unet, CLIPTextModel(text).eval(), CLIPTextModelWithProjection(text).eval()


def parts(models):
    return dict(zip(("lora_unet", "lora_te1", "lora_te2"), models, strict=True))


@torch.no_grad()
def outputs(models):
    unet, first, second = models
    ids = torch.arange(6)[None]
    noise = torch.linspace(-1, 1, 4 * 16 * 16).reshape(1, 4, 16, 16)
    context = torch.linspace(-1, 1, 5 * 12).reshape(1, 5, 12)
    return unet(noise, 10, context).sample, first(ids).last_hidden_state, second(ids).text_embeds


@pytest.fixture(scope="module")
def trained(models, tmp_path_factory):
    """A LoRA file as the trainer saves it, and what the models give with it at strength 0.7."""
    path = tmp_path_factory.mktemp("lora") / "lora.safetensors"
    hooked = copy.deepcopy(models)
    network = LoRANetwork(
        list(hooked[1:]), hooked[0], multiplier=0.7, lora_dim=4, alpha=2, conv_lora_dim=2, conv_alpha=1
    )
    network.apply_to()
    for lora in network.text_encoder_loras + network.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.1)
    network.save_weights(path, None, {})
    return path, outputs(hooked)


def test_a_merged_lora_does_what_the_trained_one_did(models, trained):
    path, expected = trained
    merged = copy.deepcopy(models)
    merge([LoraFile(path=str(path), weight=0.7)], parts(merged))
    for got, want, without in zip(outputs(merged), expected, outputs(models), strict=True):
        assert torch.allclose(got, want, atol=1e-4)
        assert not torch.allclose(got, without, atol=1e-3)


def test_saved_files_name_the_text_encoders_as_other_programs_do(trained):
    layers = {name.split("_layers_")[0] for name in load_file(trained[0]) if name.startswith("lora_te")}
    assert layers == {"lora_te1_text_model_encoder", "lora_te2_text_model_encoder"}


def test_files_saved_after_the_names_of_transformers_5_still_work(models, trained, tmp_path):
    path, expected = trained
    old = {name.replace("lora_te1_text_model_", "lora_te1_"): tensor for name, tensor in load_file(path).items()}
    save_file(old, tmp_path / "old.safetensors")
    merged = copy.deepcopy(models)
    merge([LoraFile(path=str(tmp_path / "old.safetensors"), weight=0.7)], parts(merged))
    assert torch.allclose(outputs(merged)[1], expected[1], atol=1e-4)


def test_loras_add_up(models, trained):
    path, expected = trained
    merged = copy.deepcopy(models)
    merge([LoraFile(path=str(path), weight=w) for w in (1.0, -0.3)], parts(merged))
    assert torch.allclose(outputs(merged)[0], expected[0], atol=1e-4)


def test_names_of_other_trainers_are_understood(models, tmp_path):
    unet = copy.deepcopy(models[0])
    name = "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k"
    before = unet.get_submodule(name).weight.clone()
    down, up = torch.randn(2, 12), torch.randn(16, 2)
    path = tmp_path / "peft.safetensors"
    save_file({f"unet.{name}.lora_A.weight": down, f"unet.{name}.lora_B.weight": up}, path)
    merge([LoraFile(path=str(path))], {"lora_unet": unet})
    assert torch.allclose(unet.get_submodule(name).weight, before + up @ down, atol=1e-5)


def test_files_that_do_not_fit_are_refused(models, trained, tmp_path):
    other = tmp_path / "other.safetensors"
    save_file({"lora_unet_blocks_0_x.lora_down.weight": torch.ones(1, 2)}, other)
    with pytest.raises(ValueError, match="another kind of model"):
        merge([LoraFile(path=str(other))], parts(models))
    dora = tmp_path / "dora.safetensors"
    save_file(load_file(trained[0]) | {"lora_unet_x.dora_scale": torch.ones(1)}, dora)
    with pytest.raises(ValueError, match="not supported"):
        merge([LoraFile(path=str(dora))], parts(models))
