import random

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

from loracraft.trainer import anima
from loracraft.trainer.bucketing import assign_bucket, make_bucket_resolutions
from loracraft.trainer.config import TrainConfig
from loracraft.trainer.data import process_caption
from loracraft.vendor.kohya.sdxl_keys import convert_diffusers_to_sai


def test_buckets_cover_common_shapes():
    buckets = make_bucket_resolutions(1024)
    assert (1024, 1024) in buckets and (832, 1216) in buckets and (1216, 832) in buckets
    assert all(w * h <= 1024 * 1024 and w % 64 == 0 and h % 64 == 0 for w, h in buckets)


def test_assign_bucket_covers_and_centres():
    a = assign_bucket(2000, 3000, make_bucket_resolutions(1024))
    assert a.bucket == (832, 1216)
    assert a.resized[0] >= 832 and a.resized[1] >= 1216
    assert a.crop == ((a.resized[0] - 832) // 2, (a.resized[1] - 1216) // 2)


def test_caption_shuffle_keeps_leading_tokens():
    config = TrainConfig(base_model="x", images=[], keep_tokens=2)
    out = process_caption("trigger, 1girl, a, b, c, d", config, random.Random(0))
    tags = out.split(", ")
    assert tags[:2] == ["trigger", "1girl"] and sorted(tags[2:]) == ["a", "b", "c", "d"]


def test_lora_keys_use_sai_names():
    keys = convert_diffusers_to_sai(
        {
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.alpha": 1,
            "lora_unet_mid_block_attentions_0_proj_in.alpha": 1,
            "lora_unet_up_blocks_0_attentions_2_transformer_blocks_9_ff_net_2.lora_up.weight": 1,
            "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha": 1,
        }
    )
    assert list(keys) == [
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q.alpha",
        "lora_unet_middle_block_1_proj_in.alpha",
        "lora_unet_output_blocks_2_1_transformer_blocks_9_ff_net_2.lora_up.weight",
        "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha",
    ]


def test_loss_weights_stay_finite_with_zero_terminal_snr():
    import torch
    from diffusers import DDPMScheduler

    from loracraft.vendor.kohya import train_functions as ktf

    scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False)
    # The order used by the training loop, which is kohya's.
    ktf.prepare_scheduler_for_custom_training(scheduler, "cpu")
    ktf.fix_noise_scheduler_betas_for_zero_terminal_snr(scheduler)

    assert scheduler.alphas_cumprod[-1] == 0  # the noise schedule itself does reach pure noise
    timesteps = torch.tensor([0, 500, 999])
    for v_prediction in (False, True):
        weighted = ktf.apply_snr_weight(torch.ones(3), timesteps, scheduler, 5.0, v_prediction)
        assert torch.isfinite(weighted).all() and (weighted > 0).all()


def test_anima_needs_its_text_encoder_and_vae():
    import pytest

    with pytest.raises(ValueError, match="text encoder"):
        TrainConfig(architecture="anima", base_model="dit", vae="vae", images=[])
    config = TrainConfig(architecture="anima", base_model="dit", vae="vae", text_encoder="te", images=[])
    assert config.architecture == "anima"
    assert TrainConfig(base_model="x", images=[]).architecture == "sdxl"  # runs made before Anima existed


def test_settings_of_the_other_family_are_turned_off():
    sdxl = dict(min_snr_gamma=5.0, noise_offset=0.05, prediction_type="v_prediction", conv_dim=8)
    anima = dict(timestep_sampling="shift", discrete_flow_shift=3.0, sigmoid_scale=1.5, text_encoder="te")

    config = TrainConfig(architecture="anima", base_model="dit", vae="vae", images=[], **sdxl, **anima)
    assert (config.min_snr_gamma, config.noise_offset, config.prediction_type, config.conv_dim) == (
        None,
        None,
        "epsilon",
        None,
    )
    assert (config.timestep_sampling, config.discrete_flow_shift, config.text_encoder) == ("shift", 3.0, "te")

    config = TrainConfig(base_model="xl", images=[], **sdxl, **anima)
    assert (config.min_snr_gamma, config.noise_offset, config.prediction_type, config.conv_dim) == (
        5.0,
        0.05,
        "v_prediction",
        8,
    )
    assert (config.timestep_sampling, config.discrete_flow_shift, config.text_encoder) == ("sigmoid", 1.0, None)


def _tiny_anima():
    import torch

    from loracraft.vendor.kohya import anima_models

    torch.manual_seed(0)
    config = anima_models.ANIMA_CONFIG | {"model_channels": 96, "num_heads": 2, "num_blocks": 2, "adaln_lora_dim": 8}
    config["use_llm_adapter"] = False
    return anima_models.Anima(**config)


def test_anima_predicts_a_latent_of_the_input_shape():
    import torch

    dit = _tiny_anima()
    x = torch.randn(2, 16, 1, 12, 8)
    out = dit(x, torch.tensor([0.3, 0.9]), torch.randn(2, 512, 1024))
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_anima_lora_covers_attention_and_mlp_with_comfyui_names():
    from loracraft.vendor.kohya.lora import LoRANetwork

    dit = _tiny_anima()
    network = LoRANetwork(
        [], dit, lora_dim=4, unet_target_modules=["Block"], exclude=r"adaln_modulation", sai_keys=False
    )
    names = {lora.lora_name for lora in network.unet_loras}
    # ComfyUI maps `lora_unet_` + the weight's path with dots as underscores onto the DiT.
    weights = {
        "lora_unet_" + key.removesuffix(".weight").replace(".", "_")
        for key in dit.state_dict()
        if key.startswith("blocks.") and (key.endswith("_proj.weight") or ".mlp.layer" in key)
    }
    assert names == weights and len(names) == 2 * 10


def test_anima_guidance_gives_the_same_picture_in_one_pass_or_two():
    from types import SimpleNamespace

    import torch

    from loracraft.trainer import anima

    dit = _tiny_anima().eval()
    models = SimpleNamespace(dit=dit)
    context = torch.randn(2, 512, 1024)
    together = anima.sample_latents(models, context, 64, 96, 3, 4.0, seed=1)
    in_turn = anima.sample_latents(models, context, 64, 96, 3, 4.0, seed=1, one_by_one=True)
    assert together.shape == (1, 16, 12, 8)
    assert torch.allclose(together, in_turn, atol=1e-4)


@pytest.mark.parametrize("prefix", ["", "model."])
def test_the_text_encoder_is_complete_after_loading(tmp_path, prefix):
    # load_text_encoder relies on how Transformers builds Qwen3: this fails when that changes.
    config = Qwen3Config(
        vocab_size=30,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    saved = Qwen3Model(config).eval()
    save_file(
        {prefix + name: tensor.clone() for name, tensor in saved.state_dict().items()}, tmp_path / "te.safetensors"
    )
    loaded = anima.load_text_encoder(str(tmp_path / "te.safetensors"), config, torch.float32).eval()
    assert not [name for name, buffer in loaded.named_buffers() if buffer.is_meta]
    ids = torch.arange(6)[None]
    assert torch.equal(loaded(ids).last_hidden_state, saved(ids).last_hidden_state)
