"""Attention computed in slices, against PyTorch's own."""

import pytest
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel

from loracraft import attention
from loracraft.vendor.kohya.anima_models import RMSNorm


@pytest.fixture
def sliced(monkeypatch):
    monkeypatch.setattr(attention, "has_fused_kernel", lambda device: False)
    monkeypatch.setattr(attention, "SLICE_WEIGHTS", 2 * 3 * 7 * 4)  # four queries at a time


def results(function, *inputs):
    inputs = [x.detach().requires_grad_() for x in inputs]
    out = function(*inputs)
    weights = torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)
    return out, *torch.autograd.grad((out * weights).sum(), inputs)


def test_slices_give_the_same_values_and_gradients(sliced):
    torch.manual_seed(0)
    q = torch.randn(2, 10, 3, 8, dtype=torch.float64).transpose(1, 2)  # split into heads: not contiguous
    k, v = (torch.randn(2, 3, 7, 8, dtype=torch.float64) for _ in range(2))
    for got, want in zip(
        results(attention.attention, q, k, v), results(F.scaled_dot_product_attention, q, k, v), strict=True
    ):
        assert torch.allclose(got, want, atol=1e-6)  # the softmax gradient is summed up in float32


def test_diffusers_models_give_the_same_with_our_processor(sliced):
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(8, 16),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=4,
        attention_head_dim=4,
        cross_attention_dim=12,
        use_linear_projection=True,
    ).eval()
    vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=4).eval()
    x, context = torch.randn(1, 4, 8, 8), torch.randn(1, 5, 12)

    def run():
        with torch.no_grad():
            return unet(x, 10, context).sample, vae.decode(x).sample

    before = run()
    unet.set_attn_processor(attention.AttentionProcessor())
    vae.set_attn_processor(attention.AttentionProcessor())
    for got, want in zip(run(), before, strict=True):
        assert torch.allclose(got, want, atol=1e-5)


def test_rms_norm_has_the_gradient_autograd_finds():
    torch.manual_seed(0)
    norm = RMSNorm(8, eps=1e-6)
    torch.nn.init.normal_(norm.weight)
    x = torch.randn(2, 5, 8)
    plain = results(lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * norm.weight, x)
    for got, want in zip(results(norm, x), plain, strict=True):
        assert torch.allclose(got, want, atol=1e-5)
