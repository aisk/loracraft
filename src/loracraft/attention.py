"""Attention for GPUs that PyTorch has no fused attention kernel for, such as AMD's RDNA2 cards.

There PyTorch computes attention step by step and keeps the whole table of weights, queries by keys,
in float32 for the backward pass: over 1 GB for each layer of a 1024x1024 picture. Here the queries
are taken in slices, and what the backward pass needs is computed again. That is as fast, exact, and
keeps nothing but its inputs. With a fused kernel, `attention` is PyTorch's own.
"""

import functools
import warnings

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.nn.attention import SDPBackend, sdpa_kernel

SLICE_WEIGHTS = 2**26  # attention weights computed at once: 128 MB in float16


@functools.lru_cache
def has_fused_kernel(device: torch.device) -> bool:
    """Whether PyTorch has an attention kernel for this device that does not keep the weights."""
    if device.type != "cuda":
        return True  # nothing is known to be wrong there: leave it to PyTorch
    x = torch.zeros(1, 1, 8, 64, device=device, dtype=torch.float16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # why each kernel cannot be used
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                F.scaled_dot_product_attention(x, x, x)
        except RuntimeError:
            return False
    return True


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`F.scaled_dot_product_attention(q, k, v)` for [B, heads, tokens, channels]."""
    if has_fused_kernel(q.device):
        return F.scaled_dot_product_attention(q, k, v)
    # Heads split off by a transpose leave gaps in memory, with which these products take five times as long.
    return SlicedAttention.apply(q.contiguous(), k.contiguous(), v.contiguous())


def _slices(q: torch.Tensor, k: torch.Tensor):
    rows = max(1, SLICE_WEIGHTS // (q.shape[0] * q.shape[1] * k.shape[2]))
    return [slice(start, start + rows) for start in range(0, q.shape[2], rows)]


def _weights(scaled_q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    # PyTorch sums up in float32 here whatever the type: asking for that would only cost time.
    return torch.softmax(scaled_q @ k.transpose(-1, -2), dim=-1)


class AttentionProcessor:
    """`attention` for the attention layers of Diffusers' U-Net and VAE, as their AttnProcessor2_0 does it."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        if attention_mask is not None or attn.spatial_norm is not None or attn.norm_cross:
            raise NotImplementedError("Not needed by SDXL")
        residual, x = hidden_states, hidden_states
        shape = x.shape
        if x.ndim == 4:
            x = x.flatten(2).transpose(1, 2)
        if attn.group_norm is not None:
            x = attn.group_norm(x.transpose(1, 2)).transpose(1, 2)
        context = x if encoder_hidden_states is None else encoder_hidden_states

        q, k, v = (
            t.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
            for t in (attn.to_q(x), attn.to_k(context), attn.to_v(context))
        )
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        x = attention(q, k, v).transpose(1, 2).flatten(2)
        x = attn.to_out[1](attn.to_out[0](x))
        if len(shape) == 4:
            x = x.transpose(1, 2).reshape(shape)
        if attn.residual_connection:
            x = x + residual
        return x / attn.rescale_output_factor


class SlicedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        ctx.save_for_backward(q, k, v)
        scale = q.shape[-1] ** -0.5
        out = torch.empty((*q.shape[:-1], v.shape[-1]), device=q.device, dtype=v.dtype)
        with torch.autocast(q.device.type, enabled=False):
            for rows in _slices(q, k):
                # Scaled before the product, which could overflow in float16
                out[:, :, rows] = _weights(q[:, :, rows] * scale, k) @ v
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5
        grad_q, grad_k, grad_v = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        with torch.autocast(q.device.type, enabled=False):
            for rows in _slices(q, k):
                scaled_q, g = q[:, :, rows] * scale, grad[:, :, rows]
                weights = _weights(scaled_q, k)
                grad_v += weights.transpose(-1, -2) @ g
                # Through the softmax: weights * (x - sum(weights * x))
                x = g @ v.transpose(-1, -2)
                x -= (weights * x).sum(-1, keepdim=True, dtype=torch.float32).to(x.dtype)
                x *= weights
                grad_q[:, :, rows] = (x @ k) * scale
                grad_k += x.transpose(-1, -2) @ scaled_q
        return grad_q, grad_k, grad_v
