# Adapted from kohya-ss/sd-scripts library/anima_models.py (Apache-2.0). Modified: see README.md.
#
# Anima: the Cosmos-Predict2 MiniTrainDIT (28 blocks, AdaLN-LoRA modulation, 3D RoPE) with the LLM
# adapter that turns Qwen3-0.6B hidden states into the T5-like context the DiT cross-attends to.

import contextlib
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ...attention import attention

# The only Anima configuration released so far (28 blocks, 2048 channels).
ANIMA_CONFIG = {
    "max_img_h": 512,
    "max_img_w": 512,
    "max_frames": 128,
    "in_channels": 16,
    "out_channels": 16,
    "patch_spatial": 2,
    "patch_temporal": 1,
    "model_channels": 2048,
    "concat_padding_mask": True,
    "crossattn_emb_channels": 1024,
    "use_adaln_lora": True,
    "adaln_lora_dim": 256,
    "num_blocks": 28,
    "num_heads": 16,
    "rope_h_extrapolation_ratio": 4.0,
    "rope_w_extrapolation_ratio": 4.0,
    "rope_t_extrapolation_ratio": 1.0,
    "rope_enable_fps_modulation": False,
    "use_llm_adapter": True,
}


# RoPE for the DiT
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """`t` is [B, S, H, D]; `freqs` is [S, 1, 1, D']. The first D' channels are rotated."""
    cur_seq_len = t.shape[1]
    assert cur_seq_len <= freqs.shape[0], f"Rotary Embeddings only supported up to {freqs.shape[0]} sequence length!"
    freqs = freqs[:cur_seq_len].transpose(0, 1)
    cos_ = torch.cos(freqs).to(t.dtype)
    sin_ = torch.sin(freqs).to(t.dtype)

    rot_dim = freqs.shape[-1]
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * cos_) + (_rotate_half(t) * sin_)
    return torch.cat((t, t_pass), dim=-1)


def _float32_under_fp16(x: torch.Tensor, use_fp32: bool):
    """Autocast to float32 when computing in fp16; otherwise leave the surrounding autocast alone.

    Upstream passes `enabled=use_fp32`, which under bf16 switches autocast off altogether.
    """
    return torch.autocast(device_type=x.device.type, dtype=torch.float32) if use_fp32 else contextlib.nullcontext()


# Basic building blocks
class _RMSNormalize(torch.autograd.Function):
    """x / rms(x) in float32, returned in the type of x. Keeps x alone for the backward pass, where
    autograd would keep several float32 copies of it."""

    @staticmethod
    def forward(ctx, x, eps):
        ctx.save_for_backward(x)
        ctx.eps = eps
        full = x.float()
        return (full * torch.rsqrt(full.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        full, grad = x.float(), grad.float()
        scale = torch.rsqrt(full.pow(2).mean(-1, keepdim=True) + ctx.eps)
        return (scale * (grad - full * scale.pow(2) * (full * grad).mean(-1, keepdim=True))).type_as(x), None


class RMSNorm(torch.nn.Module):
    """RMS Normalization for DiT blocks."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            return _RMSNormalize.apply(x, self.eps) * self.weight


class GPT2FeedForward(nn.Module):
    """GELU feedforward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


class Attention(nn.Module):
    """Multi-head attention with QK-norm; RoPE on self-attention only."""

    def __init__(self, query_dim: int, context_dim: Optional[int] = None, n_heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None

        context_dim = query_dim if context_dim is None else context_dim
        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None, rope_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        context = x if context is None else context
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)
        q, k, v = (t.unflatten(-1, (self.n_heads, self.head_dim)) for t in (q, k, v))  # [B, S, H, D]

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.is_selfattn and rope_emb is not None:
            q = apply_rotary_pos_emb(q, rope_emb)
            k = apply_rotary_pos_emb(k, rope_emb)

        if q.dtype != v.dtype and torch.is_autocast_enabled():
            q, k = q.to(v.dtype), k.to(v.dtype)  # the norms return float32 under fp16 autocast
        out = attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.output_proj(out.transpose(1, 2).flatten(2))


class VideoRopePosition3DEmb(nn.Module):
    """3D Rotary Position Embedding for video (T, H, W) dimensions."""

    def __init__(
        self,
        *,
        head_dim: int,
        len_h: int,
        len_w: int,
        len_t: int,
        h_extrapolation_ratio: float = 1.0,
        w_extrapolation_ratio: float = 1.0,
        t_extrapolation_ratio: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("seq", torch.arange(max(len_h, len_w, len_t), dtype=torch.float))
        self.max_h = len_h
        self.max_w = len_w
        dim = head_dim
        dim_h = dim // 6 * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t, f"bad dim: {dim} != {dim_h} + {dim_w} + {dim_t}"
        self.register_buffer(
            "dim_spatial_range", torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h, persistent=True
        )
        self.register_buffer(
            "dim_temporal_range", torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t, persistent=True
        )

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))

    def forward(self, x_B_T_H_W_C: torch.Tensor) -> torch.Tensor:
        h_spatial_freqs = 1.0 / ((10000.0 * self.h_ntk_factor) ** self.dim_spatial_range)
        w_spatial_freqs = 1.0 / ((10000.0 * self.w_ntk_factor) ** self.dim_spatial_range)
        temporal_freqs = 1.0 / ((10000.0 * self.t_ntk_factor) ** self.dim_temporal_range)

        _, T, H, W, _ = x_B_T_H_W_C.shape
        assert H <= self.max_h and W <= self.max_w, (
            f"Input dimensions (H={H}, W={W}) exceed the maximum dimensions (max_h={self.max_h}, max_w={self.max_w})"
        )
        half_emb_h = torch.outer(self.seq[:H], h_spatial_freqs)
        half_emb_w = torch.outer(self.seq[:W], w_spatial_freqs)
        half_emb_t = torch.outer(self.seq[:T], temporal_freqs)

        em_T_H_W_D = torch.cat(
            [
                half_emb_t[:, None, None, :].expand(T, H, W, -1),
                half_emb_h[None, :, None, :].expand(T, H, W, -1),
                half_emb_w[None, None, :, :].expand(T, H, W, -1),
            ]
            * 2,
            dim=-1,
        )
        return em_T_H_W_D.reshape(T * H * W, 1, 1, -1).float()


class Timesteps(nn.Module):
    """Sinusoidal timestep features."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        assert timesteps_B_T.ndim == 2, f"Expected 2D input, got {timesteps_B_T.ndim}"
        in_dtype = timesteps_B_T.dtype
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - 0.0)

        emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
        return emb.to(dtype=in_dtype).reshape(timesteps_B_T.shape[0], timesteps_B_T.shape[1], -1)


class TimestepEmbedding(nn.Module):
    """Projects timestep features to model dimension, with optional AdaLN-LoRA."""

    def __init__(self, in_features: int, out_features: int, use_adaln_lora: bool = False):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, out_features, bias=not use_adaln_lora)
        self.activation = nn.SiLU()
        self.use_adaln_lora = use_adaln_lora
        if use_adaln_lora:
            self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)
        else:
            self.linear_2 = nn.Linear(out_features, out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        if self.use_adaln_lora:
            return sample, emb
        return emb, None


class PatchEmbed(nn.Module):
    """Patch embedding: (B, C, T, H, W) -> (B, T', H', W', D)"""

    def __init__(self, spatial_patch_size: int, temporal_patch_size: int, in_channels: int, out_channels: int):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        # Index 1, as in the original nn.Sequential(Rearrange, Linear), so that the weight names match.
        self.proj = nn.Sequential(
            nn.Identity(),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        r, m = self.temporal_patch_size, self.spatial_patch_size
        assert H % m == 0 and W % m == 0, f"H,W {(H, W)} should be divisible by spatial_patch_size {m}"
        assert T % r == 0
        # b c (t r) (h m) (w n) -> b t h w (c r m n)
        x = x.reshape(B, C, T // r, r, H // m, m, W // m, m).permute(0, 2, 4, 6, 1, 3, 5, 7)
        return self.proj(x.reshape(B, T // r, H // m, W // m, -1))


class FinalLayer(nn.Module):
    """Final layer with AdaLN modulation."""

    def __init__(
        self,
        hidden_size: int,
        spatial_patch_size: int,
        temporal_patch_size: int,
        out_channels: int,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False
        )
        self.hidden_size = hidden_size
        self.use_adaln_lora = use_adaln_lora
        if use_adaln_lora:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 2 * hidden_size, bias=False),
            )
        else:
            self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=False))

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        use_fp32: bool = False,
    ):
        # AdaLN modulation in float32 under fp16, where these Linear layers would overflow
        with _float32_under_fp16(x_B_T_H_W_D, use_fp32):
            if self.use_adaln_lora:
                assert adaln_lora_B_T_3D is not None
                shift_B_T_D, scale_B_T_D = (
                    self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]
                ).chunk(2, dim=-1)
            else:
                shift_B_T_D, scale_B_T_D = self.adaln_modulation(emb_B_T_D).chunk(2, dim=-1)

        shift, scale = shift_B_T_D[:, :, None, None, :], scale_B_T_D[:, :, None, None, :]
        return self.linear(self.layer_norm(x_B_T_H_W_D) * (1 + scale) + shift)


class Block(nn.Module):
    """Transformer block with self-attention + cross-attention + MLP, each modulated by AdaLN.

    Each sublayer: x = x + gate * sublayer(norm(x) * (1 + scale) + shift)
    """

    def __init__(
        self,
        x_dim: int,
        context_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
    ):
        super().__init__()
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(x_dim, None, num_heads, x_dim // num_heads)

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(x_dim, context_dim, num_heads, x_dim // num_heads)

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.use_adaln_lora = use_adaln_lora

        def modulation() -> nn.Sequential:
            if use_adaln_lora:
                return nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(x_dim, adaln_lora_dim, bias=False),
                    nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
                )
            return nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))

        self.adaln_modulation_self_attn = modulation()
        self.adaln_modulation_cross_attn = modulation()
        self.adaln_modulation_mlp = modulation()

        self.gradient_checkpointing = False

    def _forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        use_fp32: bool,
        rope_emb_L_1_1_D: Optional[torch.Tensor],
        adaln_lora_B_T_3D: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if use_fp32:
            # The residual stream stays float32 for stability; each module casts back to fp16 under autocast.
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        # AdaLN modulation in float32 under fp16, where these Linear layers would overflow
        with _float32_under_fp16(x_B_T_H_W_D, use_fp32):

            def modulate(layer):
                out = layer(emb_B_T_D)
                if self.use_adaln_lora:
                    out = out + adaln_lora_B_T_3D
                return [p[:, :, None, None, :] for p in out.chunk(3, dim=-1)]  # (B, T, D) -> (B, T, 1, 1, D)

            shift_sa, scale_sa, gate_sa = modulate(self.adaln_modulation_self_attn)
            shift_ca, scale_ca, gate_ca = modulate(self.adaln_modulation_cross_attn)
            shift_mlp, scale_mlp, gate_mlp = modulate(self.adaln_modulation_mlp)

        B, T, H, W, D = x_B_T_H_W_D.shape

        def tokens(x):  # b t h w d -> b (t h w) d
            return x.reshape(B, T * H * W, D)

        def grid(x):  # b (t h w) d -> b t h w d
            return x.reshape(B, T, H, W, D)

        normalized = self.layer_norm_self_attn(x_B_T_H_W_D) * (1 + scale_sa) + shift_sa
        result = grid(self.self_attn(tokens(normalized), None, rope_emb=rope_emb_L_1_1_D))
        x_B_T_H_W_D = x_B_T_H_W_D + gate_sa * result

        normalized = self.layer_norm_cross_attn(x_B_T_H_W_D) * (1 + scale_ca) + shift_ca
        result = grid(self.cross_attn(tokens(normalized), crossattn_emb, rope_emb=rope_emb_L_1_1_D))
        x_B_T_H_W_D = result * gate_ca + x_B_T_H_W_D

        normalized = self.layer_norm_mlp(x_B_T_H_W_D) * (1 + scale_mlp) + shift_mlp
        x_B_T_H_W_D = x_B_T_H_W_D + gate_mlp * self.mlp(normalized)
        return x_B_T_H_W_D

    def forward(self, *args) -> torch.Tensor:
        if self.training and self.gradient_checkpointing:
            return torch_checkpoint(self._forward, *args, use_reentrant=False)
        return self._forward(*args)


class Anima(nn.Module):
    """Cosmos-Predict2 DiT with the LLM adapter, for images (T = 1)."""

    LATENT_CHANNELS = 16

    def __init__(
        self,
        max_img_h: int,
        max_img_w: int,
        max_frames: int,
        in_channels: int,
        out_channels: int,
        patch_spatial: int,
        patch_temporal: int,
        concat_padding_mask: bool = True,
        model_channels: int = 768,
        num_blocks: int = 10,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        crossattn_emb_channels: int = 1024,
        use_adaln_lora: bool = False,
        adaln_lora_dim: int = 256,
        rope_h_extrapolation_ratio: float = 1.0,
        rope_w_extrapolation_ratio: float = 1.0,
        rope_t_extrapolation_ratio: float = 1.0,
        rope_enable_fps_modulation: bool = False,
        use_llm_adapter: bool = False,
    ) -> None:
        super().__init__()
        assert not rope_enable_fps_modulation, "fps modulation is only for video"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal
        self.model_channels = model_channels
        self.concat_padding_mask = concat_padding_mask
        self.use_llm_adapter = use_llm_adapter

        self.x_embedder = PatchEmbed(
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            in_channels=in_channels + 1 if concat_padding_mask else in_channels,
            out_channels=model_channels,
        )
        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            len_h=max_img_h // patch_spatial,
            len_w=max_img_w // patch_spatial,
            len_t=max_frames // patch_temporal,
            h_extrapolation_ratio=rope_h_extrapolation_ratio,
            w_extrapolation_ratio=rope_w_extrapolation_ratio,
            t_extrapolation_ratio=rope_t_extrapolation_ratio,
        )
        self.use_adaln_lora = use_adaln_lora
        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels, use_adaln_lora=use_adaln_lora),
        )

        if self.use_llm_adapter:
            self.llm_adapter = LLMAdapter(source_dim=1024, target_dim=1024, model_dim=1024, num_layers=6, self_attn=True)

        self.blocks = nn.ModuleList(
            [
                Block(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_adaln_lora=use_adaln_lora,
                    adaln_lora_dim=adaln_lora_dim,
                )
                for _ in range(num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=model_channels,
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            out_channels=out_channels,
            use_adaln_lora=use_adaln_lora,
            adaln_lora_dim=adaln_lora_dim,
        )

        self.t_embedding_norm = RMSNorm(model_channels, eps=1e-6)

    def enable_gradient_checkpointing(self) -> None:
        for block in self.blocks:
            block.gradient_checkpointing = True

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        # B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)
        B, T, H, W, _ = x_B_T_H_W_M.shape
        p, t = self.patch_spatial, self.patch_temporal
        x = x_B_T_H_W_M.reshape(B, T, H, W, p, p, t, -1).permute(0, 7, 1, 6, 2, 4, 3, 5)
        return x.reshape(B, -1, T * t, H * p, W * p)

    def encode_context(
        self,
        source_hidden_states: torch.Tensor,
        target_input_ids: torch.Tensor,
        target_attention_mask: torch.Tensor,
        source_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Qwen3 hidden states and T5 token ids -> the cross-attention context, zero past each prompt's end."""
        context = self.llm_adapter(
            source_hidden_states,
            target_input_ids,
            target_attention_mask=target_attention_mask,
            source_attention_mask=source_attention_mask,
        )
        return context.masked_fill(~target_attention_mask.bool()[..., None], 0)

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps: torch.Tensor,
        crossattn_emb: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_B_C_T_H_W: (B, C, T, H, W) noisy latents
            timesteps: (B,) or (B, T) sigma in [0, 1]
            crossattn_emb: (B, N, 1024) context from `encode_context`
            padding_mask: (B, 1, H, W), zeros where the image is not padded
        """
        if self.concat_padding_mask:
            if padding_mask is None:
                padding_mask = x_B_C_T_H_W.new_zeros(x_B_C_T_H_W.shape[0], 1, *x_B_C_T_H_W.shape[-2:])
            elif padding_mask.shape[-2:] != x_B_C_T_H_W.shape[-2:]:
                padding_mask = F.interpolate(padding_mask, size=x_B_C_T_H_W.shape[-2:], mode="nearest")
            padding = padding_mask.unsqueeze(1).repeat(1, 1, x_B_C_T_H_W.shape[2], 1, 1)
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding.to(x_B_C_T_H_W.dtype)], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)
        rope_emb_L_1_1_D = self.pos_embedder(x_B_T_H_W_D)

        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(1)
        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps)
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # float32 residual stream when computing in fp16
        use_fp32 = x_B_T_H_W_D.dtype == torch.float16

        for block in self.blocks:
            x_B_T_H_W_D = block(
                x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, use_fp32, rope_emb_L_1_1_D, adaln_lora_B_T_3D
            )

        x_B_T_H_W_O = self.final_layer(
            x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D, use_fp32=use_fp32
        )
        return self.unpatchify(x_B_T_H_W_O)


# LLM Adapter: bridges Qwen3 embeddings to T5-compatible space
class LLMAdapterRMSNorm(nn.Module):
    """RMSNorm specifically for the LLM Adapter (T5-style, no mean subtraction)."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)

        return self.weight * hidden_states


def _adapter_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (_rotate_half(x) * sin)


class AdapterRotaryEmbedding(nn.Module):
    """Rotary embedding for LLM Adapter."""

    def __init__(self, head_dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class LLMAdapterAttention(nn.Module):
    """Attention module for LLM Adapter with QK-norm and separate RoPE for query/key."""

    def __init__(self, query_dim, context_dim, n_heads, head_dim):
        super().__init__()

        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = LLMAdapterRMSNorm(self.head_dim)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = LLMAdapterRMSNorm(self.head_dim)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, x, mask=None, context=None, position_embeddings=None, position_embeddings_context=None):
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        kv_shape = (*context.shape[:-1], self.n_heads, self.head_dim)

        query_states = self.q_norm(self.q_proj(x).view(q_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(context).view(kv_shape)).transpose(1, 2)
        value_states = self.v_proj(context).view(kv_shape).transpose(1, 2)

        if position_embeddings is not None:
            assert position_embeddings_context is not None
            cos, sin = position_embeddings
            query_states = _adapter_apply_rotary_pos_emb(query_states, cos, sin)
            cos, sin = position_embeddings_context
            key_states = _adapter_apply_rotary_pos_emb(key_states, cos, sin)

        if query_states.dtype != value_states.dtype:
            query_states, key_states = query_states.to(value_states.dtype), key_states.to(value_states.dtype)
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mask)

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output)


class LLMAdapterTransformerBlock(nn.Module):
    """Transformer block for LLM Adapter: optional self-attn + cross-attn + MLP."""

    def __init__(self, source_dim, model_dim, num_heads=16, mlp_ratio=4.0, self_attn=False):
        super().__init__()
        self.has_self_attn = self_attn

        if self.has_self_attn:
            self.norm_self_attn = LLMAdapterRMSNorm(model_dim)
            self.self_attn = LLMAdapterAttention(
                query_dim=model_dim, context_dim=model_dim, n_heads=num_heads, head_dim=model_dim // num_heads
            )

        self.norm_cross_attn = LLMAdapterRMSNorm(model_dim)
        self.cross_attn = LLMAdapterAttention(
            query_dim=model_dim, context_dim=source_dim, n_heads=num_heads, head_dim=model_dim // num_heads
        )

        self.norm_mlp = LLMAdapterRMSNorm(model_dim)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(model_dim * mlp_ratio), model_dim)
        )

    def forward(
        self,
        x,
        context,
        target_attention_mask=None,
        source_attention_mask=None,
        position_embeddings=None,
        position_embeddings_context=None,
    ):
        if self.has_self_attn:
            attn_out = self.self_attn(
                self.norm_self_attn(x),
                mask=target_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings,
            )
            x = x + attn_out

        attn_out = self.cross_attn(
            self.norm_cross_attn(x),
            mask=source_attention_mask,
            context=context,
            position_embeddings=position_embeddings,
            position_embeddings_context=position_embeddings_context,
        )
        x = x + attn_out

        return x + self.mlp(self.norm_mlp(x))


class LLMAdapter(nn.Module):
    """Bridge module: Qwen3 embeddings (source) -> T5-compatible space (target).

    Uses T5 token IDs as target input, embeds them, and cross-attends to Qwen3 hidden states.
    """

    def __init__(self, source_dim, target_dim, model_dim, num_layers=6, num_heads=16, self_attn=False):
        super().__init__()
        self.embed = nn.Embedding(32128, target_dim)
        self.in_proj = nn.Linear(target_dim, model_dim) if model_dim != target_dim else nn.Identity()
        self.rotary_emb = AdapterRotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList(
            [
                LLMAdapterTransformerBlock(source_dim, model_dim, num_heads=num_heads, self_attn=self_attn)
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = LLMAdapterRMSNorm(target_dim)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                target_attention_mask = target_attention_mask.unsqueeze(1).unsqueeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                source_attention_mask = source_attention_mask.unsqueeze(1).unsqueeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)
        for block in self.blocks:
            x = block(
                x,
                context,
                target_attention_mask=target_attention_mask,
                source_attention_mask=source_attention_mask,
                position_embeddings=position_embeddings,
                position_embeddings_context=position_embeddings_context,
            )
        return self.norm(self.out_proj(x))


def strip_prefix(key: str) -> str:
    """DiT weight names without the wrapper prefix of the file's format (`net.` or ComfyUI's `model.diffusion_model.`)."""
    for prefix in ("net.", "model.diffusion_model.", "diffusion_model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key
