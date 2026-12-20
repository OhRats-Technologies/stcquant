"""Fused Triton depthwise causal_conv1d + optional SiLU activation for Qwen4 GDN & PLE.

Drop-in replacement for `transformers.models.qwen4_moe.modeling_qwen4_moe.causal_conv1d_fn`
and `causal_conv1d_update`, eliminating the slow eager PyTorch fallback and fusing
depthwise causal convolution + bias + SiLU into a single global-memory pass.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_fwd_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    C, L,
    stride_xb, stride_xc, stride_xl,
    stride_wc, stride_wk,
    stride_yb, stride_yc, stride_yl,
    K: tl.constexpr,
    DILATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_c = offs_c < C
    mask_l = offs_l < L

    acc = tl.zeros((BLOCK_C, BLOCK_L), dtype=tl.float32)
    if HAS_BIAS:
        b = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc += b[:, None]

    # Causal depthwise conv: y[c, t] = sum_{k=0}^{K-1} w[c, k] * x[c, t - (K - 1 - k) * DILATION]
    for k in tl.static_range(K):
        shift = (K - 1 - k) * DILATION
        idx_l = offs_l - shift
        valid = mask_c[:, None] & mask_l[None, :] & (idx_l[None, :] >= 0)
        w = tl.load(w_ptr + offs_c * stride_wc + k * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        x = tl.load(
            x_ptr + pid_b * stride_xb + offs_c[:, None] * stride_xc + idx_l[None, :] * stride_xl,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        acc += w[:, None] * x

    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(
        y_ptr + pid_b * stride_yb + offs_c[:, None] * stride_yc + offs_l[None, :] * stride_yl,
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_c[:, None] & mask_l[None, :],
    )


def triton_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs,
) -> torch.Tensor:
    """Fused Triton depthwise causal conv1d matching modeling_qwen4_moe.causal_conv1d_fn."""
    B, C, L = hidden_states.shape
    K = int(weight.shape[-1])
    if (
        not hidden_states.is_cuda
        or K > 8
        or activation not in (None, "silu", "swish")
    ):
        # Safe fallback for unsupported shapes/activations
        import torch.nn.functional as F
        padding = (K - 1) * dilation
        out = F.conv1d(
            hidden_states.to(weight.dtype),
            weight=weight.unsqueeze(1),
            bias=bias,
            padding=padding,
            groups=C,
            dilation=dilation,
        )[:, :, :L]
        if activation in ("silu", "swish"):
            out = F.silu(out)
        return out.to(hidden_states.dtype)

    x = hidden_states.contiguous()
    w = weight.contiguous()
    b = bias.contiguous() if bias is not None else x  # dummy ptr when HAS_BIAS=False
    y = torch.empty_like(x)

    BLOCK_C = 32
    BLOCK_L = 128 if L >= 128 else 32
    grid = (triton.cdiv(L, BLOCK_L), triton.cdiv(C, BLOCK_C), B)
    _causal_conv1d_fwd_kernel[grid](
        x, w, b, y,
        C, L,
        x.stride(0), x.stride(1), x.stride(2),
        w.stride(0), w.stride(1),
        y.stride(0), y.stride(1), y.stride(2),
        K=K,
        DILATION=int(dilation),
        HAS_BIAS=(bias is not None),
        APPLY_SILU=(activation in ("silu", "swish")),
        BLOCK_C=BLOCK_C,
        BLOCK_L=BLOCK_L,
        num_warps=4,
    )
    return y


def triton_causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Fused update matching modeling_qwen4_moe.causal_conv1d_update."""
    _, C, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = triton_causal_conv1d_fn(hidden_states_new, weight, bias=bias, activation=activation, dilation=1)
    return out[:, :, -seq_len:].to(hidden_states.dtype)


def install_triton_causal_conv1d():
    """Patch transformers Qwen4 modeling module to use our fused Triton causal_conv1d."""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as mq
    mq.causal_conv1d_fn = triton_causal_conv1d_fn
    mq.causal_conv1d_update = triton_causal_conv1d_update
