# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Single-token Llama-2 7B inference with a static KV cache."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import StaticCache
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaSdpaAttention


@triton.jit
def _rope_cache(Q, K, C, S, YQ, KC, V, VC, Pos, Length: tl.constexpr, Packed: tl.constexpr):
    head = tl.program_id(0)
    j = tl.arange(0, 128)
    i = head * 128 + j
    partner = head * 128 + (j ^ 64)
    c = tl.load(C + j).to(tl.float32)
    s = tl.load(S + j).to(tl.float32) * tl.where(j < 64, -1.0, 1.0)
    pos = tl.load(Pos)
    if (pos < 0) | (pos >= Length):
        # A replay cannot read the device position on the host. Mark the
        # output invalid and leave both caches untouched.
        tl.store(YQ + i, tl.full((128,), float("nan"), tl.float32))
        return
    cache_i = (head * Length + pos) * 128 + j
    tl.store(VC + cache_i, tl.load(V + i))
    for t in tl.static_range(2):
        a = Q if t == 0 else K
        b = YQ if t == 0 else KC
        x = (tl.load(a + i).to(tl.float32) * c).to(tl.bfloat16)
        z = (tl.load(a + partner).to(tl.float32) * s).to(tl.bfloat16)
        # Keep both intermediate BF16 roundings in the rotary embedding.
        if Packed:
            y = tl.inline_asm_elementwise(
                "add.rn.bf16x2 $0, $1, $2;",
                constraints="=r,r,r",
                args=[x, z],
                dtype=tl.bfloat16,
                is_pure=True,
                pack=2,
            )
        else:
            # SM80/SM89 lack the packed BF16 addition instruction.
            # An explicit add also prevents contraction into a multiply-add.
            y = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                constraints="=f,f,f",
                args=[x.to(tl.float32), z.to(tl.float32)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            ).to(tl.bfloat16)
        if t == 1:
            tl.store(b + cache_i, y)
        else:
            tl.store(b + i, y)


@triton.jit
def _short_attention(Q, K, V, Mask, Out, Length: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, Length)
    j = tl.arange(0, 128)
    a = (h * Length + i[:, None]) * 128 + j[None, :]
    q = tl.load(Q + h * 128 + j).to(tl.float32)
    k = tl.load(K + a).to(tl.float32)
    v = tl.load(V + a).to(tl.float32)
    score = tl.sum(k * q[None, :], 1) * 0.08838834764831845 + tl.load(Mask + i).to(tl.float32)
    p = tl.exp(score - tl.max(score, 0))
    val = tl.sum(v * p[:, None], 0) / tl.sum(p, 0)
    tl.store(Out + h * 128 + j, val)


def _attend(q, k, v, cos, sin, kc, vc, pos, mask):
    if (
        not q.is_cuda
        or q.shape != (1, 32, 1, 128)
        or k.shape != q.shape
        or v.shape != q.shape
        or cos.shape != (1, 1, 128)
        or sin.shape != cos.shape
        or pos.shape != (1,)
        or pos.dtype != torch.long
        or pos.device != q.device
        or kc.ndim != 4
        or not 1 <= kc.size(2) <= 4096
        or kc.shape != (1, 32, kc.size(2), 128)
        or vc.shape != kc.shape
    ):
        raise ValueError("Invalid Llama-2 7B decode tensors, cache or position")
    length = kc.size(2)
    mask = mask[..., :length]
    if mask.shape != (1, 1, 1, length) or any(
        t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device != q.device
        for t in (q, k, v, cos, sin, kc, vc, mask)
    ):
        raise ValueError("Expected contiguous BF16 tensors and an additive causal mask")
    rotated = torch.empty_like(q)
    packed = torch.cuda.get_device_capability(q.device)[0] >= 9
    _rope_cache[(32,)](q, k, cos, sin, rotated, kc, v, vc, pos, length, packed, num_warps=1)
    if length == 256:
        out = torch.empty_like(q)
        _short_attention[(32,)](rotated, kc, vc, mask, out, length, num_warps=8)
        return out
    return torch.nn.functional.scaled_dot_product_attention(
        rotated,
        kc,
        vc,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )


def _cached_attention(
    module,
    hidden_states,
    *,
    past_key_value,
    cache_position,
    position_embeddings,
    attention_mask,
    output_attentions=False,
    use_cache=True,
    **kwargs
):
    if (
        not isinstance(past_key_value, StaticCache)
        or not use_cache
        or output_attentions
        or hidden_states.shape != (1, 1, 4096)
        or attention_mask is None
        or position_embeddings is None
        or module.training
    ):
        raise ValueError("Expected single-token inference with a masked static cache")
    kc = past_key_value.key_cache[module.layer_idx]
    vc = past_key_value.value_cache[module.layer_idx]
    q, k, v = (t.view(1, 32, 1, 128) for t in module.d8_qkv(hidden_states))
    y = _attend(q, k, v, *position_embeddings, kc, vc, cache_position, attention_mask)
    return module.o_proj(y.reshape_as(hidden_states)), None, past_key_value


def _single_norm(module, hidden_states):
    x = hidden_states
    return torch.ops.glvq_d8_ops.norm(x, module.weight, x, module.variance_epsilon, False)[0]


def _residual_decoder(module, hidden_states, **kwargs):
    if kwargs.get("output_attentions") or not kwargs.get("use_cache"):
        raise ValueError("Expected cached decode without attention outputs")
    x = module.input_layernorm(hidden_states)
    attn, _, cache = module.self_attn(hidden_states=x, **kwargs)
    norm = module.post_attention_layernorm
    y, residual = torch.ops.glvq_d8_ops.norm(
        attn,
        norm.weight,
        hidden_states,
        norm.variance_epsilon,
        True,
    )
    mlp = module.mlp
    down = mlp.down_proj
    gate, up = mlp.d8_gate_up(y)
    rotate = torch.ops.glvq_d8_ops.mlp_rotate
    z = rotate(gate, down.input_signs, up, False)
    out = down.project_rotated(z)
    return rotate(out, down.output_signs, residual, True).view_as(residual), cache


@contextmanager
def decode_ops(model):
    """Install token operators on this model only, restoring prefill on exit."""
    if not hasattr(model.model.layers[0].self_attn, "d8_qkv"):
        # GQA models retain their native rotary embeddings, KV heads and masks.
        yield
        return
    if model.training or len(model.model.layers) != 32 or model.config.hidden_act != "silu":
        raise ValueError("Expected Llama-2 7B in evaluation mode")
    with ExitStack() as stack:
        # cuDNN can vary between calls for a single masked query over a static
        # cache. Keep eager decoding and graph capture on the same stable path.
        stack.enter_context(sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]))
        for index, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            if (
                not isinstance(attn, LlamaSdpaAttention)
                or attn.layer_idx != index
                or attn.num_heads != 32
                or attn.num_key_value_heads != 32
                or attn.head_dim != 128
            ):
                raise ValueError("Expected Llama-2 7B SDPA attention")
            stack.enter_context(patch.object(attn, "forward", _cached_attention.__get__(attn)))
            stack.enter_context(patch.object(layer, "forward", _residual_decoder.__get__(layer)))
        for module in model.modules():
            if isinstance(module, LlamaRMSNorm):
                stack.enter_context(patch.object(module, "forward", _single_norm.__get__(module)))
        yield
