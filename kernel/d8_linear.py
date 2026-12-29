# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Convert GLVQ D8 projections to the packed CUDA layout."""

import math
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import torch
from torch import nn

from src.glvq import GLVQLinear, GLVQWeight


def load_extension(*, allow_jit=True):
    """Prefer the installed operators. Only direct checkpoint loading may build them."""
    if _load_installed():
        return
    if not allow_jit:
        raise RuntimeError(
            "Install the D8 operators from the GLVQ directory with "
            "python -m pip install --no-build-isolation --no-deps ."
        )
    _load_jit()


@lru_cache(maxsize=1)
def _load_installed():
    spec = find_spec("_glvq_d8_cuda")
    if spec is None:
        return False
    # The extension registers torch operators directly, without a Python module.
    torch.ops.load_library(spec.origin)
    return True


@lru_cache(maxsize=1)
def _load_jit():
    from torch.utils.cpp_extension import load

    here = Path(__file__).parent
    cuda_major = torch.version.cuda.split(".")[0]
    include = Path(torch.__file__).resolve().parents[1] / "nvidia" / f"cu{cuda_major}" / "include"
    load(
        name="glvq_d8_cuda",
        sources=[str(here / f) for f in ("d8_ops.cu", "d8_gemv.cu")],
        extra_include_paths=[str(include)] if include.is_dir() else [],
        extra_cuda_cflags=["-O3"],
        is_python_module=False,
    )


def make_tables(q):
    """Build shared FP32 prefill and INT8 decode tables from the E8P definition."""
    ids = torch.arange(65536, device=q.codes.device)
    pairs = torch.stack((ids & 255, ids >> 8), -1).to(torch.uint8)
    lut = q._decode_e8p_codes(pairs).float().contiguous()
    grid = (lut / q.e8p_shift).round()
    if not torch.allclose(grid * q.e8p_shift, lut, rtol=0, atol=4e-7) or not (grid.abs() % 2 == 1).all():
        raise ValueError("Expected E8P points on the odd integer grid")
    # Select integer levels for a fixed shape prior. Actual learned mu values
    # are used separately below when fitting each checkpoint's group maps.
    u = torch.arange(1, int(grid.abs().max()) + 1, 2, device=lut.device, dtype=torch.double)
    indices = grid.abs().long() // 2
    hist = torch.bincount(indices.flatten(), minlength=len(u)).double()
    target = torch.expm1(u * q.e8p_shift * math.log1p(0.18) / 3)
    scales = torch.linspace(32, 127, 2048, device=lut.device, dtype=torch.double)
    levels = (scales[:, None] * (target / target.max())).round()
    fit = (levels * target * hist).sum(1) / (levels.square() * hist).sum(1)
    costs = ((target - levels * fit[:, None]).square() * hist).sum(1)
    table = (levels[costs.argmin()][indices] * grid.sign()).to(torch.int8)
    return lut, table, compact(table)


def compact(table):
    """Store two representatives per source and shift; generate signs in registers."""
    src = table.reshape(2, 128, 256, 8)
    suffix = torch.arange(128, device=table.device)
    bits = (suffix[:, None] >> torch.arange(7, device=table.device)) & 1
    signs = torch.cat([bits, bits.sum(1, keepdim=True) & 1], 1).bool()
    restored = torch.where(signs[None, :, None, :], src[:, -1:], src[:, :1])
    if not torch.equal(restored, src):
        raise ValueError("Nonseparable E8P codebook")
    return torch.cat((src[:, 0], src[:, -1]), dim=2).reshape(512, 16)


def fit_map(q, lut, table):
    """Deterministic least squares on up to 4096 existing codes per group."""
    ids = q.codes.contiguous().view(torch.int16).view(q.num_groups, -1)
    step = max(1, ids.shape[1] // 4096)
    starts = torch.arange(0, ids.size(1) - step + 1, step, device=ids.device)
    take = starts + torch.arange(len(starts), device=ids.device) % step
    idx = ids[:, take].long() & 65535
    y = torch.bmm(lut[idx] + q.offsets[:, None, :], q.generators.mT)
    y = q._decompand(y, group_dim=0)
    x = table[idx].float()
    a, b = x.mean(1, True), y.mean(1, True)
    x = x - a
    gram = x.mT @ x
    rhs = x.mT @ (y - b)
    mapping, info = torch.linalg.solve_ex(gram, rhs)
    # A constant or rank-deficient group can arise in small or pruned layers.
    bad = (info != 0) | ~torch.isfinite(mapping).all(dim=(1, 2))
    if bad.any():
        mapping[bad] = torch.linalg.pinv(x[bad]) @ (y - b)[bad]
    return torch.cat([mapping, b - a @ mapping], dim=1).contiguous()


def pack_codes(codes):
    """Interleave eight output rows for each aligned 128-bit load."""
    return codes.reshape(-1, 8, 16, 2).transpose(1, 2).contiguous().view_as(codes)


def validate_projection(layer, inputs, outputs):
    if not isinstance(layer, GLVQLinear):
        raise ValueError("Expected a GLVQLinear projection")
    if layer.bias is not None and layer.bias.shape != (outputs,):
        raise ValueError("Invalid projection bias")
    q = layer.quantized_weight
    c = q.config
    if (c.codebook, c.bits, c.dimension, c.group_size, c.deformation) != ("e8p", 2, 8, 128, "full"):
        raise ValueError("Expected D8 E8P/full, 2 bits and groups of 128")
    if not (c.uses_rms_scale and c.companding_soft_tail and c.companding_enabled and c.companding_clip == 3):
        raise ValueError("Expected RMS scales and soft-tail companding with clip 3")
    if (q.in_features, q.out_features) != (inputs, outputs):
        raise ValueError(f"Expected a {inputs} to {outputs} projection")
    if q.codes.shape != (inputs // 128, outputs * 16, 2) or q.codes.dtype != torch.uint8:
        raise ValueError("Invalid E8P code layout")
    for width, blocks, signs in (
        (inputs, q.hadamard_block_sizes, q.hadamard_signs),
        (outputs, q.hadamard_output_block_sizes, q.hadamard_output_signs),
    ):
        if (
            tuple(blocks) != GLVQWeight._decompose_hadamard_blocks(width, 2048)
            or signs.numel() != width
            or not (signs.abs() == 1).all()
        ):
            raise ValueError("Expected two-sided 2048-block Hadamard rotations")


class D8Linear(nn.Module):
    @classmethod
    def placeholder(cls, linear):
        """Describe the packed layout without allocating or fitting any weights."""
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        inputs = layer.in_features = linear.in_features
        outputs = layer.out_features = linear.out_features
        groups = inputs // 128

        def field(name, shape, dtype=torch.float32):
            layer.register_buffer(name, torch.empty(shape, device="meta", dtype=dtype))

        field("codes", (groups, outputs * 16, 2), torch.uint8)
        if linear.bias is None:
            layer.register_buffer("bias", None)
        else:
            field("bias", (outputs,), torch.bfloat16)
        field("input_signs", (inputs,))
        field("output_signs", (outputs,))
        field("lut", (65536, 8))
        field("table", (512, 16), torch.int8)
        field("basis", (groups, 8, 8))
        field("offsets", (groups, 8))
        field("mu", (groups,))
        field("log_mu", (groups,))
        field("scale", (outputs, groups))
        field("group_scale", (groups, outputs))
        field("mapping", (groups, 9, 8))
        return layer

    def __init__(self, q, tables, bias=None):
        super().__init__()
        self.in_features, self.out_features = q.in_features, q.out_features
        lut, table, representatives = tables
        mu = q.companding_mus().float().expand(q.num_groups).contiguous()
        scale = q.scales().float().reshape(q.out_features, q.num_groups).contiguous()
        if not ((mu > 0).all() and (scale > 0).all() and torch.isfinite(scale).all()):
            raise ValueError("Invalid companding or scale values")
        self.register_buffer("codes", pack_codes(q.codes))
        self.register_buffer("bias", None if bias is None else bias.detach().to(q.codes.device, torch.bfloat16))
        self.register_buffer("input_signs", q.hadamard_signs.flatten().float().contiguous())
        self.register_buffer("output_signs", q.hadamard_output_signs.flatten().float().contiguous())
        self.register_buffer("lut", lut)
        self.register_buffer("table", representatives)
        self.register_buffer("basis", q.generators.detach().contiguous())
        self.register_buffer("offsets", q.offsets.detach().contiguous())
        self.register_buffer("mu", mu)
        self.register_buffer("log_mu", torch.log1p(mu))
        self.register_buffer("scale", scale)
        self.register_buffer("group_scale", scale.T.contiguous())
        self.register_buffer("mapping", fit_map(q, lut, table))
        if not torch.isfinite(self.mapping).all():
            raise ValueError("Non-finite group map")

    def prefill_weight(self):
        return torch.ops.glvq_d8_ops.prefill(
            self.codes, self.lut, self.basis, self.offsets, self.mu, self.log_mu, self.scale
        )

    def partials(self, rotated):
        return torch.ops.glvq_d8_gemv.forward(rotated, self.codes, self.table, self.mapping, self.group_scale)

    def project_rotated(self, rotated):
        return self.partials(rotated).sum(0)

    def forward(self, x):
        ops = torch.ops.glvq_d8_ops
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.in_features:
            raise ValueError("Expected BF16 input of the configured width")
        if x.numel() == self.in_features:
            v = ops.rotate(x.contiguous(), self.input_signs, False)
            if self.in_features == 4096 and self.out_features in (4096, 11008):
                y = ops.sum_rotate(self.partials(v), self.output_signs)
            else:
                y = ops.rotate(self.project_rotated(v), self.output_signs, True)
        else:
            a = ops.prefill_rotate(
                x.reshape(-1, self.in_features).float().contiguous(), self.input_signs, False
            )
            y = torch.mm(a.half(), self.prefill_weight().T, out_dtype=torch.float32)
            y = ops.prefill_rotate(y, self.output_signs, True).bfloat16()
        y = y.view(*x.shape[:-1], self.out_features)
        # Qwen2 applies Q/K/V biases in the original output coordinates.
        return y if self.bias is None else y + self.bias


class ProjectionGroup(nn.Module):
    """Compute QKV or Gate/Up together. Prefill uses views of the same code stream."""

    def __init__(self, *layers):
        super().__init__()
        self.count = len(layers)
        self.rows = layers[0].out_features
        self.register_buffer("table", layers[0].table)
        for name in ("codes", "input_signs", "output_signs", "group_scale", "mapping"):
            packed = torch.stack([getattr(layer, name) for layer in layers])
            self.register_buffer(name, packed)
            for layer, view in zip(layers, packed.unbind()):
                setattr(layer, name, view)

    def forward(self, x):
        ops = torch.ops.glvq_d8_ops
        v = ops.rotate(x.contiguous(), self.input_signs, False, self.count)
        sums = torch.ops.glvq_d8_gemv.forward(v, self.codes, self.table, self.mapping, self.group_scale)
        return ops.sum_rotate(sums, self.output_signs).view(self.count, *x.shape[:-1], self.rows).unbind()
