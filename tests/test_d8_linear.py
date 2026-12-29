# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

import pytest
import torch

from kernel.d8_linear import compact, fit_map, load_extension, make_tables, pack_codes
from src.glvq import GLVQConfig, GLVQWeight


def make_weight():
    torch.manual_seed(24)
    q = GLVQWeight(
        torch.randn(128, 256),
        GLVQConfig(
            companding_mu=0.1, companding_learnable=True, companding_clip=3, companding_soft_tail=True
        ),
    )
    q.codes.random_(0, 256)
    q.generators.add_(torch.randn_like(q.generators) * 0.01)
    q.offsets.add_(torch.randn_like(q.offsets) * 0.01)
    return q


@torch.inference_mode()
def test_conversion():
    q = make_weight()
    lut, table, reps = make_tables(q)
    assert reps.shape == (512, 16) and reps.dtype == torch.int8
    assert torch.equal(pack_codes(q.codes).reshape(-1, 16, 8, 2).transpose(1, 2).reshape_as(q.codes), q.codes)
    mapping = fit_map(q, lut, table)
    idx = q.codes.view(torch.int16).reshape(2, -1).long() & 65535
    approx = table[idx].float() @ mapping[:, :8] + mapping[:, 8:]
    exact = q._decompand(q.decode_vectors(), group_dim=0)
    assert (exact - approx).norm() / exact.norm() < 0.025
    table[256, 0] = 0
    with pytest.raises(ValueError, match="Nonseparable"):
        compact(table)
    q.codes.zero_()
    assert torch.isfinite(fit_map(q, lut, table)).all()


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@torch.inference_mode()
def test_packed_dot():
    load_extension()
    q = make_weight().cuda()
    lut, table, reps = make_tables(q)
    mapping = fit_map(q, lut, table)
    scale = q.scales().reshape(128, 2).T.contiguous()
    codes = pack_codes(q.codes)
    idx = q.codes.view(torch.int16).reshape(2, 128, 16).long() & 65535
    for x in (torch.randn(256, device="cuda"), torch.zeros(256, device="cuda")):
        v = x.view(2, 16, 8)
        y = v @ mapping[:, :8].mT
        b = (v * mapping[:, 8:]).sum((1, 2))
        s = (y.abs().amax((1, 2), keepdim=True) / 127).clamp_min(1e-30)
        raw = y / s
        z = raw.round() + ((raw - raw.round()) * 127).round() / 127
        expected = ((table[idx].float() * (z * s)[:, None]).sum((2, 3)) + b[:, None]) * scale
        actual = torch.ops.glvq_d8_gemv.forward(x, codes, reps, mapping, scale)
        assert (actual - expected).norm() <= 0.0005 * expected.norm() + 1e-7
    misaligned = torch.empty(reps.numel() + 8, device="cuda", dtype=torch.int8)[8:]
    with pytest.raises(RuntimeError):
        torch.ops.glvq_d8_gemv.forward(x, codes, misaligned, mapping, scale)


@cuda
@pytest.mark.parametrize("width", [256, 512, 1024, 3584, 4096, 11008, 14336, 18944])
@torch.inference_mode()
def test_rotations(width):
    load_extension()
    x = torch.randn(4, width, device="cuda")
    signs = torch.randint(0, 2, (width,), device="cuda").float() * 2 - 1
    blocks = GLVQWeight._decompose_hadamard_blocks(width, 2048)
    for inverse in (True, False):
        v = x if inverse else x * signs
        expected = torch.cat([GLVQWeight._normalized_fwht(t) for t in v.split(blocks, dim=-1)], -1)
        if inverse:
            expected *= signs
        actual = torch.ops.glvq_d8_ops.prefill_rotate(x, signs, inverse)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        if inverse:
            token = torch.ops.glvq_d8_ops.rotate(x[0], signs, True)
            assert torch.equal(token, actual[0].bfloat16())
        else:
            token = torch.ops.glvq_d8_ops.rotate(x[0].bfloat16(), signs, False)
            ref = torch.ops.glvq_d8_ops.prefill_rotate(x[:1].bfloat16().float(), signs, False)
            assert torch.equal(token, ref[0])
