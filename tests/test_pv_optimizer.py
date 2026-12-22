# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

from copy import deepcopy

import pytest
import torch
from torch import nn

from src.glvq import GLVQConfig, GLVQLinear, GLVQWeight
from src.glvq_pv import update_glvq_codes_
from src.pv_optimizer import GLVQPVOptimizer
from src.pv_utils import create_dequantized_model


def make_weight():
    return GLVQWeight(torch.randn(16, 128) * 0.1, GLVQConfig(
        group_size=64, hadamard_block_size=128, hadamard_output_block_size=16,
        companding_mu=0.25, companding_learnable=True, companding_mu_max=8.0,
        companding_clip=3.0, companding_soft_tail=True, e8p_encode_chunk_size=32,
    ))


@pytest.mark.parametrize("trust, fraction", [(0.12, 0.2), (0.0, 0.1), (0.12, 0.0)])
def test_sparse_projection_respects_both_budgets(trust, fraction):
    torch.manual_seed(4)
    q = make_weight()
    old = q().detach()
    codes = q.codes.clone()
    target = old + 0.03 * torch.randn_like(old)
    update_glvq_codes_(q, reference_weight=target, max_update_fraction=fraction, trust_ratio=trust)
    changed = int((codes != q.codes).any(-1).sum())
    assert changed == q.pv_last_stats["changed"]
    assert changed <= int(fraction * codes.shape[0] * codes.shape[1])
    if trust and fraction:
        assert changed > 0
    else:
        assert changed == 0
    delta = float((q().detach() - old).norm() / old.norm())
    assert delta <= trust + 1e-6
    assert delta == pytest.approx(q.pv_last_stats["relative_change"], abs=1e-6)
    assert (q().detach() - target).square().sum() <= (old - target).square().sum() + 1e-6


def make_optimizer(model, weights, lamb=True):
    p = dict(lr=1e-4, betas=(0.9, 0.95), lamb=lamb)
    return GLVQPVOptimizer(
        dict(model.named_parameters()), weights,
        update_codes=dict(lr=0.01, betas=(0.0, 0.95)),
        update_codebooks_and_scales=p, update_non_quantized_parameters=p,
        max_code_change_per_step=0.1, code_trust_ratio=0.1,
    )


def step(model, optimizer, x, target):
    loss = (model(x) - target).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.detach()


@pytest.mark.parametrize("lamb", [True, False])
def test_real_code_update_and_exact_resume(lamb):
    torch.manual_seed(7)
    q = make_weight()
    source = nn.Sequential(GLVQLinear(q, torch.randn(16)), nn.LayerNorm(16))
    x, target = torch.randn(3, 128), torch.randn(3, 16)
    model, weights = create_dequantized_model(source, reuse_non_quantized=True)
    assert model[0].bias is source[0].bias
    torch.testing.assert_close(model(x), source(x), rtol=0, atol=0)
    assert weights == {"0.weight": q}
    optimizer = make_optimizer(model, weights, lamb)
    # Start the shadow near a decision boundary to exercise discrete changes
    # without depending on a long sequence of small LAMB updates.
    shadow = optimizer.straight_through_buffer_by_name["0.weight"]
    shadow.add_(0.03 * torch.randn_like(shadow))
    codes, generators, norm = q.codes.clone(), q.generators.clone(), model[1].weight.clone()
    step(model, optimizer, x, target)
    assert [g["lamb"] for g in optimizer.param_groups] == [lamb, lamb, True]
    assert all(g["debias"] for g in optimizer.param_groups)
    assert not torch.equal(q.generators, generators)
    assert not torch.equal(model[1].weight, norm)
    assert not torch.equal(q.codes, codes)
    assert not torch.equal(shadow, q())
    torch.testing.assert_close(model[0].weight, q(), rtol=0, atol=0)
    assert model[0].weight.grad is None

    model2 = deepcopy(model)
    weights2 = {"0.weight": make_weight()}
    optimizer2 = make_optimizer(model2, weights2, lamb)
    state = deepcopy(optimizer.state_dict())
    optimizer2.load_state_dict(state)
    with pytest.raises(ValueError, match="settings"):
        make_optimizer(model2, weights2, not lamb).load_state_dict(state)
    for _ in range(2):
        torch.testing.assert_close(step(model, optimizer, x, target), step(model2, optimizer2, x, target), rtol=0, atol=0)
    for a, b in zip(model.parameters(), model2.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(shadow, optimizer2.straight_through_buffer_by_name["0.weight"], rtol=0, atol=0)
    for key, tensor in q.state_dict().items():
        torch.testing.assert_close(tensor, weights2["0.weight"].state_dict()[key], rtol=0, atol=0)


def _worker(rank, file_url):
    from datetime import timedelta

    import torch.distributed as dist

    from src.pv_utils import split_quantized_weights_between_ranks

    torch.manual_seed(12)
    model, weights = create_dequantized_model(
        nn.Sequential(GLVQLinear(make_weight()), GLVQLinear(make_weight())), reuse_non_quantized=True
    )
    # Compare the same update with and without parameter sharding. One matrix
    # spans both ranks, the other has an empty shard on the quantizer owner.
    cuts = {"0.weight": 736, "1.weight": 2048}
    shards = nn.Module()
    original = deepcopy(weights)
    for name, param in model.named_parameters():
        param.grad = torch.randn_like(param)
        sl = slice(None, cuts[name]) if rank == 0 else slice(cuts[name], None)
        part = nn.Parameter(param.detach().flatten()[sl].clone())
        if part.numel():
            part.grad = param.grad.flatten()[sl].clone()
        layer = nn.Module()
        layer.register_parameter("weight", part)
        shards.add_module(name.split(".")[0], layer)
    expected = make_optimizer(model, weights)
    expected.step()
    dist.init_process_group("gloo", init_method=file_url, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        split = split_quantized_weights_between_ranks(original, verify_checksums=True)
        actual = make_optimizer(shards, split)
        actual.step()
        for name, part in shards.named_parameters():
            sl = slice(None, cuts[name]) if rank == 0 else slice(cuts[name], None)
            full = dict(model.named_parameters())[name]
            torch.testing.assert_close(part, full.flatten()[sl], rtol=0, atol=0)
        for name, local in actual.iterate_local_quantized_weights():
            torch.testing.assert_close(local(), weights[name](), rtol=0, atol=0)
            torch.testing.assert_close(actual.straight_through_buffer_by_name[name],
                                       expected.straight_through_buffer_by_name[name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_gradient_gather_and_weight_scatter(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
