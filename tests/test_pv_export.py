# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Round-trip a tiny PV checkpoint through the public GLVQ export interface."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, LlamaConfig

import export
from src.glvq import GLVQLinear
from src.modelutils import get_model, save_quantized_model
from src.pv_utils import create_dequantized_model


@pytest.mark.parametrize("after_e2e", [False, True])
@torch.no_grad()
def test_pv_roundtrip(tmp_path, monkeypatch, after_e2e):
    torch.manual_seed(42)
    config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=64)
    model = AutoModelForCausalLM.from_config(config).eval()
    base, ptq = tmp_path / "base", tmp_path / "ptq"
    model.save_pretrained(base)
    attention = model.model.layers[0].self_attn
    attention.q_proj = GLVQLinear.from_linear(attention.q_proj)
    save_quantized_model(model, str(ptq))
    q = attention.q_proj.quantized_weight
    if after_e2e:
        # A fixed-code stage can alter lattice and ordinary parameters.
        q.generators.mul_(1.003)
        model.model.embed_tokens.weight.add_(0.001)

    student, quantizers = create_dequantized_model(model, reuse_non_quantized=True)
    params = dict(student.named_parameters(remove_duplicate=False))
    student.pv_non_quantized_state_spec = {
        name: (tuple(tensor.shape), name in params)
        for name, tensor in student.state_dict().items() if name not in quantizers
    }
    optimizer = SimpleNamespace(ordered_quantized_weight_names=tuple(quantizers),
                                iterate_local_quantized_weights=quantizers.items)
    # Leave the dense copy stale to exercise export of the actual quantizer.
    q.codes[..., 0].bitwise_xor_(1)
    q.offsets.add_(0.012345)
    student.lm_head.weight.mul_(1.007)
    state = tmp_path / "final_model_state_dict.pt"
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        export.save_pv_state(state, student, optimizer)
    finally:
        dist.destroy_process_group()

    out = tmp_path / "exported"
    monkeypatch.setattr(sys, "argv", [
        "export.py", "--base_model", str(base), "--quantized_model", str(ptq),
        "--pv_finetuned_state_dict", str(state), "--save", str(out),
    ])
    export.main()
    restored = get_model(str(base), str(out), dtype=torch.float32).eval()
    actual = restored.state_dict()
    assert actual.keys() == model.state_dict().keys()
    for key, tensor in model.state_dict().items():
        assert torch.equal(actual[key], tensor), key
    ids = torch.arange(8)[None, :]
    torch.testing.assert_close(restored(ids).logits, model(ids).logits)

    # A PV state missing its code updates must never silently reuse PTQ codes.
    actual.pop("model.layers.0.self_attn.q_proj.quantized_weight.codes")
    torch.save(actual, state)
    with pytest.raises(RuntimeError, match="codes"):
        export.main()
