# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

import os
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, MistralConfig, Qwen2Config

from kernel import GLVQForCausalLM
from kernel.d8_inference import _check_config, _check_inputs, _precision, _use_grouped_decode
from kernel.d8_linear import D8Linear


def test_input_contract():
    config = LlamaConfig(max_position_embeddings=4096)
    _check_config(config)
    ids = torch.tensor([[1, 2]])
    _check_inputs(ids, 4094, config)
    for bad, count in (
        (ids.repeat(2, 1), 1),
        (ids, 4095),
        (ids.float(), 1),
        (ids[:, :0], 1),
        (ids, 0),
        (ids - 2, 1),
        (ids + 32000, 1),
    ):
        with pytest.raises(ValueError):
            _check_inputs(bad, count, config)
    config.num_key_value_heads = 7
    with pytest.raises(ValueError, match="num_key_value_heads"):
        _check_config(config)


@pytest.mark.parametrize("config,grouped", [
    (LlamaConfig(max_position_embeddings=4096), True),
    (LlamaConfig(intermediate_size=14336, num_key_value_heads=8, vocab_size=128256), False),
    (MistralConfig(intermediate_size=14336, num_key_value_heads=8), False),
    (Qwen2Config(hidden_size=3584, intermediate_size=18944, num_hidden_layers=28,
                 num_attention_heads=28, num_key_value_heads=4, vocab_size=152064), False),
])
def test_model_layouts(config, grouped):
    _check_config(config)
    assert _use_grouped_decode(config) is grouped
    _check_inputs(torch.tensor([[config.vocab_size - 1]]), 1, config)
    with pytest.raises(ValueError, match="vocabulary"):
        _check_inputs(torch.tensor([[config.vocab_size]]), 1, config)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.getenv("GLVQ_BASE") and os.getenv("GLVQ_EXPORT")),
    reason="Set GLVQ_BASE and GLVQ_EXPORT for the full-model CUDA test",
)
@torch.inference_mode()
def test_model_generation():
    from kernel.d8_token import decode_ops

    torch.manual_seed(42)
    base, export = os.environ["GLVQ_BASE"], Path(os.environ["GLVQ_EXPORT"])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    engine = GLVQForCausalLM.from_quantized(base, export)
    model = engine.model
    layers = [m for m in model.modules() if isinstance(m, D8Linear)]
    config = model.config
    assert len(layers) == 7 * config.num_hidden_layers and len({m.table.data_ptr() for m in layers}) == 1
    h, kv_width = config.hidden_size, config.num_key_value_heads * 128
    assert sum(m.codes.nbytes for m in layers) == (
        config.num_hidden_layers * h * (2 * h + 2 * kv_width + 3 * config.intermediate_size) // 4
    )

    with _precision():
        block = torch.load(export / "0.pth", weights_only=False, map_location="cpu")
        for name, fast in model.model.layers[0].named_modules():
            if not isinstance(fast, D8Linear):
                continue
            original = block.get_submodule(name).cuda()
            q = original.quantized_weight
            ref = q._vectors_to_weight(q.decode_vectors())
            torch.testing.assert_close(fast.prefill_weight().float(), ref, rtol=1e-3, atol=1e-5)
            x = torch.randn(1, 1, q.in_features, device="cuda", dtype=torch.bfloat16)
            bias = original.bias
            if bias is not None:
                assert torch.equal(fast.bias, bias.bfloat16())
            expected = torch.nn.functional.linear(x.float(), q().float(), None if bias is None else bias.float())
            assert (fast(x).float() - expected).norm() < 0.02 * expected.norm()

    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids
    tokens = prompt.repeat(1, 128)[:, :128].cuda()
    output = engine.generate(tokens, max_new_tokens=128, eos_token_id=None)
    assert output.shape == (1, 256) and torch.equal(output[:, :128], tokens)
    state = engine._decoder
    with _precision():
        prefill = model(input_ids=tokens, use_cache=True)
    with _precision(), decode_ops(model):
        state.reset(prefill)
        reference = torch.cat([state.step().clone() for _ in range(128)])
        kv = [t.clone() for t in (*state.cache.key_cache, *state.cache.value_cache)]
        state.reset(prefill)
        rows = []
        for _ in range(128):
            state.graph.replay()
            rows.append(state.scores.clone())
        assert torch.isfinite(reference).all() and state.position.item() == 256
        assert torch.equal(reference, torch.cat(rows))
        assert torch.equal(output[0, 129:], reference[:-1].argmax(-1))
        actual = [*state.cache.key_cache, *state.cache.value_cache]
        assert len(kv) == len(actual) == 2 * config.num_hidden_layers
        assert all(torch.equal(a, b) for a, b in zip(actual, kv))

    # Check native GQA semantics independently of graph/eager equivalence.
    if config.num_key_value_heads != config.num_attention_heads:
        with _precision():
            past = prefill.past_key_values
            for i in range(4):
                dynamic = model(input_ids=output[:, 128+i:129+i], past_key_values=past, use_cache=True)
                past = dynamic.past_key_values
                expected = dynamic.logits[0, -1]
                assert (reference[i] - expected).norm() < 0.02 * expected.norm()

    for inputs in (prompt, tokens.repeat(1, 2), tokens.repeat(1, 32)[:, :4084]):
        eager = engine.generate(inputs, max_new_tokens=12, use_cuda_graph=False, eos_token_id=None)
        graph = engine.generate(inputs, max_new_tokens=12, eos_token_id=None)
        assert torch.equal(eager, graph)
        first = int(eager[0, inputs.size(1)])
        stopped = engine.generate(inputs, max_new_tokens=3, eos_token_id=[(first + 1) % config.vocab_size, first])
        assert torch.equal(stopped, eager[:, : inputs.size(1) + 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_rotary_cache():
    from kernel.d8_token import _rope_cache

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = (rand(1, 32, 1, 128) for _ in range(3))
    cos, sin = rand(1, 1, 128), rand(1, 1, 128)
    pos = torch.tensor([5], device="cuda")

    def rotated(x):
        return x * cos + torch.cat([-x[..., 64:], x[..., :64]], -1) * sin

    for packed in [False, True] if torch.cuda.get_device_capability()[0] >= 9 else [False]:
        kc = torch.zeros(1, 32, 8, 128, device="cuda", dtype=q.dtype)
        vc = torch.zeros_like(kc)
        out = torch.empty_like(q)
        _rope_cache[(32,)](q, k, cos, sin, out, kc, v, vc, pos, 8, packed, num_warps=1)
        torch.testing.assert_close(out, rotated(q), rtol=0, atol=0, msg=f"packed={packed}")
        assert torch.equal(kc[:, :, 5:6], rotated(k)) and torch.equal(vc[:, :, 5:6], v)
        assert not kc[:, :, :5].any() and not vc[:, :, 6:].any()
