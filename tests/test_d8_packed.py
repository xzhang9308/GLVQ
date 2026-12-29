# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Compare a real D8 export with a standalone, prepacked inference model."""

import gc
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, Qwen2Config

from kernel import GLVQForCausalLM, d8_inference, d8_linear


def test_conversion_refuses_existing_directory(tmp_path):
    with pytest.raises(FileExistsError, match="new output"):
        d8_inference.convert_checkpoint("base", "export", tmp_path)
    assert not list(tmp_path.iterdir())


def test_packed_format_required(monkeypatch):
    monkeypatch.setattr(d8_inference.AutoConfig, "from_pretrained", lambda *a, **kw: LlamaConfig())
    with pytest.raises(ValueError, match="convert.py"):
        d8_inference._load_packed("base", torch.device("cpu"))


@torch.inference_mode()
def test_packed_layout_and_rotary_cache(monkeypatch):
    config = Qwen2Config(
        hidden_size=256, intermediate_size=512, num_attention_heads=2,
        num_key_value_heads=2, num_hidden_layers=1, vocab_size=256,
        max_position_embeddings=8192, glvq_format=d8_inference._PACKED_FORMAT,
    )
    model = d8_inference.AutoModelForCausalLM.from_config(
        config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    rope = model.model.layers[0].self_attn.rotary_emb
    rope.cos_cached[0, 0] = 0.25
    d8_inference._preserve_rope(model)
    model.to(dtype=torch.bfloat16)
    assert rope.max_seq_len_cached == rope.cos_cached.shape[0] == 4096
    for owner, name, _, _ in d8_inference._projections(model):
        projection = d8_linear.D8Linear.placeholder(getattr(owner, name))
        setattr(owner, name, projection.to_empty(device="cpu"))
    state = model.state_dict()
    monkeypatch.setattr(d8_inference.AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(d8_inference.GenerationConfig, "from_pretrained", lambda *a, **kw: model.generation_config)

    def load(path, *, map_location, weights_only, mmap):
        assert weights_only and mmap and map_location == torch.device("cpu")
        return state

    monkeypatch.setattr(torch, "load", load)
    restored = d8_inference._load_packed("packed", torch.device("cpu"))
    attn = restored.model.layers[0].self_attn
    assert attn.rotary_emb.cos_cached[0, 0] == 0.25
    assert attn.q_proj.bias.shape == (256,)
    key = "model.layers.0.self_attn.q_proj.codes"
    state[key] = torch.zeros_like(state[key], dtype=torch.float32)
    with pytest.raises(ValueError, match="Invalid packed tensor"):
        d8_inference._load_packed("packed", torch.device("cpu"))
    del state[key]
    with pytest.raises(ValueError, match="do not match"):
        d8_inference._load_packed("packed", torch.device("cpu"))


def _check_layout(model):
    layers = [m for m in model.modules() if isinstance(m, d8_linear.D8Linear)]
    assert len(layers) == 7 * model.config.num_hidden_layers
    assert len({m.table.data_ptr() for m in layers}) == 1
    assert len({m.lut.data_ptr() for m in layers}) == 1
    grouped = d8_inference._use_grouped_decode(model.config)
    for block in model.model.layers:
        attn, mlp = block.self_attn, block.mlp
        assert hasattr(attn, "d8_qkv") == hasattr(mlp, "d8_gate_up") == grouped
        if grouped:
            for group, projections in (
                (attn.d8_qkv, (attn.q_proj, attn.k_proj, attn.v_proj)),
                (mlp.d8_gate_up, (mlp.gate_proj, mlp.up_proj)),
            ):
                for i, layer in enumerate(projections):
                    assert layer.codes.data_ptr() == group.codes[i].data_ptr()


def _fingerprints(model):
    # Compare every buffer and parameter without keeping two models on the GPU.
    result = {}
    for name, value in model.state_dict().items():
        assert value.is_cuda, name
        raw = value.reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
        result[name] = (value.shape, value.dtype, hashlib.sha256(raw).digest())
        del raw
    return result


def _trace(engine, ids, *, graph):
    from kernel.d8_token import decode_ops

    output = engine.generate(ids, max_new_tokens=33, use_cuda_graph=graph, eos_token_id=None)
    state = engine._decoder
    with d8_inference._precision():
        prefill = engine.model(input_ids=ids.to(engine.device), use_cache=True)
        state.reset(prefill)
        scores = []
        with nullcontext() if graph else decode_ops(engine.model):
            for _ in range(32):
                if graph:
                    state.graph.replay()
                    scores.append(state.scores.clone())
                else:
                    scores.append(state.step().clone())
    logits = torch.cat(scores)
    assert torch.isfinite(logits).all()
    assert torch.equal(output[0, ids.size(1) + 1:], logits.argmax(-1))
    end = state.position.item()
    assert end == ids.size(1) + 32
    kv = [t[:, :, :end].cpu() for t in (*state.cache.key_cache, *state.cache.value_cache)]
    return [output.cpu(), prefill.logits.cpu(), logits.cpu(), *kv]


@pytest.mark.skipif(
    os.getenv("GLVQ_TEST_PACKED") != "1" or not (
        torch.cuda.is_available() and os.getenv("GLVQ_BASE") and os.getenv("GLVQ_EXPORT")
    ),
    reason="Set GLVQ_TEST_PACKED=1, GLVQ_BASE and GLVQ_EXPORT with the CUDA extension installed",
)
@torch.inference_mode()
def test_packed_roundtrip(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected CUDA extension build or repeated D8 conversion")

    monkeypatch.setattr(d8_linear, "_load_jit", unexpected)
    base = os.environ["GLVQ_BASE"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    prompt = "The capital of France is"
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with TemporaryDirectory(dir=tmp_path) as folder:
        packed = Path(folder) / "packed"
        original = GLVQForCausalLM.from_quantized(base, os.environ["GLVQ_EXPORT"])
        _check_layout(original.model)
        expected = _fingerprints(original.model)
        eos = original.model.generation_config.eos_token_id
        original.save_pretrained(packed, tokenizer=tokenizer)
        reference = _trace(original, ids, graph=False)
        del original
        gc.collect()
        torch.cuda.empty_cache()

        for name in ("_load", "_convert", "make_tables"):
            monkeypatch.setattr(d8_inference, name, unexpected)
        for name in ("fit_map", "pack_codes", "make_tables"):
            monkeypatch.setattr(d8_linear, name, unexpected)
        restored = GLVQForCausalLM.from_pretrained(packed)
        saved_tokenizer = AutoTokenizer.from_pretrained(packed, local_files_only=True)
        assert torch.equal(ids, saved_tokenizer(prompt, return_tensors="pt").input_ids)
        assert restored.model.generation_config.eos_token_id == eos
        _check_layout(restored.model)
        assert _fingerprints(restored.model) == expected
        actual = _trace(restored, ids, graph=True)
        for i, (a, b) in enumerate(zip(actual, reference, strict=True)):
            assert a.dtype == b.dtype and torch.equal(a, b), f"Packed inference trace mismatch at {i}"
