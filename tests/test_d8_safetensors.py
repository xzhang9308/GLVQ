# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""CPU format and offline model resolution tests."""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from kernel import GLVQForCausalLM, d8_safetensors as d8


def test_nibble_order_and_constant_group():
    ids = torch.tensor([[0xf0], [0x4f]], dtype=torch.uint8)
    logs = d8._log_scales(ids, torch.tensor([-3., 1.]), torch.tensor([.25, 0.]))
    assert torch.equal(logs.squeeze(-1), torch.tensor([[-3., 1.], [.75, 1.]]))
    with pytest.raises(ValueError):
        d8._log_scales(ids, torch.zeros(2), -torch.ones(2))


def test_sign_layout():
    raw = torch.tensor([129, 2], dtype=torch.uint8)
    assert d8._signs(raw).tolist() == [-1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1]


def test_resolve_local_and_hub(tmp_path, monkeypatch):
    get = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(d8, "snapshot_download", get)
    assert d8.resolve_model(tmp_path) == tmp_path
    with pytest.raises(FileNotFoundError):
        d8.resolve_model(tmp_path / "missing")
    get.assert_not_called()
    with pytest.raises(FileNotFoundError, match="safetensors"):
        d8.resolve_model("org/model")
    for filename in ("model.safetensors", "config.json", "generation_config.json"):
        (tmp_path / filename).touch()
    assert d8.resolve_model("org/model", revision="rev", local_files_only=True) == tmp_path
    args = get.call_args.kwargs
    assert args["repo_id"] == "org/model" and args["revision"] == "rev" and args["local_files_only"]
    assert not any(name.endswith((".pt", ".py", ".pth")) for name in args["allow_patterns"])


def test_shared_constants():
    source = d8.make_e8p_source_table()
    norm = d8._make_e8p_raw_codebook().square().mean().sqrt()
    shared = dict(e8p_source_parity=source.sum(1).long() & 1, e8p_shift=.25 / norm, e8p_sources=source / norm)
    d8._validate_e8p(shared)
    shared["e8p_shift"] = shared["e8p_shift"].half().float()
    shared["e8p_sources"] = shared["e8p_sources"].half().float()
    d8._validate_e8p(shared)
    shared["e8p_shift"] /= 2
    shared["e8p_sources"] /= 2
    with pytest.raises(ValueError, match="E8P"):
        d8._validate_e8p(shared)


def test_projection_roundtrip():
    n = 256
    layer = d8.GLVQWeight(torch.randn(n, n), d8._CONFIG)
    shared = {k: x for k, x in layer.named_buffers() if k.startswith("e8p_")}
    state = {k: getattr(layer, k) for k in ("codes", "generators", "offsets", "companding_logits")}
    for k in ("hadamard_signs", "hadamard_output_signs"):
        bits = getattr(layer, k).reshape(-1, 8).lt(0).long()
        state[k] = (bits << torch.arange(8)).sum(1).byte()
    state.update(log_min=torch.tensor([0., -1.]), log_step=torch.tensor([.01, .05]),
                 log_ids=torch.arange(n, dtype=torch.uint8).reshape(n, 1))

    def take(name, shape, dtype=torch.float32):
        x = state[name]
        assert x.shape == shape and x.dtype == dtype
        return x

    new = d8._projection(take, "", n, n, shared)
    with torch.no_grad():
        layer.log_scales.copy_(d8._log_scales(state["log_ids"], state["log_min"], state["log_step"]))
        assert torch.equal(new.quantized_weight(), layer())
    state["companding_logits"] = torch.full((2,), -1000.)
    with pytest.raises(ValueError, match="companding"):
        d8._projection(take, "", n, n, shared)


@pytest.mark.skipif(not os.getenv("GLVQ_UNIFORM"), reason="Set GLVQ_UNIFORM to a Uniform model directory")
@torch.inference_mode()
def test_standalone_uniform(monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = Path(os.environ["GLVQ_UNIFORM"])

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected base model, pickle, or network access")

    monkeypatch.setattr(d8, "snapshot_download", forbidden)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    model = d8.load_uniform(folder)
    assert sum(isinstance(m, d8.GLVQLinear) for m in model.modules()) == 224
    assert len(list(model.parameters())) == 67
    assert not any(t.is_meta for t in model.state_dict().values())
    del model
    if torch.cuda.is_available():
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        slow = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_fast=False)
        text = "Question: What is 4 + 6?\nAnswer: 10"
        assert tok.encode(text) == slow.encode(text)
        ids = tok("The capital of France is", return_tensors="pt").input_ids
        engine = GLVQForCausalLM.from_pretrained(folder)
        graph = engine.generate(ids, max_new_tokens=32, eos_token_id=None)
        eager = engine.generate(ids, max_new_tokens=32, eos_token_id=None, use_cuda_graph=False)
        assert torch.equal(graph, eager)

        # Cross the short-attention boundary. Compare all scores because
        # differing logits may still select identical greedy tokens.
        from kernel.d8_inference import _Decoder, _precision
        from kernel.d8_token import decode_ops

        prompt = ids.repeat(1, 128)[:, :128].to(engine.device)
        with _precision():
            prefill = engine.model(input_ids=prompt, use_cache=True)
            state = _Decoder(engine.model, engine.device, 512)
            with decode_ops(engine.model):
                state.capture(prefill)
                state.reset(prefill)
                reference = torch.cat([state.step() for _ in range(64)])
            assert torch.isfinite(reference).all()
            for _ in range(2):
                state.reset(prefill)
                for expected in reference:
                    state.graph.replay()
                    assert torch.equal(state.scores[0], expected)
