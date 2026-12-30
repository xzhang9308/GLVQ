# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Load a self-contained Uniform D8 checkpoint without a floating point base model."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

from src.glvq import GLVQConfig, GLVQLinear, GLVQWeight, _make_e8p_raw_codebook, make_e8p_source_table

FORMAT = "glvq-d8-uniform-v1"
_FILES = (
    "config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "LICENSE.txt", "Notice",
)
_CONFIG = GLVQConfig(
    hadamard_block_size=2048, hadamard_output_block_size=2048, companding_mu=0.1,
    companding_learnable=True, companding_mu_max=8.0, companding_clip=3.0, companding_soft_tail=True,
)


def resolve_model(model, *, revision=None, local_files_only=False):
    """Resolve a directory or an owner/repository ID to one local snapshot."""
    folder = Path(model).expanduser()
    if folder.is_dir():
        return folder
    if not isinstance(model, str) or model.count("/") != 1 or model.startswith((".", "/", "~")):
        raise FileNotFoundError(f"Model directory does not exist: {folder}")
    folder = Path(snapshot_download(
        repo_id=model, revision=revision, local_files_only=local_files_only, allow_patterns=list(_FILES),
    ))
    for filename in ("model.safetensors", "config.json", "generation_config.json"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(f"Expected {filename} in the Uniform model repository")
    return folder


def _metadata(meta):
    if not meta or meta.get("format") != "pt":
        raise ValueError("Expected PyTorch Safetensors metadata")
    fields = (
        "bits", "dimension", "codebook", "group_size", "deformation", "companding_enabled",
        "companding_mu_min", "companding_mu_max", "companding_clip", "companding_learnable",
        "companding_scope", "companding_soft_tail", "companding_normalization",
        "hadamard_block_size", "hadamard_output_block_size", "hadamard_full",
    )
    expected = {k: getattr(_CONFIG, k) for k in fields}
    expected.update(scale_bits=4, negative_sign_bit=1)
    if json.loads(meta.get("decode", "null")) != expected:
        raise ValueError("Unsupported Uniform D8 decoding parameters")


def _signs(data):
    bits = (data[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1
    return 1 - 2 * bits.flatten().to(torch.int8)


def _validate_e8p(shared):
    source = make_e8p_source_table()
    normalization = _make_e8p_raw_codebook().square().mean().sqrt()
    # Some exports rounded the shared table to FP16 during training.
    # Validate the table and shift together and always decode the stored values.
    valid = any(
        torch.equal(shared["e8p_sources"], (source / normalization).to(dtype).float())
        and torch.equal(shared["e8p_shift"], (0.25 / normalization).to(dtype).float())
        for dtype in (torch.float32, torch.float16)
    )
    if not valid or not torch.equal(shared["e8p_source_parity"], source.sum(1).long() & 1):
        raise ValueError("Invalid E8P constants")


def _log_scales(ids, lo, step):
    # The even-numbered input group occupies the low nibble of each byte.
    indices = torch.stack((ids & 15, ids >> 4), dim=-1).flatten(1)
    logs = lo + indices.float() * step
    scales = logs.exp()
    if (step < 0).any() or not (torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError("Invalid D8 scale range")
    return logs.unsqueeze(-1)


def _projection(take, prefix, inputs, outputs, shared):
    # Skip the training initializer, which would fit new codes to a dense matrix.
    q = GLVQWeight.__new__(GLVQWeight)
    nn.Module.__init__(q)
    q.config = _CONFIG
    q.in_features, q.out_features = inputs, outputs
    groups = q.num_groups
    q.hadamard_block_size = q.config.hadamard_block_size
    q.hadamard_output_block_size = q.config.hadamard_output_block_size
    q.hadamard_block_sizes = q._decompose_hadamard_blocks(inputs, q.hadamard_block_size)
    q.hadamard_output_block_sizes = q._decompose_hadamard_blocks(outputs, q.hadamard_output_block_size)
    for name, value in shared.items():
        q.register_buffer(name, value)
    for name, size in (("hadamard_signs", inputs), ("hadamard_output_signs", outputs)):
        q.register_buffer(name, _signs(take(prefix + name, (size // 8,), torch.uint8)))
    q.register_buffer("codes", take(prefix + "codes", (groups, outputs * 16, 2), torch.uint8))
    for name, shape in (("generators", (groups, 8, 8)), ("offsets", (groups, 8)),
                        ("companding_logits", (groups,))):
        q.register_buffer(name, take(prefix + name, shape))
    if not (q.companding_mus() > 0).all():
        raise ValueError(f"Invalid companding parameters: {prefix}")
    q.register_buffer("log_scales", _log_scales(
        take(prefix + "log_ids", (outputs, groups // 2), torch.uint8),
        take(prefix + "log_min", (groups,)), take(prefix + "log_step", (groups,)),
    ))
    return GLVQLinear(q)


def load_uniform(folder):
    """Populate the Llama skeleton entirely from the tensor file on CPU."""
    config = LlamaConfig.from_pretrained(folder, local_files_only=True)
    expected = dict(glvq_format=FORMAT, model_type="llama", hidden_size=4096, intermediate_size=11008,
                    vocab_size=32000, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=32,
                    max_position_embeddings=4096, hidden_act="silu", tie_word_embeddings=False,
                    attention_bias=False, mlp_bias=False, rope_scaling=None, rope_theta=10000.,
                    rms_norm_eps=1e-5, pretraining_tp=1)
    if any(getattr(config, k, None) != v for k, v in expected.items()):
        raise ValueError("Expected a GLVQ Uniform Llama 2 7B configuration")
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = LlamaForCausalLM(config)
    model.generation_config = GenerationConfig.from_pretrained(folder, local_files_only=True)
    with safe_open(str(folder / "model.safetensors"), framework="pt", device="cpu") as f:
        _metadata(f.metadata())
        remaining = set(f.keys())

        def take(key, shape, dtype=torch.float32):
            if key not in remaining:
                raise ValueError(f"Missing Uniform tensor: {key}")
            remaining.remove(key)
            value = f.get_tensor(key)
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Wrong shape or dtype: {key}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite Uniform tensor: {key}")
            return value

        shared = dict(e8p_sources=take("glvq.e8p_sources", (256, 8)),
                      e8p_shift=take("glvq.e8p_shift", ()),
                      e8p_source_parity=take("glvq.e8p_source_parity", (256,), torch.int64))
        _validate_e8p(shared)
        for name, layer in list(model.named_modules()):
            if isinstance(layer, nn.Linear) and name != "lm_head":
                parent, _, key = name.rpartition(".")
                new = _projection(take, name + ".", layer.in_features, layer.out_features, shared)
                setattr(model.get_submodule(parent), key, new)
        for name, parameter in model.named_parameters():
            parent, _, key = name.rpartition(".")
            tensor = take(name, parameter.shape, torch.float16)
            setattr(model.get_submodule(parent), key, nn.Parameter(tensor, requires_grad=False))
        if remaining:
            raise ValueError(f"Unexpected Uniform tensors: {sorted(remaining)[:3]}")
    return model.eval()


@torch.no_grad()
def load_dense(model, *, device="cuda", dtype=torch.float16, revision=None, local_files_only=False):
    """Decode Uniform D8 weights once for evaluation with standard Transformers layers."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected FP16, BF16 or FP32")
    directory = resolve_model(model, revision=revision, local_files_only=local_files_only)
    result = load_uniform(directory)
    names = [name for name, layer in result.named_modules() if isinstance(layer, GLVQLinear)]
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for name in names:
            q = result.get_submodule(name).quantized_weight.to(device)
            dense = nn.Linear(q.in_features, q.out_features, bias=False, device="meta", dtype=dtype)
            dense.weight = nn.Parameter(q().to(dtype), requires_grad=False)
            if not torch.isfinite(dense.weight).all():
                raise ValueError(f"Nonfinite decoded weight: {name}")
            parent, _, key = name.rpartition(".")
            setattr(result.get_submodule(parent), key, dense)
            del q
    finally:
        torch.set_float32_matmul_precision(old)
    return result.to(device=device, dtype=dtype).eval()
