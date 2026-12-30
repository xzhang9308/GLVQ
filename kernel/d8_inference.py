# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Single-request greedy generation from exported GLVQ D8 checkpoints."""

from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, StaticCache
from transformers.models.llama.modeling_llama import LlamaSdpaAttention
from transformers.models.mistral.modeling_mistral import MistralSdpaAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention

from src.modelutils import get_model

from .d8_safetensors import load_uniform, resolve_model
from .d8_linear import D8Linear, ProjectionGroup, load_extension, make_tables, validate_projection

_ATTENTION = {"llama": LlamaSdpaAttention, "mistral": MistralSdpaAttention, "qwen2": Qwen2SdpaAttention}
_MODEL_EOS = object()
_PACKED_FORMAT = "glvq-d8-v1"


def _check_config(config):
    if config.model_type not in _ATTENTION or getattr(config, "pretraining_tp", 1) != 1:
        raise ValueError("Expected a Llama, Mistral or Qwen2 model without tensor parallelism")
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads:
        raise ValueError("num_key_value_heads must divide num_attention_heads")
    if config.hidden_size != heads * 128 or getattr(config, "head_dim", 128) != 128:
        raise ValueError("Expected 128 features per attention head")
    for width in (config.hidden_size, config.intermediate_size, kv_heads * 128):
        if not 0 < width <= 32768 or width % 256:
            raise ValueError("D8 projection widths must be multiples of 256 up to 32768")
    scaling = getattr(config, "rope_scaling", None)
    if scaling and scaling.get("rope_type", scaling.get("type")) != "llama3":
        raise ValueError("Only standard RoPE and Llama 3 RoPE are supported")


def _use_grouped_decode(config):
    # The original grouped projections and token operators require equal Q/K/V
    # shapes and a specific MLP width. Other models use individual D8 projections.
    return (
        config.model_type == "llama" and config.hidden_size == 4096
        and config.intermediate_size == 11008 and config.num_hidden_layers == 32
        and config.num_attention_heads == config.num_key_value_heads == 32
        and config.hidden_act == "silu" and not config.rope_scaling
    )


def _check_inputs(ids, count, config):
    if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("Provide one unpadded prompt as a [1, length] LongTensor")
    limit = min(4096, config.max_position_embeddings)
    if type(count) is not int or count < 1 or ids.size(1) + count > limit:
        raise ValueError(f"Require positive max_new_tokens and at most {limit} total tokens")
    if ids.min() < 0 or ids.max() >= config.vocab_size:
        raise ValueError("Input outside the model vocabulary")


@contextmanager
def _precision():
    old = torch.get_float32_matmul_precision()
    reduced = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = reduced
        torch.set_float32_matmul_precision(old)


def _load(base_model, checkpoint):
    config = AutoConfig.from_pretrained(base_model, local_files_only=True)
    _check_config(config)
    folder = Path(checkpoint)
    for file in [*(f"{i}.pth" for i in range(config.num_hidden_layers)), "not_quantized_weights.pt"]:
        if not (folder / file).is_file():
            raise FileNotFoundError(f"Expected an exported GLVQ layer directory. Missing {folder / file}")
    model = get_model(str(base_model), str(folder), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    # A partial export must not silently retain the base embedding or head.
    saved = torch.load(folder / "not_quantized_weights.pt", map_location="cpu", weights_only=True)
    ordinary = {k: p for k, p in model.named_parameters() if not k.startswith("model.layers.")}
    if saved.keys() != ordinary.keys() or any(
        not torch.equal(saved[k].to(p), p) for k, p in ordinary.items()
    ):
        raise ValueError("Incomplete or incompatible non-quantized weights")
    return model


def _projections(model):
    config = model.config
    hidden, intermediate = config.hidden_size, config.intermediate_size
    kv = config.num_key_value_heads * 128
    for index, block in enumerate(model.model.layers):
        attn, mlp = block.self_attn, block.mlp
        if (
            not isinstance(attn, _ATTENTION[config.model_type])
            or attn.layer_idx != index
            or attn.num_heads != config.num_attention_heads
            or attn.num_key_value_heads != config.num_key_value_heads
            or attn.head_dim != 128
        ):
            raise ValueError(f"Layer {index} requires matching {config.model_type} SDPA attention")
        for owner, name, inputs, outputs in (
            (attn, "q_proj", hidden, hidden),
            (attn, "k_proj", hidden, kv),
            (attn, "v_proj", hidden, kv),
            (attn, "o_proj", hidden, hidden),
            (mlp, "gate_proj", hidden, intermediate),
            (mlp, "up_proj", hidden, intermediate),
            (mlp, "down_proj", intermediate, hidden),
        ):
            yield owner, name, inputs, outputs


def _group_projections(model):
    for block in model.model.layers:
        a, m = block.self_attn, block.mlp
        a.d8_qkv = ProjectionGroup(a.q_proj, a.k_proj, a.v_proj)
        m.d8_gate_up = ProjectionGroup(m.gate_proj, m.up_proj)


def _preserve_rope(model):
    # Transformers 4.43 normally omits these tables from state_dict. Recomputing
    # them at a different precision can change logits even with identical weights.
    length = min(4096, model.config.max_position_embeddings)
    for path, rope in model.named_modules():
        if not path.endswith(".rotary_emb"):
            continue
        rope.register_buffer("inv_freq", rope.inv_freq, persistent=True)
        if model.config.model_type != "qwen2":
            continue
        for name in ("cos_cached", "sin_cached"):
            table = getattr(rope, name)
            if table.size(0) < length:
                raise ValueError("Incomplete Qwen2 rotary cache")
            # Avoid serializing the unused tail of a long-context table.
            rope.register_buffer(name, table[:length].clone(), persistent=True)
        rope.max_seq_len_cached = length


def _convert(model, device):
    grouped = _use_grouped_decode(model.config)
    targets = []
    for owner, name, inputs, outputs in _projections(model):
        layer = getattr(owner, name)
        validate_projection(layer, inputs, outputs)
        if layer.bias is not None:
            grouped = False
        targets.append((owner, name, layer.quantized_weight, layer.bias))

    # Move ordinary parameters separately to preserve FP32 quantizer data.
    for owner, name, _, _ in targets:
        setattr(owner, name, nn.Identity())
    _preserve_rope(model)
    model.to(device=device, dtype=torch.bfloat16)
    first = targets[0][2]
    for _, _, q, _ in targets:
        if not all(
            torch.equal(getattr(first, attr), getattr(q, attr))
            for attr in ("e8p_sources", "e8p_shift", "e8p_source_parity")
        ):
            raise ValueError("All projections must share the same E8P codebook")
    tables = make_tables(first.to(device=device, dtype=torch.float32))
    while targets:
        # Drop each training module as soon as its packed projection is ready.
        owner, name, q, bias = targets.pop()
        setattr(owner, name, D8Linear(q.to(device=device, dtype=torch.float32), tables, bias))
    if grouped:
        _group_projections(model)
    return model.eval()


def _save_packed(model, directory, tokenizer):
    """Publish the directory only after all files have been written."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        folder = Path(tmp)
        config = copy(model.config)
        config._name_or_path = ""
        config.glvq_format = _PACKED_FORMAT
        config.save_pretrained(folder)
        model.generation_config.to_json_file(folder / "generation_config.json")
        tokenizer.save_pretrained(folder)
        # torch.save preserves shared storage for LUTs and grouped projection views.
        torch.save(model.state_dict(), folder / "glvq_d8.pt")
        folder.rename(directory)


def _load_packed(directory, device):
    folder = Path(directory)
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if getattr(config, "glvq_format", None) != _PACKED_FORMAT:
        raise ValueError("Expected a converted GLVQ D8 model. Use convert.py or supply --checkpoint.")
    _check_config(config)
    # Construct only a skeleton. Llama 3's frequency setup reads actual
    # scalars, while Qwen2 can skip constructing its long-context tables.
    with init_empty_weights(include_buffers=config.model_type == "qwen2"):
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    _preserve_rope(model)
    model.to(dtype=torch.bfloat16)
    grouped = _use_grouped_decode(config)
    for owner, name, _, _ in _projections(model):
        layer = getattr(owner, name)
        if layer.bias is not None:
            grouped = False
        setattr(owner, name, D8Linear.placeholder(layer))
    if grouped:
        _group_projections(model)
    model.generation_config = GenerationConfig.from_pretrained(folder, local_files_only=True)
    state = torch.load(folder / "glvq_d8.pt", map_location=device, weights_only=True, mmap=True)
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("Packed tensors do not match the model configuration")
    for name, ref in expected.items():
        value = state[name]
        if (value.shape != ref.shape or value.dtype != ref.dtype
                or not value.is_contiguous() or value.device != device):
            raise ValueError(f"Invalid packed tensor: {name}")
    # Retain the original views instead of allocating another copy for each layer.
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device).eval()


@contextmanager
def _cuda_device(device):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The D8 backend requires an NVIDIA CUDA GPU")
    with torch.cuda.device(device), _precision():
        if torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError("D8 requires CUDA BF16 support (SM80 or newer)")
        yield torch.device("cuda", torch.cuda.current_device())


@torch.inference_mode()
def convert_checkpoint(base_model, checkpoint, output, *, device="cuda"):
    """Pack a trusted layer export once. Conversion uses PyTorch only."""
    from transformers import AutoTokenizer

    if Path(output).exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with _cuda_device(device) as device:
        tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        model = _convert(_load(base_model, checkpoint), device)
        _save_packed(model, output, tokenizer)


class _QwenStaticCache(StaticCache):
    def get_usable_length(self, new_seq_length, layer_idx=0):
        # Transformers 4.43 Qwen2 SDPA uses this solely to size its RoPE table.
        # Keep it static during graph replay. Actual positions and masking still
        # come from cache_position, including after reset with a different prompt.
        return self.get_max_length() - new_seq_length


class _Decoder:
    """One static cache and optional replay graph for a fixed capacity."""

    def __init__(self, model, device, length):
        self.model = model
        cache_cls = _QwenStaticCache if model.config.model_type == "qwen2" else StaticCache
        self.cache = cache_cls(model.config, 1, length, device, torch.bfloat16)
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.graph = None

    def reset(self, prefill):
        self.token.copy_(prefill.logits[:, -1].argmax(-1, keepdim=True))
        self.position.fill_(prefill.logits.size(1))
        self.cache.reset()
        for i, (key, value) in enumerate(prefill.past_key_values):
            self.cache.key_cache[i][:, :, : key.size(2)].copy_(key)
            self.cache.value_cache[i][:, :, : value.size(2)].copy_(value)

    def step(self):
        result = self.model(
            input_ids=self.token, past_key_values=self.cache, cache_position=self.position, use_cache=True
        )
        scores = result.logits[:, -1]
        self.token.copy_(scores.argmax(-1, keepdim=True))
        self.position.add_(1)
        return scores

    def capture(self, prefill):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.reset(prefill)
                self.step()
            self.reset(prefill)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.scores = self.step()
        self.graph = graph


class GLVQForCausalLM:
    """Inference-only, single-GPU model. Use one request at a time."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._decoder = None
        self._capacity = 0

    @classmethod
    @torch.inference_mode()
    def from_quantized(cls, base_model, checkpoint, *, device="cuda"):
        """Load trusted GLVQ layer files and convert in memory, leaving the export untouched."""
        with _cuda_device(device) as device:
            model = _load(base_model, checkpoint)
            load_extension()
            return cls(_convert(model, device), device)

    @classmethod
    @torch.inference_mode()
    def from_pretrained(cls, directory, *, device="cuda", revision=None, local_files_only=False):
        """Load a local D8 model or a Uniform Hugging Face repository."""
        folder = resolve_model(directory, revision=revision, local_files_only=local_files_only)
        with _cuda_device(device) as device:
            load_extension(allow_jit=False)
            if (folder / "model.safetensors").is_file():
                return cls(_convert(load_uniform(folder), device), device)
            return cls(_load_packed(folder, device), device)

    def save_pretrained(self, directory, *, tokenizer):
        """Save the packed model and tokenizer for subsequent inference."""
        _save_packed(self.model, directory, tokenizer)

    @torch.inference_mode()
    def generate(self, input_ids, *, max_new_tokens=128, use_cuda_graph=True, eos_token_id=_MODEL_EOS):
        """Use model EOS by default. Pass an ID, a list of IDs, or None for fixed-length decoding."""
        from .d8_token import decode_ops

        _check_inputs(input_ids, max_new_tokens, self.model.config)
        if eos_token_id is _MODEL_EOS:
            eos_token_id = self.model.generation_config.eos_token_id
        with torch.cuda.device(self.device), _precision():
            prompt = input_ids.to(self.device)
            if eos_token_id is not None:
                eos = torch.as_tensor(eos_token_id, device=self.device, dtype=torch.long).reshape(-1)
            total = prompt.size(1) + max_new_tokens
            capacity = max(256, 1 << (total - 1).bit_length())
            if self._decoder is None or self._capacity != capacity:
                self._decoder = None
                self._decoder = _Decoder(self.model, self.device, capacity)
                self._capacity = capacity
            state = self._decoder
            prefill = self.model(input_ids=prompt, use_cache=True)
            new = torch.empty((1, max_new_tokens), device=self.device, dtype=torch.long)
            # A cached graph already owns the device work for the token path.
            needs_ops = not use_cuda_graph or state.graph is None
            with decode_ops(self.model) if needs_ops else nullcontext():
                if use_cuda_graph and state.graph is None and max_new_tokens > 1:
                    state.capture(prefill)
                state.reset(prefill)
                new[:, :1].copy_(state.token)
                # Check EOS in blocks so short completions do not consume the full
                # context and the CPU need not synchronize at every decode step.
                for start in range(0, max_new_tokens, 32):
                    end = min(start + 32, max_new_tokens)
                    for i in range(max(1, start), end):
                        if use_cuda_graph:
                            state.graph.replay()
                        else:
                            state.step()
                        new[:, i : i + 1].copy_(state.token)
                    if eos_token_id is not None:
                        stops = (new[0, start:end, None] == eos).any(-1).nonzero()
                        if stops.numel():
                            new = new[:, : start + int(stops[0, 0]) + 1]
                            break
            return torch.cat([prompt, new], dim=1)
