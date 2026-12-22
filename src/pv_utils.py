# Modified by the GLVQ authors from AQLM src/pv_utils.py (e79a896, Apache-2.0).
# See LICENSE-APACHE-2.0 for the original code and LICENSE for GLVQ changes.

"""Dense model construction, quantizer ownership and export for PV-Tuning."""
import dataclasses
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from itertools import chain
from typing import Dict, List, Optional

import torch
from torch import nn as nn

from src.glvq import GLVQLinear, GLVQWeight


def create_dequantized_model(
    model: nn.Module, *, reuse_non_quantized: bool, dequantized_dtype: Optional[torch.dtype] = None,
    dequantization_device: Optional[torch.device] = None,
) -> tuple[nn.Module, dict[str, GLVQWeight]]:
    """Decode GLVQ layers for FSDP while sharing ordinary parameters with the source."""
    if not reuse_non_quantized:
        raise ValueError("PV requires shared non-quantized model parameters")
    memo = {}
    master_parameters = {}
    for name, module in model.named_modules():
        if not isinstance(module, GLVQLinear):
            continue
        qw = module.quantized_weight
        original_device = next(qw.parameters()).device
        dense = nn.Linear(qw.in_features, qw.out_features, bias=False, device=original_device,
                          dtype=dequantized_dtype or next(qw.parameters()).dtype)
        with torch.no_grad():
            try:
                if dequantization_device is not None:
                    qw.to(dequantization_device)
                dense.weight.copy_(qw())
            finally:
                if dequantization_device is not None:
                    qw.to(original_device)
        dense.bias = module.bias
        memo[id(module)] = dense
        master_parameters[f"{name}.weight"] = qw
    if not master_parameters:
        raise ValueError("PV requires a model with GLVQLinear layers")
    for tensor in chain(model.parameters(), model.buffers()):
        memo[id(tensor)] = tensor
    decoded = deepcopy(model, memo=memo)
    verify_dequantized_model(decoded, master_parameters)
    return decoded, master_parameters


def verify_dequantized_model(dequantized_model: nn.Module, master_parameters: dict):
    """Test that the dequantized model parameters still match the dequantized_to_master dictionary"""
    unmatched_master_parameters = set(master_parameters.keys())
    for name, param_or_buffer in chain(dequantized_model.named_parameters(), dequantized_model.named_buffers()):
        if name not in master_parameters:
            continue  # non-quantized weight
        master_param_or_buffer = master_parameters[name]
        assert param_or_buffer.shape == master_param_or_buffer.shape
        unmatched_master_parameters.remove(name)
    assert len(unmatched_master_parameters) == 0, f"Found unmatched tensors: {unmatched_master_parameters}"


def get_original_named_parameters_from_fsdp_module(dequantized_model) -> Dict[str, nn.Parameter]:
    return {name.replace("_fsdp_wrapped_module.", ""): param for name, param in dequantized_model.named_parameters()}


@torch.no_grad()
def gather_pv_non_quantized_state(model: nn.Module, state_spec: dict) -> dict:
    """Export only non-quantized state from FULL_SHARD/use_orig_params shards.

    Gathering CPU shards avoids FSDP full-state unsharding after checkpointed
    backward and never materializes the quantized matrices as dense GPU copies.
    All ranks must call this in the same order, outside forward/backward.
    """
    if state_spec is None:
        raise ValueError("PV export requires pre-FSDP non-quantized state shapes")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    clean = lambda name: name.replace("_fsdp_wrapped_module.", "")
    params = {clean(name): tensor for name, tensor in model.named_parameters(remove_duplicate=False)}
    buffers = {clean(name): tensor for name, tensor in model.named_buffers(remove_duplicate=False)}
    result = {}
    group = torch.distributed.new_group(backend="gloo")
    try:
        for name, (shape, is_parameter) in sorted(state_spec.items()):
            if not is_parameter:
                if rank == 0:
                    tensor = buffers[name].detach().cpu().clone()
                    assert tuple(tensor.shape) == shape, name
                    result[name] = tensor
                continue
            shard = params[name].detach().flatten().cpu()
            sizes = [None] * world_size
            torch.distributed.all_gather_object(sizes, shard.numel(), group=group)
            expected = 1
            for dimension in shape:
                expected *= dimension
            if sum(sizes) != expected:
                raise RuntimeError(f"PV export shard size mismatch for {name}: {sizes} vs {shape}")
            padded = torch.zeros(max(sizes), dtype=shard.dtype)
            padded[:shard.numel()].copy_(shard)
            received = [torch.empty_like(padded) for _ in sizes] if rank == 0 else None
            torch.distributed.gather(padded, gather_list=received, dst=0, group=group)
            if rank == 0:
                result[name] = torch.cat([part[:size] for part, size in zip(received, sizes)]).reshape(shape)
            del shard, padded, received
        # All per-rank quantized files are written before this collective.
        torch.distributed.barrier(group=group)
    finally:
        torch.distributed.destroy_process_group(group)
    return result


def split_quantized_weights_between_ranks(quantized_weights: Dict[str, GLVQWeight], verify_checksums: bool):
    """
    Split all quantized weights between ranks in a distributed setup; uses greedy knapsack heuristic.
    Note that unlike FSDP, this heuristic will always assign the entire quantized weight to one rank.

    :param quantized_weights: a dictionary [parameter_name] -> GLVQWeight
    :returns: a dictionary similar to quantized weights or pointers to different ranks.
        If your rank stores this quantized weight for [name], then returned_dict[name] is quantized_weights[name]
        Otherwise, returned_dict[name] = YourQuantizedWeightIsInAnotherRank(rank=where_it_is_stored)
    :param verify_checksums: if True, synchronize with other ranks and verify that parameters are split consistently.
        If False, do not synchronize, but instead print a hash of checksum for each rank to be verified by the user.
    """
    assert torch.distributed.is_initialized()
    own_rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    all_quantized_weights: Dict[GLVQWeight, List[str]] = defaultdict(list)
    for name, quantized_weight in quantized_weights.items():
        all_quantized_weights[quantized_weight].append(name)

    # order quantized weights in a rank-agnostic way: order by (param size desc, linked param name asc)
    def _compute_size(qw: GLVQWeight) -> float:
        return qw.out_features * qw.in_features * qw.estimate_nbits_per_parameter()

    ordered_quantized_weights = sorted(
        all_quantized_weights, key=lambda qw: (-_compute_size(qw), min(all_quantized_weights[qw]))
    )
    assert len(ordered_quantized_weights) > 0, "internal error: could not find any linked GLVQWeight in state"

    # split between ranks
    quantized_weight_to_rank = dict()
    total_size_by_rank = [0 for _ in range(world_size)]
    for quantized_weight in ordered_quantized_weights:
        least_busy_rank = min(range(world_size), key=lambda rank: total_size_by_rank[rank])
        total_size_by_rank[least_busy_rank] += _compute_size(quantized_weight)
        quantized_weight_to_rank[quantized_weight] = least_busy_rank

    checksum = tuple(
        (min(all_quantized_weights[qw]), quantized_weight_to_rank[qw], _compute_size(qw))
        for qw in ordered_quantized_weights
    )
    if verify_checksums:
        checksums = [() for _ in range(world_size)]
        torch.distributed.all_gather_object(checksums, checksum)
        assert checksums[own_rank] == checksum, (checksums, own_rank, checksum)
        assert all(other_checksum == checksum for other_checksum in checksums), checksums
    else:
        hashing = hashlib.sha256()
        hashing.update(json.dumps(checksum).encode())
        print(end=f"Splitting quantized weights, rank {own_rank} checksum hash: {hashing.hexdigest()}\n")

    sharded_quantized_weights = dict()
    for name, quantized_weight in list(quantized_weights.items()):
        target_rank = quantized_weight_to_rank[quantized_weight]
        if target_rank == own_rank:
            sharded_quantized_weights[name] = quantized_weight
        else:
            sharded_quantized_weights[name] = YourQuantizedWeightIsInAnotherRank(target_rank)
    return sharded_quantized_weights


@dataclasses.dataclass(init=True, frozen=True)
class YourQuantizedWeightIsInAnotherRank:
    """This replaces quantized weights that are not held on this rank"""

    rank: int
