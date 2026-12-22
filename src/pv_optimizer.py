# Modified by the GLVQ authors from AQLM src/pv_optimizer.py (e79a896, Apache-2.0).
# See LICENSE-APACHE-2.0 for the original code and LICENSE for GLVQ changes.

"""PV-Tuning with full-matrix straight-through targets on quantizer owner ranks."""
import math
from enum import Enum, auto
from typing import Dict, Iterator, Optional, Sequence

import torch
from torch import nn
import torch.distributed as dist

from src.configurable_adam import ConfigurableAdamW
from src.glvq import GLVQWeight
from src.glvq_pv import update_glvq_codes_
from src.pv_utils import YourQuantizedWeightIsInAnotherRank


class ParameterRole(Enum):
    NON_QUANTIZED_PARAMETER = auto()
    QUANTIZED_REPRESENTATION_PARAMETER = auto()
    QUANTIZED_PARAMETER = auto()


class GLVQPVOptimizer(ConfigurableAdamW):
    """Update continuous P groups with LAMB or Adam and dense V targets with LAMB.

    Each GLVQ matrix and its persistent FP32 target live on one rank. FSDP
    manages the student weights separately. The targets retain their residual
    across steps (delta decay zero), while the student sees only decoded weights.
    """

    def __init__(
        self,
        named_dequantized_params: dict[str, nn.Parameter],
        named_quantized_params: dict[str, GLVQWeight | YourQuantizedWeightIsInAnotherRank],
        *,
        update_non_quantized_parameters: dict,
        update_codebooks_and_scales: dict,
        update_codes: dict,
        max_code_change_per_step: float = 0.01,
        code_trust_ratio: float = 0.01,
    ):
        if not named_quantized_params or not named_quantized_params.keys() <= named_dequantized_params.keys():
            raise ValueError("Expected a nonempty mapping from student parameter names to GLVQ weights")
        if not 0 <= max_code_change_per_step <= 1 or not math.isfinite(code_trust_ratio) or code_trust_ratio < 0:
            raise ValueError("Invalid code change or trust budget")
        self.max_code_change_per_step = max_code_change_per_step
        self.code_trust_ratio = code_trust_ratio
        self.ordered_quantized_weight_names = tuple(sorted(named_quantized_params))
        self.quantized_weights_by_name = named_quantized_params
        self.dequantized_weights_by_name = {
            name: named_dequantized_params[name] for name in self.ordered_quantized_weight_names
        }
        ordinary, continuous = [], []
        self.straight_through_buffer_by_name = {}
        for name, param in named_dequantized_params.items():
            if name not in named_quantized_params:
                if param.requires_grad:
                    ordinary.append(param)
                continue
            qw = named_quantized_params[name]
            if isinstance(qw, YourQuantizedWeightIsInAnotherRank):
                continue
            if not isinstance(qw, GLVQWeight):
                raise TypeError(f"Expected GLVQWeight for {name}")
            continuous.extend(p for p in qw.parameters() if p.requires_grad)
            with torch.no_grad():
                self.straight_through_buffer_by_name[name] = nn.Parameter(qw().float(), requires_grad=False)

        def group(role, params, settings):
            lr = settings["lr"]
            if not math.isfinite(lr) or lr <= 0:
                raise ValueError("PV learning rates must be positive and finite")
            lamb = role == ParameterRole.QUANTIZED_PARAMETER or settings.get("lamb", True)
            return dict(settings, params=params, role=role, lamb=lamb, debias=True)

        super().__init__([
            group(ParameterRole.NON_QUANTIZED_PARAMETER, ordinary, update_non_quantized_parameters),
            group(ParameterRole.QUANTIZED_REPRESENTATION_PARAMETER, continuous, update_codebooks_and_scales),
            group(ParameterRole.QUANTIZED_PARAMETER, list(self.straight_through_buffer_by_name.values()), update_codes),
        ])
        self.sharded = dist.is_initialized() and dist.get_world_size() > 1
        if self.sharded:
            self.sharded_param_sizes_by_rank = _get_sharded_param_sizes_by_rank(self.dequantized_weights_by_name)
            self.target_rank_by_name = {
                name: qw.rank if isinstance(qw, YourQuantizedWeightIsInAnotherRank) else dist.get_rank()
                for name, qw in named_quantized_params.items()
            }

    def iterate_local_quantized_weights(self) -> Iterator[tuple[str, GLVQWeight]]:
        for name, qw in self.quantized_weights_by_name.items():
            if isinstance(qw, GLVQWeight):
                yield name, qw

    def _propagate_gradients(self):
        """Collect the student gradient once and use it for both P and V."""
        gradients = {}
        for name, param in self.dequantized_weights_by_name.items():
            if param.grad is None and param.numel():
                raise RuntimeError(f"Missing gradient for quantized student weight {name}")
            gradients[name] = param.grad.reshape(-1) if param.grad is not None else param.new_empty(0)
        if self.sharded:
            gradients = _aggregate_tensors_by_name(
                gradients, self.sharded_param_sizes_by_rank, self.target_rank_by_name,
                name_order=self.ordered_quantized_weight_names,
            )
        with torch.enable_grad():
            for name, qw in self.iterate_local_quantized_weights():
                gradient = gradients[name].view(qw.shape)
                target = self.straight_through_buffer_by_name[name]
                target.grad = gradient.to(target)
                qw().backward(gradient)

    @torch.no_grad()
    def _check_finite(self, *, gradients):
        device = next(iter(self.dequantized_weights_by_name.values())).device
        finite = torch.ones((), device=device, dtype=torch.int32)
        for group in self.param_groups:
            for param in group["params"]:
                value = param.grad if gradients else param
                if value is not None:
                    finite.mul_(torch.isfinite(value).all().to(device=device, dtype=torch.int32))
        if self.sharded:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("Non-finite PV " + ("gradient" if gradients else "parameter"))

    def step(self):
        self._propagate_gradients()
        self._check_finite(gradients=True)
        super().step()
        self._check_finite(gradients=False)
        for name, qw in self.iterate_local_quantized_weights():
            update_glvq_codes_(
                qw, reference_weight=self.straight_through_buffer_by_name[name],
                max_update_fraction=self.max_code_change_per_step, trust_ratio=self.code_trust_ratio,
            )
        self._update_dequantized_weights()

    @torch.no_grad()
    def _update_dequantized_weights(self):
        """Send each owner's decoded result to the corresponding FSDP shards."""
        pending = []
        for name in self.ordered_quantized_weight_names:
            qw = self.quantized_weights_by_name[name]
            weight = self.dequantized_weights_by_name[name]
            if not self.sharded:
                weight.copy_(qw().view_as(weight))
            elif isinstance(qw, GLVQWeight):
                parts = qw().to(weight.dtype).flatten().split(self.sharded_param_sizes_by_rank[name])
                for rank, part in enumerate(parts):
                    if not part.numel():
                        continue
                    if rank == dist.get_rank():
                        weight.copy_(part.view_as(weight))
                    else:
                        pending.append(dist.isend(part, dst=rank))
            elif weight.numel():
                pending.append(dist.irecv(weight, src=qw.rank))
        for handle in pending:
            handle.wait()

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none=set_to_none)
        # Dense student weights collect gradients but are outside the optimizer groups.
        for param in self.dequantized_weights_by_name.values():
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    def _settings(self):
        return dict(
            version=1, max_code_change_per_step=self.max_code_change_per_step, code_trust_ratio=self.code_trust_ratio,
            groups=[{key: group[key] for key in ("lr", "betas", "lamb", "debias", "eps", "weight_decay")}
                    for group in self.param_groups],
        )

    def state_dict(self):
        state = super().state_dict()
        state["glvq_pv"] = self._settings()
        state["quantized_weight_state_dicts"] = {
            name: qw.state_dict() for name, qw in self.iterate_local_quantized_weights()
        }
        state["straight_through_buffers"] = {
            name: param.detach() for name, param in self.straight_through_buffer_by_name.items()
        }
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        state = dict(state_dict)
        if state.pop("glvq_pv", None) != self._settings():
            raise ValueError("PV settings changed since the saved checkpoint")
        quantizers = state.pop("quantized_weight_state_dicts")
        targets = state.pop("straight_through_buffers")
        if not quantizers.keys() == targets.keys() == self.straight_through_buffer_by_name.keys():
            raise ValueError("PV quantizer ownership changed since the saved checkpoint")
        for name, qw in self.iterate_local_quantized_weights():
            qw.load_state_dict(quantizers[name])
            self.straight_through_buffer_by_name[name].copy_(targets[name])
        super().load_state_dict(state)


def _get_sharded_param_sizes_by_rank(named_dequantized_params: Dict[str, torch.Tensor]) -> Dict[str, Sequence[int]]:
    """For each parameter name, return a tuple of sizes (numbers of elements) this parameter across all FSDP ranks"""
    assert torch.distributed.is_initialized()
    own_dequantized_param_shard_size = {name: param.numel() for name, param in named_dequantized_params.items()}
    world_size = torch.distributed.get_world_size()
    gathered_list = [{} for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered_list, own_dequantized_param_shard_size)
    assert all(name in sizes_dict for sizes_dict in gathered_list for name in own_dequantized_param_shard_size)
    dequantized_param_sizes_by_rank = dict()
    for name in named_dequantized_params.keys():
        dequantized_param_sizes_by_rank[name] = [gathered_list[rank][name] for rank in range(world_size)]
    return dequantized_param_sizes_by_rank


def _aggregate_tensors_by_name(
    sharded_tensors_by_name: Dict[str, torch.Tensor],
    shard_sizes_by_name: Dict[str, Sequence[int]],
    target_rank_by_name: Dict[str, int],
    name_order: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    :param sharded_tensors_by_name: a dictionary from string to flat (1d) tensors available on the current shard
    :note: the keys should be the same across ranks and go in the same order; if not, use ordered_names
    :param shard_sizes_by_name: a dictionary from name to a list of sizes (numel) for this key across ranks
    :param target_rank_by_name: a dictionary from name to a rank that this name should be aggregated to
    :param name_order: if specified, this defines the order in which devices go over named shards
    """
    assert torch.distributed.is_initialized()
    own_rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    aggregated_tensors_by_name = dict()
    async_ops = list()

    for name in sorted(sharded_tensors_by_name.keys()) if name_order is None else name_order:
        shard = sharded_tensors_by_name[name]
        assert shard.ndim == 1
        destination_rank = target_rank_by_name[name]
        shard_sizes: Sequence[int] = shard_sizes_by_name[name]
        if destination_rank == own_rank:
            total_numel = sum(shard_sizes)
            combined_buffer = torch.full((total_numel,), fill_value=torch.nan, dtype=shard.dtype, device=shard.device)
            gather_buffers = list(combined_buffer.split_with_sizes(shard_sizes))
            assert all(
                part.untyped_storage().data_ptr() == combined_buffer.untyped_storage().data_ptr()
                for part in gather_buffers
            )
            for i in range(world_size):
                if shard_sizes[i] == 0:
                    continue  # optimization: this handles FSDP where some param/grad shards are empty
                elif i != own_rank:
                    async_ops.append(torch.distributed.irecv(gather_buffers[i], src=i))
                else:
                    gather_buffers[i].copy_(shard)
            aggregated_tensors_by_name[name] = combined_buffer
        else:
            if shard_sizes[own_rank] == 0:
                continue
            async_ops.append(torch.distributed.isend(shard, destination_rank))

    for handle in async_ops:
        handle.wait()
    return aggregated_tensors_by_name
