# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Sparse linearized V steps for GLVQ, scored after inverse companding.

Hadamard transforms are orthogonal, so decoded weight L2 and the trust bound
can be computed in the rotated domain. E8P search is approximate: structured
top-K proposals plus all single-bit neighbours, with exact decoded reranking.
"""
import math

import torch


def raw_vectors(weight, module):
    return weight.reshape(module.out_features, module.num_groups, module.config.group_size).permute(
        1, 0, 2
    ).reshape(module.num_groups, module.vectors_per_group, module.config.dimension)


@torch.no_grad()
def update_glvq_codes_(module, *, reference_weight, max_update_fraction=0.01, trust_ratio=0.01):
    """Project a persistent dense target onto a sparse set of E8P code changes."""
    if not 0 <= max_update_fraction <= 1 or (not math.isfinite(trust_ratio) or trust_ratio < 0):
        raise ValueError("invalid PV update fraction or trust ratio")
    if tuple(reference_weight.shape) != module.shape:
        raise ValueError("PV target shape mismatch")
    target = raw_vectors(module.rotate_outputs(module.rotate_features(reference_weight.float())), module)
    current = raw_vectors(module._vectors_to_weight(module.decode_vectors()).float(), module)
    if not torch.isfinite(target).all() or not torch.isfinite(current).all():
        raise FloatingPointError("non-finite GLVQ V-step target or decoded weight")
    priority = (target - current).square().sum(-1).flatten()
    count = min(priority.numel(), math.floor(max_update_fraction * priority.numel()))
    module.pv_last_stats = {"selected": count, "changed": 0, "total": priority.numel(), "relative_change": 0.0}
    if count == 0:
        return module.codes
    selected = priority.topk(count, sorted=True).indices
    groups = selected // module.vectors_per_group
    positions = selected % module.vectors_per_group
    proposals = module.codes.flatten(0, 1)[selected].clone()
    delta2 = torch.zeros(count, device=target.device, dtype=torch.float32)
    identity = torch.eye(module.config.dimension, device=target.device)
    bit_masks = torch.tensor([[1 << i, 0] for i in range(8)] + [[0, 1 << i] for i in range(8)],
                             dtype=torch.uint8, device=target.device)

    for group in groups.unique(sorted=True).tolist():
        slots = torch.where(groups == group)[0]
        for start in range(0, len(slots), module.config.e8p_encode_chunk_size):
            batch = slots[start:start + module.config.e8p_encode_chunk_size]
            pos = positions[batch]
            old_codes = module.codes[group, pos]
            rows = pos // (module.config.group_size // module.config.dimension)
            scale = module.scales()[rows, group] if module.config.uses_rms_scale else torch.ones(
                len(rows), 1, device=target.device
            )
            wanted = target[group, pos]
            normalized = module._transform_block(wanted / scale, group, inverse=False)
            shortlist = module._encode_e8p_block(normalized, group, identity, return_candidates=True)
            neighbours = old_codes[:, None, :].bitwise_xor(bit_masks[None, :, :])
            candidates = torch.cat((old_codes[:, None, :], shortlist, neighbours), dim=1)
            lattice = module._decode_e8p_codes(candidates).float() + module.offsets[group].float()
            decoded = lattice @ module.generators[group].float().T
            decoded = module._transform_block(decoded, group, inverse=True) * scale[:, None, :]
            losses = (decoded - wanted[:, None, :]).square().sum(-1)
            best = losses.argmin(-1)
            row = torch.arange(len(batch), device=target.device)
            proposal = candidates[row, best]
            change = (decoded[row, best] - current[group, pos]).square().sum(-1)
            if not torch.isfinite(losses[row, best]).all() or not torch.isfinite(change).all():
                raise FloatingPointError("no finite GLVQ code candidate")
            proposals[batch] = proposal
            delta2[batch] = change

    # Only accept a prefix in descending target-error order within the
    # matrix-wide relative displacement budget, measured after the P update.
    norm2 = current.square().sum()
    accepted = delta2.double().cumsum(0) <= float(trust_ratio) ** 2 * norm2.double()
    changed = (proposals != module.codes.flatten(0, 1)[selected]).any(-1) & accepted
    module.codes.flatten(0, 1)[selected[changed]] = proposals[changed]
    module.pv_last_stats.update(changed=int(changed.sum()),
                                relative_change=float((delta2[changed].sum() / norm2.clamp_min(1e-30)).sqrt()))
    return module.codes
