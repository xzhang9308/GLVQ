# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Export a fixed-code E2E or code-updating PV state into a GLVQ checkpoint."""

import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from src.glvq import GLVQWeight
from src.modelutils import get_model, save_quantized_model


@torch.no_grad()
def save_pv_state(path, model, optimizer):
    """Consolidate the quantizers and the remaining FSDP state on rank zero.

    All ranks call this with the same destination on shared storage. The dense
    student copies and the optimizer's shadow buffers never enter the export.
    """
    from src.pv_utils import gather_pv_non_quantized_state

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank()
    local = {
        name: {k: v.cpu() for k, v in weight.state_dict().items()}
        for name, weight in optimizer.iterate_local_quantized_weights()
    }

    def shard(owner):
        return path.with_name(f"{path.name}.rank{owner}.tmp")

    if rank:
        torch.save(local, shard(rank))
        del local
    state = gather_pv_non_quantized_state(model, model.pv_non_quantized_state_spec)
    if rank == 0:
        expected = set(optimizer.ordered_quantized_weight_names)
        if not expected:
            raise ValueError("No GLVQ weights in the PV optimizer")
        for owner in range(dist.get_world_size()):
            entries = local if owner == 0 else torch.load(shard(owner), map_location="cpu", weights_only=True)
            for name, tensors in entries.items():
                if name not in expected or not name.endswith(".weight") or "codes" not in tensors:
                    raise ValueError(f"Unexpected or incomplete PV entry: {name}")
                expected.remove(name)
                prefix = name.removesuffix(".weight") + ".quantized_weight."
                state.update({prefix + k: v for k, v in tensors.items()})
            if owner:
                shard(owner).unlink()
        if expected:
            raise ValueError(f"Missing PV entries: {sorted(expected)}")
        pending = path.with_name(path.name + ".tmp")
        torch.save(state, pending)
        pending.replace(path)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--quantized_model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--p_finetuned_state_dict", help="Fixed-code E2E state")
    source.add_argument("--pv_finetuned_state_dict", help="PV state including updated discrete codes")
    parser.add_argument("--load_dtype", choices=["float32", "float16", "bfloat16"],
                        help="Base model precision (default float32 for PV, bfloat16 for E2E)")
    parser.add_argument("--save", required=True)
    args = parser.parse_args()
    pv = args.pv_finetuned_state_dict is not None
    dtype = args.load_dtype or ("float32" if pv else "bfloat16")
    model = get_model(args.base_model, args.quantized_model, dtype=getattr(torch, dtype))
    if not any(isinstance(module, GLVQWeight) for module in model.modules()):
        raise ValueError("Expected a GLVQ checkpoint")
    state = torch.load(args.pv_finetuned_state_dict or args.p_finetuned_state_dict,
                       map_location="cpu", weights_only=True)
    # Pickled PTQ layers may have lower precision than the master PV weights.
    if pv:
        model.float()
    status = model.load_state_dict(state, strict=pv)
    if status.unexpected_keys or any(not name.endswith("codes") for name in status.missing_keys):
        raise ValueError(f"Incompatible fine-tuning state: {status}")
    save_quantized_model(model, args.save)


if __name__ == "__main__":
    main()
