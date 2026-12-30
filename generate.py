# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Greedy generation from a packed model or a trusted GLVQ D8 layer export."""

import argparse
from transformers import AutoTokenizer

from kernel import GLVQForCausalLM, resolve_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Uniform repo ID, model directory, or local base model with --checkpoint")
    parser.add_argument("--checkpoint", help="Convert this trusted GLVQ layer export in memory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-graph", action="store_true", help="Run the same CUDA operators eagerly")
    parser.add_argument("--revision", help="Hub model revision")
    parser.add_argument("--local-files-only", action="store_true", help="Use only local files or cached snapshots")
    args = parser.parse_args()
    if args.checkpoint is None:
        args.model = resolve_model(args.model, revision=args.revision, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    if args.checkpoint is None:
        model = GLVQForCausalLM.from_pretrained(args.model)
    else:
        model = GLVQForCausalLM.from_quantized(args.model, args.checkpoint)
    result = model.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        use_cuda_graph=not args.no_graph,
    )
    print(tokenizer.decode(result[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
