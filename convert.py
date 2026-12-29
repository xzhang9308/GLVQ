# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Convert an exported GLVQ D8 checkpoint into a standalone inference directory."""

import argparse

from kernel.d8_inference import convert_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local base model and tokenizer")
    parser.add_argument("--checkpoint", required=True, help="Trusted GLVQ layer export directory")
    parser.add_argument("--output", required=True, help="New directory for the packed inference model")
    args = parser.parse_args()
    convert_checkpoint(args.model, args.checkpoint, args.output)
    print(f"Saved D8 inference model to {args.output}")


if __name__ == "__main__":
    main()
