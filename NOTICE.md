# GLVQ licensing and attribution

This is the official public reimplementation of GLVQ. The
original implementation used an internal company framework; this distribution
redevelops the method using the public engineering base identified below.
The core learnable lattice is included. Bit allocation and PV-Tuning are not
included in this release.

## GLVQ

The [NTUitive Dual License Agreement](LICENSE) applies to GLVQ-specific code,
modifications and documentation in this distribution. It excludes the original
AQLM code and other third-party material. Rights granted under earlier
licenses remain in effect, including those for the
[previous Apache-2.0 revision](https://github.com/xzhang9308/GLVQ/tree/0537f5ad03d7d378d4a7a1586945ada974145046).

Local additions and modifications include the GLVQ lattice implementation,
Hadamard transforms, companding, activation-aware fitting, fixed-code block
and end-to-end fine-tuning, checkpoint handling, data preparation and evaluation.
The distribution adds a portable fixed-recipe launcher and documentation.
The release retains the AQLM-derived calibration, data and distributed-training
infrastructure. The exported interface supports the fixed GLVQ E8P/full recipe.

## AQLM and third-party material

This distribution derives from [AQLM at commit `e79a896`](https://github.com/Vahe1994/AQLM/tree/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2).
The original AQLM code remains licensed under the [Apache License, Version 2.0](LICENSE-APACHE-2.0).
In files marked as modified for GLVQ, the NTUitive terms apply only to the
GLVQ contributions. Other third-party material retains its own license terms.

No model weights or datasets are distributed. Their respective licenses apply
when obtained separately.
