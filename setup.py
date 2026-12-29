# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Build just the GLVQ D8 operators against the active PyTorch installation."""

from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


if not torch.version.cuda:
    raise RuntimeError("Building the D8 operators requires a CUDA-enabled PyTorch installation")

cuda_major = torch.version.cuda.split(".")[0]
include = Path(torch.__file__).resolve().parents[1] / "nvidia" / f"cu{cuda_major}" / "include"
setup(
    name="glvq-d8-cuda",
    version=Path("VERSION").read_text().strip(),
    packages=[],
    py_modules=[],
    ext_modules=[
        CUDAExtension(
            name="_glvq_d8_cuda",
            sources=["kernel/d8_ops.cu", "kernel/d8_gemv.cu"],
            include_dirs=[str(include)] if include.is_dir() else [],
            extra_compile_args={"nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
