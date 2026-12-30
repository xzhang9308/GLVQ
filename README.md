<!--
Copyright (c) NTUITIVE. All rights reserved.
Licensed under the NTUitive Dual License Agreement.
Non-Commercial Use Only.
See LICENSE for details.
-->

<div align="center">

# GLVQ

### Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression

**Xi Zhang · Xiaolin Wu · Jiamang Wang · Weisi Lin**<br>
**NeurIPS 2025**

[![Paper](https://img.shields.io/badge/NeurIPS_2025-Paper-8c1b13?style=flat-square)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a0183ad2088503d707669e1d222bc8c4-Abstract-Conference.html)
[![arXiv](https://img.shields.io/badge/arXiv-2510.20984-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2510.20984)
[![PyTorch](https://img.shields.io/badge/PyTorch-Implementation-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NTUitive Non-Commercial License](https://img.shields.io/badge/License-NTUitive_Non--Commercial-blue?style=flat-square)](LICENSE)

Official PyTorch reimplementation of **GLVQ**, a learnable lattice vector
quantization method for low-bit large language model compression.

[Installation](#installation) · [CPU demo](#try-the-learnable-lattice) · [Training](#release-recipe) · [Training exports](#load-the-final-model) · [CUDA](#cuda-inference) · [Uniform-bit model](#uniform-bit-model) · [License](#source-and-license) · [Citation](#citation)

</div>

---

## About this release

The original GLVQ implementation used an internal company framework. This
official reimplementation redevelops the method on a publicly available
PyTorch/AQLM engineering base, without that internal dependency.

## Updates

- **2026.12.30** — Released GLVQ Llama 2 7B Uniform 2-bit quantized weights on [Hugging Face](https://huggingface.co/xzhang818/GLVQ-Llama-2-7B-2bit-Uniform-PV-1epoch).
- **2026.12.29** — Added CUDA kernels for GLVQ inference
- **2026.12.22** — Added [PV-Tuning](https://arxiv.org/abs/2405.14852). **PTQ → PV-Tuning** is now the default.
- **2026.12.22** — Updated the [GLVQ license](LICENSE).
- **2026.11.10** — Released the official PyTorch implementation with uniform 2-bit PTQ and two-stage E2E.
- **2025.10.23–24** — Added the project overview, selected paper results and citation.

## Included components

| Component | Status |
| --- | --- |
| Learnable lattice with trainable full generator matrices | Included |
| d8 E8P representation with uniform 2-bit codes | Included |
| Two-sided block Hadamard and learnable group-wise companding | Included |
| Activation-aware fitting with GPTQ error feedback | Included |
| Block reconstruction and fixed-code end-to-end fine-tuning | Included |
| Data preparation, evaluation, resume, and layer-checkpoint export | Included |
| PV-Tuning | Included |
| [CUDA inference](#cuda-inference) | Included |
| Bit allocation / mixed-bit allocation | **Not included yet** |

[`GLVQWeight`](src/glvq.py) registers a trainable full 8×8 generator for each
input-column group, together with offsets, scales, and companding parameters.
[`fit_glvq_weight_xtx`](src/glvq.py) alternates code assignment and continuous
optimization against an activation-aware reconstruction objective. Decoding
applies the learned generators and inverse companding/rotations.

During block reconstruction and both end-to-end stages, discrete codes stay
frozen. **P-only** optimizes continuous quantizer parameters; **extended E2E**
also updates non-quantized model parameters. PV-Tuning updates both continuous
parameters and discrete codes.

## Installation

Run the following commands from the repository root on Linux with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Key dependencies in [`requirements.txt`](requirements.txt) include PyTorch
2.13.0 and Transformers 4.43.4. Install the PyTorch build appropriate for your
CUDA driver.

### CUDA operators

For CUDA generation, build and install the [operators](setup.py) once in
the same environment. Use a BF16-capable NVIDIA GPU (SM80+), CUDA-enabled
PyTorch, Triton, a matching CUDA toolkit (`nvcc`) and a C++ compiler.
Skip this step for the CPU demo or FP16 evaluation with `kernel.load_dense`.

```bash
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation --no-deps .
```

## Try the learnable lattice

From this directory, run a small CPU example using synthetic tensors. It fits
a lattice, checks generator gradients and parameter updates, and decodes a
weight matrix.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.demo_lattice
```

See [`src/glvq.py`](src/glvq.py) and [`scripts/demo_lattice.py`](scripts/demo_lattice.py).

## Release recipe

To quantize your own model, set `pipeline` in your [training config](#prepare-a-full-model-run).

| `pipeline` | Training path | Default PV learning rates (P / V) |
| --- | --- | --- |
| **`ptq-pv`** (default, recommended) | PTQ → PV-Tuning | `1e-4` / `1e-2` |
| `ptq-e2e` | PTQ → P-only → extended E2E | — |
| `ptq-e2e-pv` | PTQ → P-only → extended E2E → PV-Tuning | `1e-6` / `3e-3` |

[`recipe.json`](recipe.json) contains the base PTQ settings. Block reconstruction
runs for up to 8 epochs on the direct path and 2 on the E2E paths.

The [uniform-bit model](#uniform-bit-model) used `ptq-pv` with `pv_p_lr=1e-4` and
`pv_v_lr=6e-3`. Set `pv_steps=1280` to stop at the same update.

## Prepare a full model run

Copy [`config.example.json`](config.example.json) to `config.json` and replace
the placeholder paths. Relative paths resolve from the configuration file's
directory. The launcher supports 1, 2, 4, or 8 NVIDIA GPUs.

| Field | Meaning |
| --- | --- |
| `pipeline` | [Training path](#release-recipe), default `ptq-pv` |
| `profile` | Model profile defined in [`run.py`](run.py) |
| `model` | Local Hugging Face base model directory with weights, config, and native tokenizer |
| `output` | New output directory; reuse it to resume the same run |
| `redpajama` | RedPajama-Data-1T-Sample Arrow cache directory containing `*-train-*.arrow` |
| `c4` | C4 English validation Arrow file |
| `wiki` | WikiText-2 `wikitext-2-raw-v1` test Arrow file |
| `gpus` | Physical GPU indices; default `[0, 1, 2, 3]` |
| `accuracy` | Default `false`; enables HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge |
| `loss_tokens_per_chunk` | Optional KL memory control; default 1024 for Qwen, 256 otherwise |
| `pv_p_lr`, `pv_v_lr`, `pv_steps` | Optional PV learning rates and step limit |
| `ptq_checkpoint` | Existing PTQ layer directory for starting PV directly |
| `e2e_state` | For PV after an existing E2E run, supply `extended/checkpoint/final_model_state_dict.pt` and its matching `ptq_checkpoint` |

Obtain models and datasets separately under their own licenses. Model folders
can be prepared with Hugging Face `snapshot_download`; Arrow inputs come from
the corresponding datasets caches. Use each model's native tokenizer. Optional
accuracy evaluation uses the standard lm_eval/Hugging Face caches.
For the five zero-shot tasks, also install the evaluation dependencies.

```bash
python -m pip install -r requirements-eval.txt
```

Preparation freezes 1024 PTQ sequences including validation (seed 0), 2048 E2E
sequences when needed (seed 20260811), WikiText-2 test text, and 256 C4 windows. E2E sampling
excludes PTQ token spans using provenance metadata and retains native special
token IDs. PPL uses complete windows, BF16 decoded weights, and FP32 cross-entropy.

PV uses one pass over the packed RedPajama training shards by default,
with 1,048,576 tokens per update. Incomplete batches are dropped.

## Run and resume

```bash
# Print commands without outputs, model loading, or importing PyTorch.
python run.py config.json --dry-run

# Run training or resume an interrupted run.
python run.py config.json
```

The default pipeline runs PTQ, applies PV-Tuning and evaluates the exported
model on WikiText-2 and C4. Set `accuracy` to `true` for zero-shot evaluation.

Each E2E stage runs 1,280 updates and saves every 64 steps. PV saves every
128 steps. To request a save after the next PV update, run
`touch /path/to/output/pv/checkpoint.request`.

Stage handoffs and final evaluation use the
**fixed-budget final checkpoint**. The launcher saves
`best_model_state_dict.pt` for diagnostics only.

To resume, repeat the command with the same code, configuration, inputs and output directory.

Outputs include `status.json`, per-stage logs and completion records,
`*-ppl/results.json`, and `model/` with merged final quantized layer files.

At 1024×8192 tokens and hidden size 4096, three FP16 activation buffers
alone occupy roughly 192 GiB of host memory, before model/runtime overhead.
Evaluation materializes BF16 weights and full logits on the GPU.

## Load the final model

The training run saves per-layer checkpoints in `output/model/`. Load them
with the original base model and tokenizer. Only load pickle files you trust.
For the weights on Hugging Face, see [Uniform-bit model](#uniform-bit-model).

```python
import torch
from src.modelutils import get_model
from scripts.evaluate import materialize

model = get_model(
    "/path/to/base-model",
    "/path/to/output/model",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
).eval()
materialize(model, torch.device("cuda"), torch.bfloat16)
model.to(device="cuda", dtype=torch.bfloat16).eval()
# Load the tokenizer from /path/to/base-model.
```

The example materializes BF16 Linear layers for evaluation. Each 16-bit code
represents eight weights. With generators, FP32 scales and other metadata,
the quantized projections use roughly 2.25 bits per weight. Training
checkpoints may also contain initialization state and caches.

## CUDA inference

All four profiles support the two paths below for local training exports.
For the [uniform-bit model](#uniform-bit-model) on Hugging Face, skip conversion.

### Convert once and reuse

[Install the CUDA operators](#cuda-operators), then [convert a checkpoint](convert.py)
using the local base model and its matching D8 layer export
(`output/model` or `output/ptq/checkpoint`).
Choose a new output directory. It contains `glvq_d8.pt`, the model
configuration and tokenizer. Conversion runs in PyTorch and leaves the
export unchanged.

```bash
python convert.py --model /path/to/base-model --checkpoint /path/to/output/model \
    --output ./outputs/d8
```

[Generate](generate.py) using only the converted directory and the installed operators.

```bash
python generate.py --model ./outputs/d8 \
    --prompt "The capital of France is" --max-new-tokens 64
```

### Load a training export directly

Supply `--checkpoint` to [convert in memory](kernel/d8_linear.py) on each load.
This uses the installed operators when available. Otherwise it builds and
caches them on first use with the [CUDA toolchain](#cuda-operators).

```bash
python generate.py --model /path/to/base-model --checkpoint /path/to/output/model \
    --prompt "The capital of France is" --max-new-tokens 64
```

### Generation settings

All paths support one unpadded prompt, greedy decoding and up to 4096 tokens
including the prompt. CUDA Graph replay is enabled by default (`--no-graph`
for eager decoding). Triton may compile on first use. Prefill reconstructs
one projection at a time. [Single-token decoding](kernel/d8_gemv.cu) uses an
approximate group map and integer dot products with activation residuals,
so outputs can differ from BF16 evaluation.

Reuse a loaded model in Python with either interface.

```python
from transformers import AutoTokenizer
from kernel import GLVQForCausalLM

path = "./outputs/d8"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = GLVQForCausalLM.from_pretrained(path)
# For direct loading, use the base tokenizer and
# GLVQForCausalLM.from_quantized(base, checkpoint).
ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=64)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Uniform-bit model

[GLVQ-Llama-2-7B-2bit-Uniform-PV-1epoch](https://huggingface.co/xzhang818/GLVQ-Llama-2-7B-2bit-Uniform-PV-1epoch)
uses 2-bit codes for every attention and MLP projection and one INT4 log scale
per 128 weights. The quantized projections use 2.035 bits per weight including
metadata. Embeddings, the LM head and norms use FP16.

The `PV-1epoch` suffix denotes a one-epoch PV-Tuning budget. We selected step
1,280 of 1,307. See the [training settings](#release-recipe).

After [installing the CUDA operators](#cuda-operators), run [generate.py](generate.py)
directly with the Hugging Face ID. The download includes the weights, configs
and tokenizer. No base model or conversion step is required.

```bash
python generate.py --model xzhang818/GLVQ-Llama-2-7B-2bit-Uniform-PV-1epoch \
    --prompt "The capital of France is" --max-new-tokens 64
```

For offline use, pass the downloaded directory to `--model` or use
`--local-files-only` with a cached Hub snapshot. Use `--revision` to pin a snapshot.

In Python, load the model once and reuse it across requests.

```python
import kernel
from transformers import AutoTokenizer

repo = "xzhang818/GLVQ-Llama-2-7B-2bit-Uniform-PV-1epoch"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
model = kernel.GLVQForCausalLM.from_pretrained(repo)
ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
print(tokenizer.decode(model.generate(ids, max_new_tokens=64)[0], skip_special_tokens=True))
```

CUDA generation uses BF16. To load the full decoded weights in FP16 as a
standard Transformers model, use `kernel.load_dense(repo)`.

## Tests

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

The tests use synthetic data to cover PTQ, fixed-code E2E, PV-Tuning,
checkpoint recovery, export and evaluation. CUDA-only tests skip automatically
on CPU hosts. For the full-model test, set `GLVQ_BASE` to the local base
model and `GLVQ_EXPORT` to its D8 layer export. With the operators installed,
set `GLVQ_TEST_PACKED=1` to also compare the saved model with direct loading.
Set `GLVQ_UNIFORM` to the downloaded uniform-bit model directory to test loading it offline.

## Source and license

GLVQ-specific code, modifications and documentation are available under the
**[NTUitive Dual License Agreement](LICENSE) (Non-Commercial Use Only)**.
You may use, modify and redistribute them for non-commercial purposes, including
research and teaching, subject to the agreement. Commercial use requires a
separate license. Contact [NTUitive](https://www.ntuitive.sg/contact-us) for
commercial licensing.

The original [AQLM code](https://github.com/Vahe1994/AQLM/tree/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2)
remains under the [Apache License 2.0](LICENSE-APACHE-2.0). This change does
not revoke rights previously granted under Apache 2.0. See [NOTICE.md](NOTICE.md)
for attribution and details of the GLVQ modifications.

## Citation

If you find GLVQ useful in your research, please cite our paper:

```bibtex
@inproceedings{zhang2025learning,
  title={Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression},
  author={Zhang, Xi and Wu, Xiaolin and Wang, Jiamang and Lin, Weisi},
  booktitle={Advances in Neural Information Processing Systems},
  volume={38},
  pages={110672--110698},
  year={2025}
}
```
