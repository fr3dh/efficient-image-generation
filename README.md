# Accurate and Efficient Image Generation

CS6140 Final Project — Improving text-to-image alignment through prompt enhancement and accelerating image generation through training-free sampling.

## Overview

- **Backbone:** Stable Diffusion 3.5 Medium
- **Prompt Enhancement:** Rule-based prompt enhancement (planned)
- **Sampling:** Flow Matching Euler (baseline), ReAL (planned)
- **Evaluation:** CLIP similarity, inference latency, and number of function evaluations (NFE)

## Setup

### 1. Create a virtual environment

Python 3.13 is currently used for development.

```bash
python3 -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download pretrained weights

Accept the model license on [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium).

```bash
hf auth login
python download_model.py
```

Model weights are stored locally in `models/sd3.5-medium/` and excluded from version control.

### 4. Generate an image

```bash
python generate.py
```

Generated images are saved in `outputs/`.

CUDA-enabled PyTorch is required for NVIDIA GPU inference. Additional memory optimization may be necessary depending on the hardware.

## Project Structure

```text
efficient-image-generation/
├── models/
├── outputs/
├── download_model.py
├── generate.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Development Progress

- [x] Repository and environment setup
- [x] Pretrained SD 3.5 Medium model download
- [x] Baseline pipeline implementation
- [x] Pretrained model loading verification
- [ ] Baseline GPU inference verification
- [ ] Baseline performance benchmarking
- [ ] Prompt enhancement
- [ ] ReAL sampler implementation
- [ ] Comparative evaluation
- [ ] Streamlit interface

**Current limitation:** Model loading has been verified on macOS, but full-pipeline MPS inference encounters an out-of-memory error. CUDA inference is pending verification.

## References

- [Stable Diffusion 3.5](https://github.com/Stability-AI/sd3.5)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead](https://arxiv.org/abs/2609.33202)