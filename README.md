# Accurate and Efficient Image Generation

CS6140 final project by Zhengqi Hou and Yangdong Yue.

The project improves text-to-image prompt following with a rule-based prompt enhancer and speeds up generation with ReAL, a training-free flow-matching sampler, on Stable Diffusion 3.5 Medium.

| Pipeline (120 prompts, 1024², 28 steps) | CLIPScore | Network calls (NFE) | Latency |
| :--- | :--- | :--- | :--- |
| SD3.5 Medium (baseline) | 28.40 ± 3.15 | 28.0 | 16.74 s |
| + prompt enhancer | 28.19 ± 2.91 | 28.0 | 16.67 s |
| + prompt enhancer + ReAL | 28.42 ± 3.08 | 8.6 | 5.34 s (3.14× faster) |

Latency was measured on an RTX 5070 (12 GB). The full summary is in [docs/benchmark/summary.md](docs/benchmark/summary.md).

## Components

- **Backbone:** [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) through Hugging Face Diffusers.
  - The three text encoders (2× CLIP and T5-XXL) run on the CPU. The transformer and VAE run on the GPU, so a 12 GB card is enough.
- **Prompt enhancer** ([prompt_enhance.py](prompt_enhance.py)) keeps the user prompt verbatim. It appends explicit sentences for spatial layout, object counts, color binding, and visual detail.
- **ReAL sampler** ([real_sampler.py](real_sampler.py)) is our implementation of Algorithm 1 from Yin et al., 2026 ([arXiv:2609.33202](https://arxiv.org/abs/2609.33202)).
  - One shared lookahead evaluation picks a step span of up to K scheduled steps, corrects the endpoint, and is reused as the next velocity.
  - The same file contains the reference Euler sampler.
- **Evaluation:**
  - CLIPScore (OpenAI CLIP ViT-L/14) against the *original* prompt.
  - Latency and number of function evaluations (NFE).
  - LPIPS and PSNR of ReAL images against matched-seed Euler images.
- **Demo:** a Streamlit app ([app.py](app.py)) that generates all three pipelines side by side and reports the metrics for each image.

## Setup

Tested on Windows 11 with Python 3.10, PyTorch 2.11 (CUDA 12.8), Diffusers 0.41, and Transformers 5.2.

### Hardware

- An NVIDIA GPU with at least 12 GB of memory (peak usage is about 7.2 GB at 1024×1024).
- About 32 GB of system RAM, because the text encoders run on the CPU.

### Steps

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# Install PyTorch with CUDA first (cu128 supports RTX 50-series GPUs)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Accept the model license on [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium), then download the weights (about 25 GB) into `models/sd3.5-medium/`:

```bash
hf auth login
python download_model.py
```

## Usage

### Streamlit demo

```bash
streamlit run app.py
```

- Type a prompt to see its enhanced version.
- Click **Generate** to run all three pipelines with the same seed.
- The first run loads the models, which takes about a minute.
- ReAL's thresholds (`K`, `q_loc`, `q_seg`) can be changed in the sidebar.

### Single image from the command line

```bash
python generate.py --prompt "A dog to the left of a cat." --sampler real --seed 42
```

### Benchmark (120 prompts × 3 pipelines)

```bash
python scripts/run_benchmark.py      # encoding + generation, about 1.5–2 h on an RTX 5070; resumable
python scripts/score_benchmark.py    # CLIPScore, LPIPS, PSNR -> scores.csv
python scripts/analyze_benchmark.py  # tables, Wilcoxon tests, plots -> summary.md, summary.png
```

- Use `--limit 5` for a quick trial run.
- Outputs, including every generated image, are written to `outputs/benchmark/`.
- The results reported above are copied to [docs/benchmark/](docs/benchmark/).

### Tests

```bash
pytest
```

The tests check the ReAL sampler on synthetic velocity fields: exact results on constant velocity, reduction to Euler under strict gates, NFE accounting (Eq. 6), and closeness to dense sampling on smooth fields. They also run the prompt enhancer over all 120 prompts.

## Project structure

```text
efficient-image-generation/
├── app.py                  # Streamlit demo (three pipelines side by side)
├── generate.py             # command-line generation (Euler or ReAL)
├── prompt_enhance.py       # rule-based prompt enhancer
├── real_sampler.py         # Euler and ReAL samplers (model-agnostic)
├── sd3_backend.py          # SD3.5 loading: CPU text encoders, GPU transformer/VAE
├── metrics.py              # CLIPScore
├── download_model.py       # downloads SD3.5 Medium weights
├── data/prompts.csv        # 120 evaluation prompts (category, specificity)
├── scripts/
│   ├── run_benchmark.py    # generate all prompts × pipelines
│   ├── score_benchmark.py  # CLIPScore, LPIPS, PSNR
│   ├── analyze_benchmark.py# summary tables, significance tests, plots
│   └── check_sampler.py    # checks our Euler loop against Diffusers
├── tests/                  # pytest unit tests
├── docs/benchmark/         # benchmark results (CSV, summary, plot)
└── requirements.txt
```

## Evaluation data

`data/prompts.csv` contains 120 prompts built for this project. They were drafted with an AI assistant from our category specification and reviewed by the authors.

| Category | Prompts | Example |
| :--- | :--- | :--- |
| Left/right placement | 40 | "A dog to the left of a cat." |
| Other spatial relations | 32 | "A goldfish swimming inside a round glass bowl." |
| Color/attribute binding | 24 | "A wooden table with a glass vase and a metal candle holder." |
| Counting | 24 | "Four colorful macarons on a white plate." |

Each prompt is labeled short, medium, or detailed. Prompt *i* uses seed 1000 + *i* in every pipeline.

## References

- P. Esser et al. Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. ICML, 2024. ([Stable Diffusion 3.5](https://github.com/Stability-AI/sd3.5))
- X. Yin, C. Xu, H. Zhou, S. Mao, W. Cai. ReAL: Accelerating Flow Matching through Segment Advancement with Shared Lookahead. [arXiv:2609.33202](https://arxiv.org/abs/2609.33202), 2026.
- A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
- J. Hessel et al. CLIPScore: A Reference-free Evaluation Metric for Image Captioning. EMNLP, 2021.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
