"""Generate one image with SD3.5 Medium using the Euler baseline or ReAL.

Examples:
    python generate.py
    python generate.py --sampler real --prompt "A cat on a chair" --q-seg 0.9
"""

import argparse
from pathlib import Path

from real_sampler import ReALConfig
from sd3_backend import PromptEncoder, SD3Generator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default="A red cube to the left of a blue sphere")
    ap.add_argument("--sampler", choices=["euler", "real"], default="euler")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--max-span", type=int, default=6, help="ReAL K")
    ap.add_argument("--q-loc", type=float, default=0.70)
    ap.add_argument("--q-seg", type=float, default=0.90)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    embeds = PromptEncoder()(args.prompt)
    gen = SD3Generator()
    gen.warmup()
    real = ReALConfig(args.max_span, args.q_loc, args.q_seg) if args.sampler == "real" else None
    g = gen.generate(embeds, args.seed, args.size, args.steps, args.guidance, real=real)

    out = Path(args.out or f"outputs/{args.sampler}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    g.image.save(out)
    print(f"Sampler: {args.sampler}  NFE: {g.nfe}  latency: {g.latency_s:.2f}s "
          f"(sampling {g.denoise_s:.2f}s)  saved: {out}")


if __name__ == "__main__":
    main()
