"""Step 2: score generated images.

- CLIPScore (alignment): 100 * max(cos(CLIP_img, CLIP_text), 0) with OpenAI CLIP
  ViT-L/14, always against the ORIGINAL user prompt (as in the proposal).
- LPIPS / PSNR (sampler fidelity): ReAL image vs. the Euler image for the same
  enhanced prompt and seed. Lower LPIPS = ReAL stays closer to the 28-step result.

Usage:
    python scripts/score_benchmark.py --out outputs/benchmark
"""

import argparse
import sys
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import ClipScorer  # noqa: E402


def to_tensor(img: Image.Image, device) -> torch.Tensor:
    a = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1)
    return a.permute(2, 0, 1)[None].to(device)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--prompts", default="data/prompts.csv")
    args = ap.parse_args()
    out = Path(args.out)
    device = "cuda"

    results = pd.read_csv(out / "results.csv")
    original = pd.read_csv(args.prompts).set_index("id").prompt

    clip = ClipScorer(device)
    results["clip_score"] = [clip(Image.open(out / row.image), original[row.id])
                             for row in results.itertuples()]
    del clip

    loss = lpips.LPIPS(net="alex", verbose=False).to(device)
    fidelity = []
    for pid, group in results.groupby("id"):
        by = group.set_index("pipeline").image
        if not {"enhanced", "enhanced_real"} <= set(by.index):
            continue
        a = to_tensor(Image.open(out / by["enhanced"]), device)
        b = to_tensor(Image.open(out / by["enhanced_real"]), device)
        mse = ((a - b) / 2).pow(2).mean().item()
        fidelity.append(dict(id=pid, pipeline="enhanced_real",
                             lpips_vs_euler=loss(a, b).item(),
                             psnr_vs_euler=10 * np.log10(1 / max(mse, 1e-10))))
    results = results.merge(pd.DataFrame(fidelity), on=["id", "pipeline"], how="left")
    results.to_csv(out / "scores.csv", index=False)
    print(results.groupby("pipeline")[["clip_score", "lpips_vs_euler", "psnr_vs_euler"]].mean())


if __name__ == "__main__":
    main()
