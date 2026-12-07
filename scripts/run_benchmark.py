"""Step 1: generate images for every prompt x pipeline (resumable).

Pipelines (same seed per prompt across pipelines):
  baseline     original prompt, Euler (28 steps)
  enhanced     enhanced prompt, Euler
  enhanced_real enhanced prompt, ReAL

Phase A encodes all prompts on the CPU and caches the embeddings; phase B frees
the text encoders and runs the transformer on the GPU. Rows already present in
results.csv are skipped, so the script can be stopped and restarted.

Usage:
    python scripts/run_benchmark.py                 # full run
    python scripts/run_benchmark.py --limit 3 --out outputs/pilot
"""

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt_enhance import enhance_prompt  # noqa: E402
from real_sampler import ReALConfig  # noqa: E402
from sd3_backend import PromptEmbeds, PromptEncoder, SD3Generator  # noqa: E402

PIPELINES = [("baseline", False, False), ("enhanced", True, False), ("enhanced_real", True, True)]
FIELDS = ["id", "category", "specificity", "pipeline", "prompt_used", "enhancer_changed",
          "seed", "nfe", "denoise_s", "latency_s", "steps_taken", "image"]


def encode_all(texts: list[str], cache_path: Path) -> dict[str, PromptEmbeds]:
    cache = torch.load(cache_path) if cache_path.exists() else {}
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if todo:
        start = time.perf_counter()
        encoder = PromptEncoder()
        for n, text in enumerate(todo, 1):
            e = encoder(text)
            cache[text] = (e.prompt, e.negative, e.pooled, e.negative_pooled)
            if n % 20 == 0 or n == len(todo):
                torch.save(cache, cache_path)
                print(f"  encoded {n}/{len(todo)} ({time.perf_counter() - start:.0f}s)", flush=True)
        del encoder
        gc.collect()
    return {t: PromptEmbeds(*cache[t]) for t in texts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.csv")
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=1000, help="seed for prompt i is seed + i")
    ap.add_argument("--max-span", type=int, default=6)
    ap.add_argument("--q-loc", type=float, default=0.70)
    ap.add_argument("--q-seg", type=float, default=0.90)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    prompts = pd.read_csv(args.prompts)
    if args.limit:
        prompts = prompts.head(args.limit)
    prompts["enhanced"] = prompts.prompt.map(enhance_prompt)
    (out / "config.txt").write_text("\n".join(f"{k}={v}" for k, v in vars(args).items()) + "\n")

    t0 = time.perf_counter()
    print(f"Phase A: encoding prompts on CPU")
    embeds = encode_all(list(prompts.prompt) + list(prompts.enhanced), out / "embeds.pt")
    t_encode = time.perf_counter() - t0

    results_path = out / "results.csv"
    done = set()
    if results_path.exists():
        prev = pd.read_csv(results_path)
        done = set(zip(prev.id, prev.pipeline))

    print("Phase B: generating on GPU")
    gen = SD3Generator()
    gen.warmup()
    real = ReALConfig(args.max_span, args.q_loc, args.q_seg)
    t1 = time.perf_counter()
    n_done = 0
    total = len(prompts) * len(PIPELINES)
    with open(results_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if not done:
            writer.writeheader()
        for row in prompts.itertuples():
            seed = args.seed + row.id
            for name, use_enh, use_real in PIPELINES:
                if (row.id, name) in done:
                    continue
                text = row.enhanced if use_enh else row.prompt
                g = gen.generate(embeds[text], seed, args.size, args.steps, args.guidance,
                                 real=real if use_real else None)
                image = f"images/{row.id:03d}_{name}.png"
                g.image.save(out / image)
                writer.writerow(dict(
                    id=row.id, category=row.category, specificity=row.specificity,
                    pipeline=name, prompt_used=text, enhancer_changed=row.enhanced != row.prompt,
                    seed=seed, nfe=g.nfe, denoise_s=round(g.denoise_s, 4),
                    latency_s=round(g.latency_s, 4),
                    steps_taken=" ".join(str(k) for _, k, *_ in g.trace), image=image))
                fh.flush()
                n_done += 1
            elapsed = time.perf_counter() - t1
            remaining = total - len(done) - n_done
            if n_done:
                print(f"  prompt {row.id}: {n_done} images in {elapsed / 60:.1f} min, "
                      f"~{elapsed / n_done * remaining / 60:.0f} min left", flush=True)

    print(f"done: encode {t_encode / 60:.1f} min, generate {(time.perf_counter() - t1) / 60:.1f} min")


if __name__ == "__main__":
    main()
