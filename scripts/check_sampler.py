"""Part 1 sanity check: custom Euler loop == diffusers, then Euler vs ReAL."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_sampler import ReALConfig  # noqa: E402
from sd3_backend import PromptEncoder, SD3Generator  # noqa: E402

PROMPTS = [
    "A red mug to the left of a blue notebook.",
    "A cat sitting on top of a wooden chair next to a window.",
    "Three green apples on a white plate.",
]
SIZE, STEPS, CFG, SEED = 1024, 28, 4.5, 42
OUT = Path("outputs/check_sampler")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    encoder = PromptEncoder()
    embeds = {p: encoder(p) for p in PROMPTS}
    print(f"encoded {len(PROMPTS)} prompts on CPU in {time.perf_counter() - t:.1f}s")
    del encoder

    gen = SD3Generator()

    # (a) Custom Euler loop vs. the stock diffusers pipeline (same embeddings, same seed).
    e = embeds[PROMPTS[0]].to("cuda")
    with torch.inference_mode():
        ref = gen.pipe(prompt_embeds=e.prompt, negative_prompt_embeds=e.negative,
                       pooled_prompt_embeds=e.pooled, negative_pooled_prompt_embeds=e.negative_pooled,
                       height=SIZE, width=SIZE, num_inference_steps=STEPS, guidance_scale=CFG,
                       generator=torch.Generator("cpu").manual_seed(SEED), output_type="pil").images[0]
    ours = gen.generate(embeds[PROMPTS[0]], SEED, SIZE, STEPS, CFG)
    diff = (torch.tensor(list(ref.getdata()), dtype=torch.float)
            - torch.tensor(list(ours.image.getdata()), dtype=torch.float)).abs().mean().item()
    print(f"[a] diffusers vs custom Euler: mean abs pixel diff = {diff:.3f} / 255")

    # Warm-up done above; (b) Euler vs ReAL settings.
    configs = {"euler": None,
               "real_q0.9": ReALConfig(6, 0.70, 0.90),
               "real_q1.25": ReALConfig(6, 0.70, 1.25),
               "real_q1.65": ReALConfig(6, 0.70, 1.65)}
    for idx, p in enumerate(PROMPTS):
        print(f"\n[b] {p}")
        for name, cfg in configs.items():
            g = gen.generate(embeds[p], SEED, SIZE, STEPS, CFG, real=cfg)
            g.image.save(OUT / f"p{idx}_{name}.png")
            spans = "".join(str(k) if kind == "segment" else "." for _, k, kind, *_ in g.trace)
            print(f"  {name:11s} NFE={g.nfe:2d}  denoise={g.denoise_s:5.2f}s  "
                  f"total={g.latency_s:5.2f}s  steps[{spans}]")
            if cfg is not None and name == "real_q0.9":
                print("    r_loc:", " ".join(f"{e[0]}:{e[3]:.3f}" for e in g.trace if len(e) > 3))
    print(f"\npeak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
