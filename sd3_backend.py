"""SD3.5 Medium backend with a custom denoising loop (Euler or ReAL).

Memory layout for a 12 GB GPU: text encoders (T5-XXL alone is ~9.5 GB in bf16)
stay on the CPU; the transformer and VAE live on the GPU. Prompt encoding is
identical for every pipeline, so it is excluded from latency measurements.
"""

import time
from dataclasses import dataclass

import torch
from diffusers import StableDiffusion3Pipeline

from real_sampler import ReALConfig, SampleResult, euler_sample, real_sample

MODEL_PATH = "models/sd3.5-medium"
NO_TEXT = dict(text_encoder=None, text_encoder_2=None, text_encoder_3=None,
               tokenizer=None, tokenizer_2=None, tokenizer_3=None)


@dataclass
class PromptEmbeds:
    prompt: torch.Tensor
    negative: torch.Tensor
    pooled: torch.Tensor
    negative_pooled: torch.Tensor

    def to(self, device):
        return PromptEmbeds(*(t.to(device) for t in
                              (self.prompt, self.negative, self.pooled, self.negative_pooled)))


@dataclass
class Generation:
    image: object           # PIL.Image
    nfe: int
    denoise_s: float        # sampler loop only
    latency_s: float        # sampler loop + VAE decode
    trace: list


class PromptEncoder:
    """Text encoders on the CPU (bf16)."""

    def __init__(self, model_path: str = MODEL_PATH, dtype=torch.bfloat16):
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path, transformer=None, vae=None, torch_dtype=dtype, local_files_only=True)

    @torch.inference_mode()
    def __call__(self, prompt: str) -> PromptEmbeds:
        pe, npe, pp, npp = self.pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, device="cpu",
            do_classifier_free_guidance=True, negative_prompt="")
        return PromptEmbeds(pe, npe, pp, npp)


class SD3Generator:
    """Transformer + VAE on the GPU; sampling with Euler or ReAL."""

    def __init__(self, model_path: str = MODEL_PATH, device="cuda", dtype=torch.bfloat16):
        self.device, self.dtype = device, dtype
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path, **NO_TEXT, torch_dtype=dtype, local_files_only=True).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def warmup(self) -> None:
        """One tiny run so CUDA kernel setup is not billed to the first timed generation."""
        cfg = self.pipe.transformer.config
        z = torch.zeros(1, 333, cfg.joint_attention_dim, dtype=self.dtype)
        p = torch.zeros(1, cfg.pooled_projection_dim, dtype=self.dtype)
        self.generate(PromptEmbeds(z, z, p, p), size=512, steps=2)

    def sigmas(self, steps: int) -> list[float]:
        sched = self.pipe.scheduler
        sched.set_timesteps(steps)
        return [float(s) for s in sched.sigmas]

    def initial_latents(self, seed: int, size: int) -> torch.Tensor:
        p = self.pipe
        return p.prepare_latents(
            1, p.transformer.config.in_channels, size, size, self.dtype, self.device,
            torch.Generator("cpu").manual_seed(seed))

    def velocity_fn(self, emb: PromptEmbeds, guidance: float):
        transformer = self.pipe.transformer
        cond = torch.cat([emb.negative, emb.prompt])
        pooled = torch.cat([emb.negative_pooled, emb.pooled])

        def f(x: torch.Tensor, sigma: float) -> torch.Tensor:
            # float32 timestep, as in diffusers (bf16 would round e.g. 993.6 -> 992)
            t = torch.full((2,), sigma * 1000.0, device=x.device, dtype=torch.float32)
            out = transformer(hidden_states=torch.cat([x, x]), timestep=t,
                              encoder_hidden_states=cond, pooled_projections=pooled,
                              return_dict=False)[0]
            uncond, text = out.chunk(2)
            return uncond + guidance * (text - uncond)
        return f

    def decode(self, latents: torch.Tensor):
        vae = self.pipe.vae
        latents = latents / vae.config.scaling_factor + vae.config.shift_factor
        image = vae.decode(latents, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(image, output_type="pil")[0]

    @torch.inference_mode()
    def generate(self, emb: PromptEmbeds, seed: int = 42, size: int = 1024, steps: int = 28,
                 guidance: float = 4.5, real: ReALConfig | None = None) -> Generation:
        emb = emb.to(self.device)
        x = self.initial_latents(seed, size)
        sigmas = self.sigmas(steps)
        f = self.velocity_fn(emb, guidance)

        torch.cuda.synchronize()
        start = time.perf_counter()
        result: SampleResult = (euler_sample(f, x, sigmas) if real is None
                                else real_sample(f, x, sigmas, real))
        torch.cuda.synchronize()
        denoise = time.perf_counter() - start
        image = self.decode(result.x)
        torch.cuda.synchronize()
        latency = time.perf_counter() - start
        return Generation(image, result.nfe, denoise, latency, result.trace)
