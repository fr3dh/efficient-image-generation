import torch
import time
from pathlib import Path
from diffusers import StableDiffusion3Pipeline

MODEL_PATH = "models/sd3.5-medium"


def main():
    # Detect available hardware
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    print(f"Using device: {device}")
    print(f"Using dtype: {dtype}")

    pipe = StableDiffusion3Pipeline.from_pretrained(
        MODEL_PATH,
        dtype=dtype,
        local_files_only=True,
    )

    pipe = pipe.to(device)

    prompt = "A red cube to the left of a blue sphere"
    generator = torch.Generator("cpu").manual_seed(42)

    start = time.perf_counter()

    image = pipe(
        prompt=prompt,
        height=512,
        width=512,
        num_inference_steps=20,
        guidance_scale=4.5,
        generator=generator,
    ).images[0]

    latency = time.perf_counter() - start

    Path("outputs").mkdir(exist_ok=True)
    image.save("outputs/baseline.png")

    print(f"Scheduler: {type(pipe.scheduler).__name__}")
    print(f"Inference time: {latency:.2f}s")
    print("Image saved to outputs/baseline.png")


if __name__ == "__main__":
    main()
