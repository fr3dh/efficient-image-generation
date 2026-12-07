"""Alignment metric shared by the benchmark and the Streamlit app.

CLIPScore = 100 * max(cos(CLIP_image, CLIP_text), 0) using OpenAI CLIP ViT-L/14.
The project always scores against the ORIGINAL user prompt.
"""

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_ID = "openai/clip-vit-large-patch14"


class ClipScorer:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_ID)

    @torch.inference_mode()
    def __call__(self, image: Image.Image, text: str) -> float:
        inputs = self.processor(text=[text], images=image, return_tensors="pt",
                                padding=True, truncation=True).to(self.device)
        out = self.model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                         pixel_values=inputs.pixel_values.half())
        cos = torch.nn.functional.cosine_similarity(out.image_embeds.float(), out.text_embeds.float())
        return 100 * max(cos.item(), 0.0)
