from pathlib import Path
from typing import Protocol
import numpy as np
from PIL import Image

MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


class Encoder(Protocol):
    def images(self, images: list[Image.Image]) -> np.ndarray: ...
    def texts(self, texts: list[str]) -> np.ndarray: ...


class ClipEncoder:
    """Frozen English CLIP. Loading is local-only; HTTP requests never download weights."""
    def __init__(self, directory: Path, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(str(directory), local_files_only=True, use_fast=False)
        self.model = CLIPModel.from_pretrained(str(directory), local_files_only=True).to(self.device).eval()
        self.model.requires_grad_(False)

    def images(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            result = self.model.get_image_features(**inputs)
            result = self.torch.nn.functional.normalize(result, dim=-1)
        return result.float().cpu().numpy()

    def texts(self, texts):
        inputs = self.processor(text=texts, padding=True, truncation=True, max_length=77,
                                return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            result = self.model.get_text_features(**inputs)
            result = self.torch.nn.functional.normalize(result, dim=-1)
        return result.float().cpu().numpy()


class ColorHistogramEncoder:
    """Non-neural image baseline. Has no text modality or access to product labels."""
    def images(self, images):
        vectors = []
        for image in images:
            pixels = np.asarray(image.convert("HSV").resize((96, 96)))
            vector = np.concatenate([np.histogram(pixels[:, :, c], bins=16, range=(0, 256))[0]
                                     for c in range(3)]).astype(np.float32)
            vectors.append(vector / max(np.linalg.norm(vector), 1e-8))
        return np.stack(vectors)

    def texts(self, texts):
        raise ValueError("Цветовая гистограмма поддерживает только поиск по фотографии")
