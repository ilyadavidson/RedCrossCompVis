import io
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel


class Dinov2Embedder:
    """Turns photos into embeddings with a frozen DINOv2 model.

    The model is never trained; it only describes each photo as a vector of numbers
    (768 for dinov2-base). Our own classifier is trained on top of those vectors.
    """

    def __init__(self, model_name: str = "facebook/dinov2-base"):
        self.name = model_name
        # Use the Mac's GPU (Apple Silicon) when available; otherwise the CPU.
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def embed(self, images: Sequence[bytes]) -> np.ndarray:
        pil_images = [self._open(image) for image in images]
        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # pooler_output is DINOv2's summary of the whole image (the normalised CLS token).
        return outputs.pooler_output.cpu().numpy()

    @staticmethod
    def _open(image_bytes: bytes) -> Image.Image:
        image = Image.open(io.BytesIO(image_bytes))
        # Phone photos often store their rotation in EXIF instead of in the pixels.
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
