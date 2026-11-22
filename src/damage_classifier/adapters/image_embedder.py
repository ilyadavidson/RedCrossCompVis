import io
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel


class ImageEmbedder:
    """Turns photos into embeddings with a frozen foundation model from Hugging Face.

    Works with DINOv2, SigLIP 2 and CLIP. The model is never trained; it only describes each
    photo as a vector of numbers. Our own classifier is trained on top of those vectors.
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
            if "dinov2" in self.name:
                outputs = self.model(**inputs)
            else:
                # CLIP and SigLIP have a text half and an image half; we only need the image half.
                outputs = self.model.get_image_features(**inputs)

        # pooler_output is the model's summary of the whole image.
        return outputs.pooler_output.cpu().numpy()

    @staticmethod
    def _open(image_bytes: bytes) -> Image.Image:
        image = Image.open(io.BytesIO(image_bytes))
        # Phone photos often store their rotation in EXIF instead of in the pixels.
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
