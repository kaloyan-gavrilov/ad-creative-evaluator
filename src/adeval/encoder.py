"""Frozen SigLIP 2 image encoder. It is never trained here, only used to describe images.

Needs the optional packages: uv sync --extra encoder
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from transformers import Siglip2ImageProcessorPil, Siglip2VisionModel

MODEL = "google/siglip2-base-patch16-naflex"
# The last commit that changed the weights or settings. Pinned so that vectors stay comparable.
REVISION = "c7a07b6c45c89d1de0389043ce7ef863a146070f"
# NaFlex keeps the shape of the ad instead of squashing it to a square. 1024 patches of 16 px
# are 512 x 512 px for a square ad. The default of 256 would shrink it to 256 x 256 px.
MAX_PATCHES = 1024


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Encoder:
    def __init__(self, model: Any, name: str, max_patches: int, device: str = "cpu") -> None:
        self.name = name
        self._model = model.to(device).eval()
        self._device = device
        self._processor = Siglip2ImageProcessorPil(max_num_patches=max_patches)

    @classmethod
    def load(cls, device: str | None = None) -> "Encoder":
        """The encoder used in this project. Downloads the weights on first use."""
        model = Siglip2VisionModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
        name = f"{MODEL}@{REVISION[:7]}/{MAX_PATCHES}"
        return cls(model, name, MAX_PATCHES, device or best_device())

    def encode(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        """One row of length 1 per image, so a dot product of two rows is their cosine."""
        inputs = self._processor(images=list(images), return_tensors="pt").to(self._device)
        with torch.inference_mode():
            vectors = self._model(**inputs).pooler_output
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
        result: NDArray[np.float32] = vectors.cpu().numpy()
        return result
