import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch
from transformers import Siglip2VisionConfig, Siglip2VisionModel

from adeval.encoder import Encoder


@pytest.fixture
def encoder() -> Encoder:
    """The real architecture with tiny random weights, so nothing is downloaded."""
    torch.manual_seed(0)
    config = Siglip2VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_patches=16,
    )
    return Encoder(Siglip2VisionModel(config), "tiny", max_patches=64)


def noise(width: int, height: int, seed: int = 0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_vectors_have_length_one(encoder: Encoder) -> None:
    vectors = encoder.encode([noise(60, 60), noise(60, 107, 1)])
    assert vectors.shape == (2, 32)
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1], abs=1e-5)


def test_vector_does_not_depend_on_the_batch(encoder: Encoder) -> None:
    square, story = noise(60, 60), noise(60, 107, 1)
    together = encoder.encode([square, story])
    assert np.allclose(together[0], encoder.encode([square])[0], atol=1e-5)
    assert np.allclose(together[1], encoder.encode([story])[0], atol=1e-5)


def test_extreme_shapes(encoder: Encoder) -> None:
    vectors = encoder.encode([noise(1, 1), noise(600, 2), noise(2, 600)])
    assert np.isfinite(vectors).all()
