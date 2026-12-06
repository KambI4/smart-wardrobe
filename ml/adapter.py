"""Image projection trained in experiments/comparison-001, applied to cached CLIP features."""
from pathlib import Path

import numpy as np

from ml.encoders import MODEL_ID, REVISION
from ml.training import ProjectionTrainer


class ImageAdapter:
    """normalize(W x) on L2-normalised CLIP image features, exactly as in scripts/compare.py."""
    def __init__(self, path: Path):
        model, metadata = ProjectionTrainer.load(path)
        if (metadata.get("model_id"), metadata.get("revision")) != (MODEL_ID, REVISION):
            raise ValueError("Проекции обучены для другой версии CLIP")
        self.weight = model.image.weight.detach().numpy().T.copy()
        self.metadata = metadata

    def __call__(self, features: np.ndarray) -> np.ndarray:
        projected = features @ self.weight
        return projected / np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-12)
