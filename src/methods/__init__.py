"""A három összehasonlított módszer."""

from .autoencoder import AutoencoderDetector
from .base import AnomalyDetector
from .patchcore import PatchCoreDetector
from .pca import PCADetector

METHODS: dict[str, type[AnomalyDetector]] = {
    "pca": PCADetector,
    "autoencoder": AutoencoderDetector,
    "patchcore": PatchCoreDetector,
}

METHOD_LABELS = {
    "pca": "PCA-rekonstrukció (hagyományos)",
    "autoencoder": "Konvolúciós autoenkóder",
    "patchcore": "PatchCore (transzfer tanulás)",
}


def build(method: str, **params) -> AnomalyDetector:
    if method not in METHODS:
        raise ValueError(f"ismeretlen módszer: {method}; választható: {', '.join(METHODS)}")
    return METHODS[method](**params)
