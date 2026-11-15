"""A három módszer közös felülete és segédfüggvényei."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..common import IMAGE_SIZE


class AnomalyDetector(ABC):
    """Minden módszer csak hibátlan képekből tanul (fit), és képenként egy anomália-pontszámot,
    valamint egy pixelszintű anomália-térképet ad (predict)."""

    name: str = "base"

    def __init__(self, **params: Any) -> None:
        self.params = {**self.default_params(), **params}

    @staticmethod
    def default_params() -> dict[str, Any]:
        return {}

    @abstractmethod
    def fit(self, train_images: torch.Tensor) -> None:
        """train_images: uint8 (N, 3, H, W), csak hibátlan képek."""

    @abstractmethod
    def anomaly_maps(self, images: torch.Tensor) -> torch.Tensor:
        """Nyers anomália-térképek, float (N, h, w), tetszőleges felbontásban."""

    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(képpontszámok (N,), térképek (N, IMAGE_SIZE, IMAGE_SIZE)).

        A képpontszám a simított térkép maximuma: egy kép annyira gyanús, amennyire a leggyanúsabb pontja.
        """
        maps = self.anomaly_maps(images)
        maps = resize_maps(maps, IMAGE_SIZE)
        maps = gaussian_blur(maps, float(self.params.get("sigma", 4.0)))
        scores = maps.flatten(1).max(dim=1).values
        return scores.cpu().numpy(), maps.cpu().numpy().astype(np.float32)


def resize_maps(maps: torch.Tensor, size: int) -> torch.Tensor:
    if maps.shape[-1] == size and maps.shape[-2] == size:
        return maps
    return F.interpolate(maps.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False).squeeze(1)


def gaussian_kernel(sigma: float, device: torch.device | str = "cpu") -> torch.Tensor:
    radius = max(1, int(round(4 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Szeparábilis Gauss-simítás (N, H, W) térképekre; sigma <= 0 esetén nem csinál semmit."""
    if sigma <= 0:
        return maps
    k = gaussian_kernel(sigma, maps.device)
    pad = len(k) // 2
    x = maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), k.view(1, 1, -1, 1))
    return x.squeeze(1)


def batched(n: int, batch_size: int) -> list[slice]:
    return [slice(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
