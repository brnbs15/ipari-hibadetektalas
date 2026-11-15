"""Hagyományos módszer: PCA-rekonstrukció.

A hibátlan képekből (lekicsinyítve, sorvektorrá lapítva) főkomponens-analízissel egy alacsony dimenziós
alteret tanulunk. Egy új képet levetítünk erre az altérre és visszaállítjuk; ahol a visszaállítás nagyon
eltér az eredetitől, ott valószínűleg hiba van. Ez a lineáris "autoenkóder", az összehasonlítás alapja.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from ..common import SEED
from ..data import to_float
from .base import AnomalyDetector


class PCADetector(AnomalyDetector):
    name = "pca"

    @staticmethod
    def default_params() -> dict[str, Any]:
        return {
            "size": 64,          # erre a felbontásra kicsinyítünk (64x64x3 = 12288 dimenzió)
            "n_components": 0.95,  # egész szám: komponensek száma; tört: megtartott variancia aránya
            "grayscale": False,
            "sigma": 4.0,
        }

    def _vectorize(self, images: torch.Tensor) -> np.ndarray:
        x = to_float(images)
        if self.params["grayscale"]:
            x = x.mean(dim=1, keepdim=True)
        s = int(self.params["size"])
        x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False, antialias=True)
        return x.flatten(1).numpy()

    def fit(self, train_images: torch.Tensor) -> None:
        x = self._vectorize(train_images)
        n = self.params["n_components"]
        if isinstance(n, (int, np.integer)) or (isinstance(n, float) and n >= 1):
            n = int(min(n, x.shape[0] - 1, x.shape[1]))
        self.pca = PCA(n_components=n, svd_solver="full", random_state=SEED).fit(x)
        self.n_components_ = int(self.pca.n_components_)

    def anomaly_maps(self, images: torch.Tensor) -> torch.Tensor:
        x = self._vectorize(images)
        recon = self.pca.inverse_transform(self.pca.transform(x))
        c = 1 if self.params["grayscale"] else 3
        s = int(self.params["size"])
        err = ((x - recon) ** 2).reshape(len(x), c, s, s).mean(axis=1)
        return torch.from_numpy(err.astype(np.float32))
