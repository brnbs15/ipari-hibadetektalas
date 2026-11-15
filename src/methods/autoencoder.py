"""Mélytanulásos módszer: konvolúciós autoenkóder (Bergmann et al., 2019 nyomán).

Az autoenkóder csak hibátlan képeken tanul meg tömöríteni és visszaállítani. A szűk keresztmetszet
(látens vektor) miatt elvileg csak azt tudja jól visszaadni, amit tanuláskor látott, a hibát nem;
a rekonstrukciós hiba térképe így kijelöli a hibás területet. A hiba mérhető pixelenkénti négyzetes
eltéréssel (MSE) vagy strukturális hasonlósággal (SSIM), és opcionálisan zajszűrő (denoising) változatban
is tanítható (a bemenethez zajt adunk, a célkép a tiszta kép).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import get_device
from ..data import to_float
from .base import AnomalyDetector, batched

BOTTLENECK_HW = 8  # a kódoló 8x8-as térbeli felbontásig csökkent, utána jön a teljesen összekötött szűk keresztmetszet


def _block(cin: int, cout: int, down: bool) -> nn.Sequential:
    conv: nn.Module = (nn.Conv2d(cin, cout, 4, 2, 1) if down else nn.ConvTranspose2d(cin, cout, 4, 2, 1))
    return nn.Sequential(
        conv, nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
    )


class ConvAutoencoder(nn.Module):
    def __init__(self, size: int = 128, base_channels: int = 32, latent_dim: int = 128, max_channels: int = 256):
        super().__init__()
        depth = int(math.log2(size // BOTTLENECK_HW))
        if BOTTLENECK_HW * 2**depth != size:
            raise ValueError(f"a képméretnek 8 * 2^k alakúnak kell lennie, nem {size}")
        chans = [min(base_channels * 2**i, max_channels) for i in range(depth)]

        enc, cin = [], 3
        for c in chans:
            enc.append(_block(cin, c, down=True))
            cin = c
        self.encoder = nn.Sequential(*enc)
        self.c_last = cin
        flat = cin * BOTTLENECK_HW * BOTTLENECK_HW
        self.to_latent = nn.Linear(flat, latent_dim)
        self.from_latent = nn.Linear(latent_dim, flat)

        dec = []
        for c in reversed(chans[:-1]):
            dec.append(_block(cin, c, down=False))
            cin = c
        dec.append(nn.ConvTranspose2d(cin, chans[0], 4, 2, 1))
        dec.append(nn.LeakyReLU(0.2, inplace=True))
        dec.append(nn.Conv2d(chans[0], 3, 3, 1, 1))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        z = self.to_latent(h.flatten(1))
        h = self.from_latent(z).view(-1, self.c_last, BOTTLENECK_HW, BOTTLENECK_HW)
        return torch.sigmoid(self.decoder(h))


def ssim_map(x: torch.Tensor, y: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Pixelenkénti SSIM (N, H, W), a csatornákon átlagolva. x, y: [0, 1] tartományú (N, C, H, W)."""
    c = x.shape[1]
    coords = torch.arange(window, dtype=x.dtype, device=x.device) - window // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(c, 1, window, window).contiguous()
    pad = window // 2

    def filt(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(t, (pad,) * 4, mode="reflect"), kernel, groups=c)

    mu_x, mu_y = filt(x), filt(y)
    sxx = filt(x * x) - mu_x**2
    syy = filt(y * y) - mu_y**2
    sxy = filt(x * y) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean(dim=1)


class AutoencoderDetector(AnomalyDetector):
    name = "autoencoder"

    @staticmethod
    def default_params() -> dict[str, Any]:
        return {
            "size": 128,
            "base_channels": 32,
            "latent_dim": 128,
            "loss": "mse",         # mse | ssim | mse_ssim
            "score": "mse",        # mse | ssim  (mivel mérjük a rekonstrukciós hibát a térképhez)
            "noise_std": 0.0,      # > 0: zajszűrő autoenkóder
            "flip": False,         # véletlen vízszintes/függőleges tükrözés tanításkor
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 60,          # a hangolás is ennyivel fut, így az alap és a hangolt változat összevethető
            "batch_size": 16,
            "sigma": 4.0,
        }

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.device = get_device()
        self.history: list[dict[str, float]] = []

    def _prep(self, images: torch.Tensor) -> torch.Tensor:
        s = int(self.params["size"])
        x = to_float(images)
        if x.shape[-1] != s:
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False, antialias=True)
        return x

    def _loss(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        kind = self.params["loss"]
        mse = F.mse_loss(recon, target)
        if kind == "mse":
            return mse
        ssim_loss = 1 - ssim_map(recon, target).mean()
        if kind == "ssim":
            return ssim_loss
        if kind == "mse_ssim":
            return mse + ssim_loss
        raise ValueError(f"ismeretlen veszteség: {kind}")

    def fit(
        self,
        train_images: torch.Tensor,
        epoch_callback: Callable[[int, AutoencoderDetector], None] | None = None,
        eval_every: int = 10,
    ) -> None:
        """epoch_callback: a hiperparaméter-kereséshez, minden eval_every. epoch után meghívjuk
        (validációs AUROC-ot számol és szükség esetén leállítja a reménytelen próbát)."""
        p = self.params
        self.model = ConvAutoencoder(int(p["size"]), int(p["base_channels"]), int(p["latent_dim"])).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        epochs = int(p["epochs"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        x_all = self._prep(train_images)
        gen = torch.Generator().manual_seed(0)
        self.history = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            perm = torch.randperm(len(x_all), generator=gen)
            for sl in batched(len(x_all), int(p["batch_size"])):
                target = x_all[perm[sl]].to(self.device)
                if len(target) < 2:  # BatchNorm-hoz legalább 2 kép kell
                    continue
                if p["flip"]:
                    if torch.rand(1).item() < 0.5:
                        target = target.flip(-1)
                    if torch.rand(1).item() < 0.5:
                        target = target.flip(-2)
                inp = target
                if float(p["noise_std"]) > 0:
                    inp = (target + float(p["noise_std"]) * torch.randn_like(target)).clamp(0, 1)
                loss = self._loss(self.model(inp), target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(target)
            sched.step()
            self.history.append({"epoch": epoch, "train_loss": total / len(x_all), "sec": time.time() - t0})
            if epoch_callback is not None and (epoch % eval_every == 0 or epoch == epochs):
                epoch_callback(epoch, self)

    @torch.no_grad()
    def reconstruct(self, images: torch.Tensor, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        x = self._prep(images)
        outs = [self.model(x[sl].to(self.device)).cpu() for sl in batched(len(x), batch_size)]
        return x, torch.cat(outs)

    @torch.no_grad()
    def anomaly_maps(self, images: torch.Tensor) -> torch.Tensor:
        x, recon = self.reconstruct(images)
        if self.params["score"] == "ssim":
            return 1 - ssim_map(recon, x)
        return ((x - recon) ** 2).mean(dim=1)
