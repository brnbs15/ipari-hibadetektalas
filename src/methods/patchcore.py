"""Transzfer tanulás: PatchCore-szerű módszer (Roth et al., 2022 nyomán).

Egy ImageNet-en előtanított CNN-t (ResNet) nem tanítunk tovább, csak jellemzőkinyerőként használjuk.
A középső rétegek (layer2, layer3) kimenetei minden képrészlethez (patch) egy leíró vektort adnak; ezek
"általános" vizuális jellemzők (élek, textúrák, formák), ezért jól átvihetők az ipari képekre is.
A hibátlan tanítóképek összes patch-vektorát egy memóriabankba gyűjtjük, amit mohó magkészlet-
kiválasztással (greedy coreset) ritkítunk. Egy tesztkép minden patch-ére megnézzük a legközelebbi
memóriabeli szomszéd távolságát: ami messze van mindentől, amit hibátlan képen láttunk, az gyanús.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from ..common import get_device
from ..data import to_float
from .base import AnomalyDetector, batched

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone(name: str, pretrained: bool) -> nn.Module:
    if name == "resnet18":
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if name == "resnet50":
        return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    if name == "wide_resnet50_2":
        return models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None)
    raise ValueError(f"ismeretlen gerinchálózat: {name}")


class FeatureExtractor(nn.Module):
    """A ResNet köztes rétegeinek kimenetei, helyi átlagolással és közös felbontásra hozva."""

    def __init__(self, backbone: str, layers: list[str], pretrained: bool, pool: int):
        super().__init__()
        self.net = build_backbone(backbone, pretrained).eval()
        for prm in self.net.parameters():
            prm.requires_grad_(False)
        self.layers = sorted(layers)  # layer1 < layer2 < ... (a forward sorrendben járja be őket)
        self.pool = pool

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        feats: dict[str, torch.Tensor] = {}
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(n, name)(x)
            if name in self.layers:
                feats[name] = x
            if name == self.layers[-1]:
                break
        out = []
        target_hw = feats[self.layers[0]].shape[-2:]
        for name in self.layers:
            f = feats[name]
            if self.pool > 1:  # a szomszédos patch-ek átlagolása: kicsit nagyobb látómező, robusztusabb leíró
                f = F.avg_pool2d(f, self.pool, stride=1, padding=self.pool // 2, count_include_pad=False)
            if f.shape[-2:] != target_hw:
                f = F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)
            out.append(f)
        return torch.cat(out, dim=1)  # (N, D, h, w)


def greedy_coreset(features: torch.Tensor, n_select: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Mohó k-centrum kiválasztás: mindig azt a pontot vesszük be, amelyik a legmesszebb van az eddig
    kiválasztottaktól, így kevés ponttal is lefedjük a jellemzőteret. A távolságokat véletlen vetítés
    után számoljuk (gyorsítás). Visszaadja a kiválasztott indexeket."""
    n, d = features.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if proj_dim and proj_dim < d:
        proj = torch.randn(d, proj_dim, generator=gen) / proj_dim**0.5
        z = torch.cat([features[sl] @ proj.to(features.device) for sl in batched(n, 65536)])
    else:
        z = features
    selected = torch.empty(n_select, dtype=torch.long)
    idx = int(torch.randint(n, (1,), generator=gen).item())
    min_dist = torch.full((n,), float("inf"), device=z.device)
    for i in range(n_select):
        selected[i] = idx
        dist = ((z - z[idx]) ** 2).sum(dim=1)
        min_dist = torch.minimum(min_dist, dist)
        idx = int(torch.argmax(min_dist).item())
    return selected


class PatchCoreDetector(AnomalyDetector):
    name = "patchcore"

    @staticmethod
    def default_params() -> dict[str, Any]:
        return {
            "backbone": "wide_resnet50_2",
            "layers": "layer2+layer3",
            "pretrained": True,       # False: véletlen súlyok -> megmutatja, mennyit ad az ImageNet-előtanítás
            "size": 224,
            "pool": 3,
            "coreset": "greedy",      # greedy | random | none
            "coreset_ratio": 0.1,
            "k": 1,                   # ennyi legközelebbi szomszéd átlagos távolsága a patch pontszáma
            "batch_size": 16,
            "sigma": 4.0,
        }

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.device = get_device()
        layers = self.params["layers"]
        layers = layers.split("+") if isinstance(layers, str) else list(layers)
        self.extractor = FeatureExtractor(
            self.params["backbone"], layers, bool(self.params["pretrained"]), int(self.params["pool"])
        ).to(self.device)

    def _features(self, images: torch.Tensor) -> torch.Tensor:
        s = int(self.params["size"])
        outs = []
        for sl in batched(len(images), int(self.params["batch_size"])):
            x = to_float(images[sl])
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False, antialias=True)
            x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(self.device)
            outs.append(self.extractor(x))
        return torch.cat(outs)  # (N, D, h, w)

    def fit(self, train_images: torch.Tensor) -> None:
        feats = self._features(train_images)
        self.feature_hw = tuple(feats.shape[-2:])
        bank = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])
        n_total = len(bank)
        mode, ratio = self.params["coreset"], float(self.params["coreset_ratio"])
        n_select = max(1, int(n_total * ratio))
        if mode == "greedy" and n_select < n_total:
            bank = bank[greedy_coreset(bank, n_select).to(bank.device)]
        elif mode == "random" and n_select < n_total:
            gen = torch.Generator().manual_seed(0)
            bank = bank[torch.randperm(n_total, generator=gen)[:n_select].to(bank.device)]
        self.memory_bank = bank.contiguous()
        self.bank_info = {"patches_total": n_total, "patches_kept": len(bank), "feature_dim": bank.shape[1],
                          "feature_hw": list(self.feature_hw)}

    @torch.no_grad()
    def anomaly_maps(self, images: torch.Tensor) -> torch.Tensor:
        k = int(self.params["k"])
        maps = []
        for sl in batched(len(images), int(self.params["batch_size"])):
            f = self._features(images[sl])
            n, d, h, w = f.shape
            q = f.permute(0, 2, 3, 1).reshape(-1, d)
            dists = []
            for qs in batched(len(q), 4096):
                dmat = torch.cdist(q[qs], self.memory_bank)
                dists.append(dmat.topk(k, dim=1, largest=False).values.mean(dim=1))
            maps.append(torch.cat(dists).view(n, h, w).cpu())
        return torch.cat(maps)
