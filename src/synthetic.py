"""Kicsi, mesterséges MVTec-formátumú adathalmaz a kód teszteléséhez (GPU és letöltés nélkül).

Hibátlan kép: sima, enyhén zajos csíkos textúra. Hibák: "karc" (vékony sötét vonal) és "folt" (világos kör),
pixelszintű maszkkal együtt.

    python -m src.synthetic --out data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _texture(rng: np.random.Generator, size: int) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size] / size
    phase = rng.uniform(0, 2 * np.pi)
    base = 0.5 + 0.2 * np.sin(2 * np.pi * 6 * (x + 0.1 * y) + phase)
    img = np.stack([base * 0.9, base * 0.8, base * 0.6], axis=-1)
    img += rng.normal(0, 0.02, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _defect(img: np.ndarray, kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    size = img.shape[0]
    pil = Image.fromarray(img)
    mask = Image.new("L", (size, size), 0)
    d, dm = ImageDraw.Draw(pil), ImageDraw.Draw(mask)
    if kind == "scratch":
        x0, y0 = rng.integers(10, size - 10, 2)
        x1, y1 = np.clip([x0 + rng.integers(-40, 40), y0 + rng.integers(-40, 40)], 0, size - 1)
        w = int(rng.integers(2, 4))
        d.line([(x0, y0), (x1, y1)], fill=(30, 30, 30), width=w)
        dm.line([(x0, y0), (x1, y1)], fill=255, width=w)
    else:
        cx, cy = rng.integers(20, size - 20, 2)
        r = int(rng.integers(5, 12))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(240, 240, 220))
        dm.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return np.asarray(pil), np.asarray(mask)


def make(out: str | Path, category: str = "stripes", size: int = 128, n_train: int = 30,
         n_test_good: int = 10, n_test_defect: int = 8, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    cat = Path(out) / category
    for i in range(n_train):
        p = cat / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_texture(rng, size)).save(p)
    for i in range(n_test_good):
        p = cat / "test" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_texture(rng, size)).save(p)
    for kind in ("scratch", "spot"):
        for i in range(n_test_defect):
            img, mask = _defect(_texture(rng, size), kind, rng)
            p = cat / "test" / kind / f"{i:03d}.png"
            m = cat / "ground_truth" / kind / f"{i:03d}_mask.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            m.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            Image.fromarray(mask).save(m)
    return cat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    print(make(ap.parse_args().out))
