"""A saját (telefonnal fotózott) képek átalakítása MVTec-formátumra.

Bemenet (ahogy a telefonról átmásolod):
    data/own_raw/<kategória>/good/*.jpg          hibátlan darabok
    data/own_raw/<kategória>/<hibatípus>/*.jpg   hibás darabok, hibatípusonként külön mappa (pl. broken, crack)

Kimenet:
    data/own/<kategória>/train/good/   a hibátlan képek ~75%-a (ebből tanulnak a módszerek)
    data/own/<kategória>/test/good/    a maradék hibátlan
    data/own/<kategória>/test/<hiba>/  minden hibás kép

A képeket középről négyzetesre vágjuk és 512x512-re kicsinyítjük, az EXIF-forgatást figyelembe vesszük.
A felosztás seedelt, a fájlnevek elrejtik az eredeti nevet (képek sorrendje = eredeti név szerinti sorrend).
Pixelszintű maszk nincs, ezért a saját adathalmazon csak kép szintű mérőszámokat számolunk.

    python -m src.prepare_own --category cookie
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .common import SEED, save_json
from .data import IMG_EXTS


def square(img: Image.Image, size: int) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((size, size), Image.LANCZOS)


def prepare(raw_root: Path, out_root: Path, category: str, train_frac: float, size: int, seed: int) -> dict:
    src = raw_root / category
    if not (src / "good").is_dir():
        raise FileNotFoundError(f"hiányzik: {src / 'good'}")
    dst = out_root / category
    if dst.exists():
        shutil.rmtree(dst)
    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}

    def save(files: list[Path], folder: Path, prefix: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files):
            square(Image.open(f), size).save(folder / f"{prefix}_{i:03d}.png")
        counts[str(folder.relative_to(dst))] = len(files)

    good = sorted(p for p in (src / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
    perm = rng.permutation(len(good))
    n_train = int(round(len(good) * train_frac))
    save([good[i] for i in sorted(perm[:n_train])], dst / "train" / "good", "good")
    save([good[i] for i in sorted(perm[n_train:])], dst / "test" / "good", "good")
    for d in sorted(p for p in src.iterdir() if p.is_dir() and p.name != "good"):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
        if files:
            save(files, dst / "test" / d.name, d.name)
    info = {"category": category, "size": size, "train_frac": train_frac, "seed": seed, "counts": counts}
    save_json(info, dst / "dataset_info.json")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/own_raw")
    ap.add_argument("--out", default="data/own")
    ap.add_argument("--category", nargs="+", required=True)
    ap.add_argument("--train-frac", type=float, default=0.75)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    for c in args.category:
        info = prepare(Path(args.raw), Path(args.out), c, args.train_frac, args.size, SEED)
        print(c, info["counts"])


if __name__ == "__main__":
    main()
