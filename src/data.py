"""Adatbetöltés MVTec AD-formátumú mappákból (az MVTec AD és a saját fotós adathalmaz is ilyen).

Elvárt szerkezet:
    <root>/<kategória>/train/good/*.png|jpg            csak hibátlan képek (ezekből tanul minden módszer)
    <root>/<kategória>/test/good/*                     hibátlan tesztképek
    <root>/<kategória>/test/<hibatípus>/*              hibás tesztképek
    <root>/<kategória>/ground_truth/<hibatípus>/<név>_mask.png   (opcionális) pixelszintű maszkok

Az MVTec-ben nincs validációs halmaz, a hibás képek csak a tesztben vannak. Ha a hiperparamétereket a
teszten hangolnánk, túl optimista számokat kapnánk, ezért a tesztet hibatípusonként rétegezve kettévágjuk:
VALIDÁCIÓ (hangolás, küszöb választása) és TESZT (csak a végső számokhoz).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import common
from .common import IMAGE_SIZE, ROOT, SEED, save_json

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CACHE_DIR = ROOT / "data" / "cache"


@dataclass
class Split:
    """Egy adathalmaz-rész memóriában.

    images: uint8, (N, 3, H, W); labels: 0 = hibátlan, 1 = hibás;
    masks: uint8 {0,1}, (N, H, W), vagy None, ha az adathalmazhoz nincs pixelszintű címke.
    """

    images: torch.Tensor
    labels: np.ndarray
    masks: torch.Tensor | None
    defect_types: list[str]
    paths: list[str]

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray | list[int]) -> Split:
        idx = np.asarray(idx, dtype=int)
        return Split(
            images=self.images[idx],
            labels=self.labels[idx],
            masks=None if self.masks is None else self.masks[idx],
            defect_types=[self.defect_types[i] for i in idx],
            paths=[self.paths[i] for i in idx],
        )


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def _load_image(path: Path, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def _load_mask(path: Path | None, size: int) -> torch.Tensor:
    if path is None or not path.exists():
        return torch.zeros(size, size, dtype=torch.uint8)
    m = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return torch.from_numpy((np.asarray(m) > 127).astype(np.uint8))


def _mask_path(cat_dir: Path, defect: str, img_path: Path) -> Path | None:
    gt_dir = cat_dir / "ground_truth" / defect
    for name in (f"{img_path.stem}_mask.png", f"{img_path.stem}.png"):
        if (gt_dir / name).exists():
            return gt_dir / name
    return None


def _load_split(cat_dir: Path, part: str, size: int) -> Split:
    """train vagy test mappa beolvasása."""
    part_dir = cat_dir / part
    if not part_dir.is_dir():
        raise FileNotFoundError(f"nincs ilyen mappa: {part_dir}")
    defects = sorted(d.name for d in part_dir.iterdir() if d.is_dir())
    if part == "train":
        defects = ["good"]  # tanításhoz csak a hibátlan képek kellenek
    has_gt = (cat_dir / "ground_truth").is_dir()

    images, labels, masks, types, paths = [], [], [], [], []
    for defect in defects:
        for p in _list_images(part_dir / defect):
            images.append(_load_image(p, size))
            labels.append(0 if defect == "good" else 1)
            masks.append(_load_mask(None if defect == "good" else _mask_path(cat_dir, defect, p), size))
            types.append(defect)
            paths.append(str(p.relative_to(cat_dir)))
    if not images:
        raise FileNotFoundError(f"nincs kép itt: {part_dir}")
    return Split(
        images=torch.stack(images),
        labels=np.array(labels, dtype=int),
        masks=torch.stack(masks) if has_gt else None,
        defect_types=types,
        paths=paths,
    )


def stratified_val_test(split: Split, val_frac: float = 0.4, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """A teszthalmaz kettévágása hibatípusonként rétegezve. Minden típusból legalább 1 kép a tesztbe kerül."""
    rng = np.random.default_rng(seed)
    val_idx, test_idx = [], []
    types = np.array(split.defect_types)
    for t in sorted(set(split.defect_types)):
        idx = np.flatnonzero(types == t)
        rng.shuffle(idx)
        n_val = min(int(round(len(idx) * val_frac)), len(idx) - 1)
        val_idx.extend(idx[:n_val])
        test_idx.extend(idx[n_val:])
    return np.sort(val_idx), np.sort(test_idx)


def load_category(
    root: str | Path,
    category: str,
    size: int = IMAGE_SIZE,
    val_frac: float = 0.4,
    seed: int = SEED,
    use_cache: bool = True,
) -> dict[str, Split]:
    """Egy kategória betöltése: {'train', 'val', 'test'}. Az első betöltés után gyorsítótárból jön."""
    cat_dir = Path(root) / category
    if not cat_dir.is_dir():
        raise FileNotFoundError(
            f"nem találom: {cat_dir}. Az MVTec AD-t kézzel kell letölteni "
            "(https://www.mvtec.com/company/research/datasets/mvtec-ad), lásd README."
        )
    cache = CACHE_DIR / f"{Path(root).name}_{category}_{size}.pt"
    if use_cache and cache.exists():
        train, full_test = torch.load(cache, weights_only=False)
    else:
        train = _load_split(cat_dir, "train", size)
        full_test = _load_split(cat_dir, "test", size)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save((train, full_test), cache)

    val_idx, test_idx = stratified_val_test(full_test, val_frac, seed)
    val, test = full_test.subset(val_idx), full_test.subset(test_idx)
    save_json(
        {"val": val.paths, "test": test.paths, "val_frac": val_frac, "seed": seed},
        common.RESULTS_DIR / "splits" / f"{Path(root).name}_{category}.json",
    )
    return {"train": train, "val": val, "test": test}


def describe(splits: dict[str, Split]) -> dict[str, dict[str, int]]:
    """Darabszámok részenként és hibatípusonként (a dokumentáció adattáblázatához)."""
    out: dict[str, dict[str, int]] = {}
    for name, s in splits.items():
        counts: dict[str, int] = {}
        for t in s.defect_types:
            counts[t] = counts.get(t, 0) + 1
        out[name] = counts
    return out


def to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float [0, 1]"""
    return images.float().div_(255.0)
