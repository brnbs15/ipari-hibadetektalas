"""Közös beállítások és segédfüggvények: seed, eszköz, útvonalak, eredmények mentése."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SEED = 42
IMAGE_SIZE = 256  # minden módszer térképét erre a felbontásra hozzuk vissza, a maszkok is ekkorák
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# az MVTec AD kategóriái, amelyeken alapból futtatunk (2 tárgy, 1 textúra, 1 nehéz eset)
DEFAULT_CATEGORIES = ["bottle", "hazelnut", "carpet", "screw"]


def set_seed(seed: int = SEED) -> None:
    """Minden véletlenforrás rögzítése, hogy a futások megismételhetők legyenek."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_dir(dataset: str, category: str, method: str, tag: str = "default") -> Path:
    """results/<adathalmaz>/<kategória>/<módszer>/<címke>/"""
    path = RESULTS_DIR / dataset / category / method / tag
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"nem JSON-sorosítható: {type(o)}")


def append_run_log(row: dict[str, Any]) -> None:
    """Minden futás egy sort kap a results/runs.csv naplóban (a dokumentáció változásnaplójához)."""
    path = RESULTS_DIR / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **row}
    flat = {k: (json.dumps(v, ensure_ascii=False, default=_json_default) if isinstance(v, (dict, list)) else v)
            for k, v in row.items()}
    exists = path.exists()
    if exists:
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), None) or list(flat)
        # ha új oszlop jönne, a meglévő fejlécet bővítjük
        header += [k for k in flat if k not in header]
    else:
        header = list(flat)
    rows: list[dict[str, Any]] = []
    if exists:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append(flat)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
