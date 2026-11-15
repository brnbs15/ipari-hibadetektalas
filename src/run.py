"""Egy kísérlet futtatása: tanítás a hibátlan képeken, kiértékelés a validációs és a teszthalmazon.

Példák:
    python -m src.run --root data/mvtec --category bottle --method patchcore
    python -m src.run --root data/mvtec --category bottle --method autoencoder --params '{"latent_dim": 64}' --tag lat64
    python -m src.run --root data/mvtec --category bottle --method autoencoder --tuned   # Optuna legjobbja
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import common
from .common import append_run_log, load_json, run_dir, save_json, set_seed
from .data import Split, describe, load_category
from .methods import build
from .metrics import evaluate, image_auroc


def visual_indices(split: Split, per_type: int = 2, n_good: int = 2) -> np.ndarray:
    """Determinisztikus képválasztás az ábrákhoz: hibatípusonként az első néhány + pár hibátlan.
    Minden módszer ugyanazokat a képeket kapja, így az ábrák összevethetők."""
    idx: list[int] = []
    types = np.array(split.defect_types)
    for t in sorted(set(split.defect_types)):
        take = n_good if t == "good" else per_type
        idx.extend(np.flatnonzero(types == t)[:take].tolist())
    return np.array(idx, dtype=int)


def run_experiment(
    root: str | Path,
    category: str,
    method: str,
    params: dict[str, Any] | None = None,
    tag: str = "default",
    save: bool = True,
) -> dict[str, Any]:
    set_seed()
    dataset = Path(root).name
    splits = load_category(root, category)
    train, val, test = splits["train"], splits["val"], splits["test"]
    det = build(method, **(params or {}))
    print(f"[{dataset}/{category}] {method} ({tag}) | train {len(train)}, val {len(val)}, test {len(test)}")

    t0 = time.time()
    det.fit(train.images)
    fit_sec = time.time() - t0

    val_scores, val_maps = det.predict(val.images)
    t0 = time.time()
    test_scores, test_maps = det.predict(test.images)
    infer_ms = (time.time() - t0) / len(test) * 1000

    has_masks = val.masks is not None
    val_m = evaluate(val.labels, val_scores, val.masks.numpy() if has_masks else None, val_maps)
    # a küszöb a validációról jön, a teszten nem nyúlunk hozzá
    test_m = evaluate(test.labels, test_scores, test.masks.numpy() if has_masks else None, test_maps,
                      threshold=val_m["threshold"])
    test_m["f1_oracle"] = evaluate(test.labels, test_scores, localization=False)["f1"]  # csak összehasonlításnak

    per_defect = {}
    types = np.array(test.defect_types)
    for t in sorted(set(test.defect_types) - {"good"}):
        sel = (types == t) | (types == "good")
        per_defect[t] = image_auroc(test.labels[sel], test_scores[sel])

    result: dict[str, Any] = {
        "dataset": dataset, "category": category, "method": method, "tag": tag,
        "params": det.params, "counts": describe(splits),
        "val": val_m, "test": test_m, "test_per_defect_auroc": per_defect,
        "timing": {"fit_sec": fit_sec, "infer_ms_per_image": infer_ms},
    }
    if hasattr(det, "bank_info"):
        result["memory_bank"] = det.bank_info
    if hasattr(det, "n_components_"):
        result["pca_components"] = det.n_components_
    if getattr(det, "history", None):
        result["history"] = det.history

    msg = f"  teszt: kép-AUROC {test_m['image_auroc']:.3f}, F1 {test_m['f1']:.3f}"
    if has_masks:
        msg += f", pixel-AUROC {test_m['pixel_auroc']:.3f}, AUPRO {test_m['aupro']:.3f}"
    print(msg + f" | tanítás {fit_sec:.1f} s, {infer_ms:.1f} ms/kép")

    if save:
        out = run_dir(dataset, category, method, tag)
        save_json(result, out / "metrics.json")
        vi = visual_indices(test)
        np.savez_compressed(
            out / "predictions.npz",
            test_scores=test_scores, test_labels=test.labels, test_types=np.array(test.defect_types),
            test_paths=np.array(test.paths), val_scores=val_scores, val_labels=val.labels,
            vis_idx=vi, vis_maps=test_maps[vi].astype(np.float16),
        )
        if method == "autoencoder":  # néhány rekonstrukció az ábrákhoz
            x, recon = det.reconstruct(test.images[vi])
            np.savez_compressed(out / "reconstructions.npz", inputs=(x.numpy() * 255).astype(np.uint8),
                                recon=(recon.numpy() * 255).astype(np.uint8))
        append_run_log({
            "dataset": dataset, "category": category, "method": method, "tag": tag,
            "val_image_auroc": val_m["image_auroc"], "test_image_auroc": test_m["image_auroc"],
            "test_pixel_auroc": test_m.get("pixel_auroc"), "test_aupro": test_m.get("aupro"),
            "test_f1": test_m["f1"], "fit_sec": round(fit_sec, 1), "params": det.params,
        })
    return result


def tuned_params(dataset: str, category: str, method: str) -> dict[str, Any]:
    path = common.RESULTS_DIR / "hpo" / f"{dataset}_{category}_{method}" / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"nincs hangolt paraméter: {path} (előbb: python -m src.hpo ...)")
    return load_json(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/mvtec", help="az adathalmaz gyökere (MVTec-formátum)")
    ap.add_argument("--category", nargs="+", required=True)
    ap.add_argument("--method", nargs="+", required=True, choices=["pca", "autoencoder", "patchcore"])
    ap.add_argument("--params", default=None, help="JSON, felülírja az alapértékeket")
    ap.add_argument("--params-file", default=None,
                    help="JSON-fájl paraméterekkel, pl. egy MVTec-en hangolt best_params.json a saját adathalmazhoz")
    ap.add_argument("--tuned", action="store_true", help="az Optuna-keresés legjobb paramétereivel")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    extra = load_json(Path(args.params_file)) if args.params_file else {}
    extra.update(json.loads(args.params) if args.params else {})
    dataset = Path(args.root).name
    for category in args.category:
        for method in args.method:
            params = {**(tuned_params(dataset, category, method) if args.tuned else {}), **extra}
            tag = args.tag or ("tuned" if args.tuned else "default")
            run_experiment(args.root, category, method, params, tag)


if __name__ == "__main__":
    main()
