"""Értékelési mérőszámok.

- Kép szintű AUROC: mennyire választja szét a pontszám a hibás és hibátlan képeket, küszöbtől függetlenül.
- Pixel szintű AUROC: ugyanez pixelenként a maszkokkal (csak ha van maszk).
- AUPRO (0-0,3 FPR-ig): az MVTec AD hivatalos lokalizációs mérőszáma; minden hibás régió egyforma súllyal
  számít, így a kis hibák (pl. karc a csavaron) nem vesznek el a nagyok mellett.
- F1, pontosság, felidézés egy konkrét küszöbnél. A küszöböt a VALIDÁCIÓS halmazon választjuk (max F1),
  és változatlanul alkalmazzuk a teszten; ez a valós használatot modellezi (gyártósoron is egy fix küszöb kell).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    y = masks.reshape(-1).astype(np.uint8)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, maps.reshape(-1)))


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """(küszöb, F1) a legjobb F1-et adó küszöbre."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[i]) if len(thresholds) else float(scores.max()), float(f1[i])


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "accuracy": float((pred == labels).mean()),
    }


def aupro(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3, n_thresholds: int = 200) -> float:
    """Per-Region Overlap görbe alatti terület 0..max_fpr között, [0, 1]-re normálva (Bergmann et al., 2021)."""
    masks = masks.astype(bool)
    if not masks.any():
        return float("nan")
    # összefüggő hibás régiók címkézése képenként, globálisan egyedi azonosítókkal
    region_ids = np.zeros(masks.shape, dtype=np.int64)
    offset = 0
    for i in range(len(masks)):
        lab, n = ndimage.label(masks[i])
        region_ids[i][lab > 0] = lab[lab > 0] + offset
        offset += n
    n_regions = offset
    region_size = np.bincount(region_ids.ravel(), minlength=n_regions + 1)[1:]
    neg = ~masks
    n_neg = neg.sum()

    # küszöbök a hibátlan pixelek pontszámainak kvantiliseiből, hogy az FPR-tartományt egyenletesen fedjük le
    neg_scores = maps[neg]
    qs = np.linspace(1.0, 1.0 - max_fpr * 1.05, n_thresholds)
    thresholds = np.quantile(neg_scores, np.clip(qs, 0, 1))
    flat_ids, flat_maps = region_ids.ravel(), maps.ravel()
    fprs, pros = [], []
    for t in thresholds:
        pred = flat_maps >= t
        fprs.append((pred & neg.ravel()).sum() / n_neg)
        hit = np.bincount(flat_ids, weights=pred, minlength=n_regions + 1)[1:]
        pros.append(np.mean(hit / region_size))
    fprs, pros = np.array(fprs), np.array(pros)
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    keep = fprs <= max_fpr
    fprs, pros = fprs[keep], pros[keep]
    if len(fprs) < 2:
        return float("nan")
    # a görbét pontosan max_fpr-ig zárjuk le
    if fprs[-1] < max_fpr:
        fprs = np.append(fprs, max_fpr)
        pros = np.append(pros, pros[-1])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2-ben átnevezték
    return float(trapezoid(pros, fprs) / max_fpr)


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray | None = None,
    maps: np.ndarray | None = None,
    threshold: float | None = None,
    localization: bool = True,
) -> dict[str, Any]:
    """Minden mérőszám egy halmazra. Ha threshold nincs megadva, ezen a halmazon keressük a legjobbat."""
    out: dict[str, Any] = {
        "n": int(len(labels)), "n_anomalous": int(labels.sum()), "image_auroc": image_auroc(labels, scores),
    }
    if threshold is None:
        threshold, _ = best_f1_threshold(labels, scores)
    out["threshold"] = float(threshold)
    out.update(threshold_metrics(labels, scores, threshold))
    if localization and masks is not None and maps is not None:
        out["pixel_auroc"] = pixel_auroc(masks, maps)
        out["aupro"] = aupro(masks, maps)
    return out
