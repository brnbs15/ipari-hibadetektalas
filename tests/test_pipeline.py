"""Gyors tesztek mesterséges adaton (CPU-n kb. egy perc): python -m pytest -q"""

from __future__ import annotations

import numpy as np
import pytest

from src import common, data
from src.methods import build
from src.metrics import aupro, evaluate, image_auroc
from src.synthetic import make


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    make(root, "stripes", size=64, n_train=16, n_test_good=8, n_test_defect=6)
    return root


@pytest.fixture(autouse=True)
def isolated_results(tmp_path, monkeypatch):
    """A tesztek ne írjanak a valódi results/ és data/cache mappába."""
    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")


def test_metrics_sanity():
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    masks = np.zeros((2, 16, 16), dtype=np.uint8)
    masks[1, 4:8, 4:8] = 1
    perfect = masks.astype(float) + np.random.default_rng(0).uniform(0, 0.1, masks.shape)
    assert aupro(masks, perfect) > 0.95
    m = evaluate(labels, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["f1"] == 1.0 and m["accuracy"] == 1.0


def test_split_is_stratified_and_disjoint(dataset):
    s = data.load_category(dataset, "stripes", size=64)
    assert len(s["train"]) == 16 and set(s["train"].defect_types) == {"good"}
    assert not set(s["val"].paths) & set(s["test"].paths)
    assert len(s["val"]) + len(s["test"]) == 8 + 2 * 6
    for part in ("val", "test"):
        assert set(s[part].defect_types) == {"good", "scratch", "spot"}
    assert s["test"].masks is not None and s["test"].masks.shape[-1] == 64


@pytest.mark.parametrize("method,params", [
    ("pca", {"size": 32}),
    ("autoencoder", {"size": 64, "epochs": 2, "batch_size": 8, "base_channels": 8, "latent_dim": 16}),
    ("autoencoder", {"size": 64, "epochs": 1, "batch_size": 8, "base_channels": 8, "loss": "mse_ssim",
                     "score": "ssim", "noise_std": 0.1, "flip": True}),
    ("patchcore", {"backbone": "resnet18", "pretrained": False, "size": 64, "coreset_ratio": 0.2}),
    ("patchcore", {"backbone": "resnet18", "pretrained": False, "size": 64, "coreset": "random", "k": 3,
                   "layers": "layer3"}),
])
def test_methods_fit_predict(dataset, method, params):
    s = data.load_category(dataset, "stripes", size=64)
    det = build(method, **params)
    det.fit(s["train"].images)
    scores, maps = det.predict(s["test"].images)
    assert scores.shape == (len(s["test"]),)
    assert maps.shape == (len(s["test"]), common.IMAGE_SIZE, common.IMAGE_SIZE)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()


def test_pca_detects_synthetic_defects(dataset):
    s = data.load_category(dataset, "stripes", size=64)
    det = build("pca", size=32)
    det.fit(s["train"].images)
    scores, _ = det.predict(s["test"].images)
    assert image_auroc(s["test"].labels, scores) > 0.7


def test_run_experiment_and_hpo(dataset):
    from src.hpo import optimize
    from src.run import run_experiment

    r = run_experiment(dataset, "stripes", "pca", {"size": 32})
    assert {"image_auroc", "pixel_auroc", "aupro", "f1"} <= set(r["test"])
    out = common.RESULTS_DIR / dataset.name / "stripes" / "pca" / "default"
    assert (out / "metrics.json").exists() and (out / "predictions.npz").exists()
    assert (common.RESULTS_DIR / "runs.csv").exists()

    study = optimize(dataset, "stripes", "pca", n_trials=3)
    assert len(study.trials) == 3
    best = common.RESULTS_DIR / "hpo" / f"{dataset.name}_stripes_pca" / "best_params.json"
    assert best.exists()

    study = optimize(dataset, "stripes", "autoencoder", n_trials=2,
                     fixed={"size": 64, "epochs": 2, "batch_size": 8, "base_channels": 8})
    assert len(study.trials) == 2
