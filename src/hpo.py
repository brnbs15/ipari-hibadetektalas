"""Hiperparaméter-optimalizálás Optunával (TPE mintavételező), CSAK a validációs halmazon.

A teszthalmazt a keresés során egyszer sem nézzük meg; a legjobb beállítással utána a run.py --tuned
futtat egy végső kísérletet. Az autoenkóder reménytelen próbáit menet közben leállítjuk (MedianPruner).
A tanulmány SQLite-ba mentődik, így megszakadás után folytatható (Colabban érdemes Drive-ra tenni).

Példa:
    python -m src.hpo --root data/mvtec --category bottle --method autoencoder --trials 25
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from . import common
from .common import SEED, append_run_log, save_json, set_seed
from .data import Split, load_category
from .methods import build
from .metrics import image_auroc, pixel_auroc

SearchSpace = Callable[[optuna.Trial], dict[str, Any]]


def space_pca(t: optuna.Trial) -> dict[str, Any]:
    return {
        "size": t.suggest_categorical("size", [32, 48, 64, 96]),
        "n_components": t.suggest_float("n_components", 0.70, 0.99),
        "grayscale": t.suggest_categorical("grayscale", [False, True]),
        "sigma": t.suggest_float("sigma", 0.0, 8.0),
    }


def space_autoencoder(t: optuna.Trial) -> dict[str, Any]:
    return {
        "latent_dim": t.suggest_categorical("latent_dim", [32, 64, 128, 256, 512]),
        "base_channels": t.suggest_categorical("base_channels", [16, 32, 64]),
        "loss": t.suggest_categorical("loss", ["mse", "ssim", "mse_ssim"]),
        "score": t.suggest_categorical("score", ["mse", "ssim"]),
        "noise_std": t.suggest_float("noise_std", 0.0, 0.2),
        "flip": t.suggest_categorical("flip", [False, True]),
        "lr": t.suggest_float("lr", 1e-4, 3e-3, log=True),
        "sigma": t.suggest_float("sigma", 1.0, 8.0),
    }


def space_patchcore(t: optuna.Trial) -> dict[str, Any]:
    return {
        "backbone": t.suggest_categorical("backbone", ["resnet18", "wide_resnet50_2"]),
        "layers": t.suggest_categorical("layers", ["layer2+layer3", "layer1+layer2", "layer2", "layer3"]),
        "pool": t.suggest_categorical("pool", [1, 3, 5]),
        "coreset_ratio": t.suggest_categorical("coreset_ratio", [0.01, 0.05, 0.1, 0.25]),
        "k": t.suggest_categorical("k", [1, 3, 9]),
        "size": t.suggest_categorical("size", [224, 256]),
        "sigma": t.suggest_float("sigma", 0.0, 8.0),
    }


SPACES: dict[str, SearchSpace] = {"pca": space_pca, "autoencoder": space_autoencoder, "patchcore": space_patchcore}


def objective_value(val: Split, scores: np.ndarray, maps: np.ndarray, objective: str) -> float:
    """'image': kép-AUROC; 'mean': a kép- és pixel-AUROC átlaga (ha van maszk), így a lokalizáció is számít."""
    img = image_auroc(val.labels, scores)
    if objective == "image" or val.masks is None:
        return img
    return 0.5 * (img + pixel_auroc(val.masks.numpy(), maps))


def optimize(
    root: str | Path,
    category: str,
    method: str,
    n_trials: int,
    objective: str = "mean",
    fixed: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> optuna.Study:
    dataset = Path(root).name
    splits = load_category(root, category)
    train, val = splits["train"], splits["val"]
    fixed = fixed or {}
    out_dir = common.RESULTS_DIR / "hpo" / f"{dataset}_{category}_{method}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_trial(trial: optuna.Trial) -> float:
        set_seed()
        params = {**SPACES[method](trial), **fixed}
        det = build(method, **params)
        t0 = time.time()
        if method == "autoencoder":
            def report(epoch: int, d: Any) -> None:
                s, m = d.predict(val.images)
                trial.report(objective_value(val, s, m, objective), step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            det.fit(train.images, epoch_callback=report, eval_every=10)
        else:
            det.fit(train.images)
        scores, maps = det.predict(val.images)
        trial.set_user_attr("fit_sec", time.time() - t0)
        trial.set_user_attr("val_image_auroc", image_auroc(val.labels, scores))
        return objective_value(val, scores, maps, objective)

    study = optuna.create_study(
        study_name=f"{dataset}_{category}_{method}",
        storage=f"sqlite:///{(out_dir / 'study.db').as_posix()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )
    # az első próba mindig az alapbeállítás, így látszik, mennyit javított a keresés
    if len(study.trials) == 0:
        defaults = build(method).params
        study.enqueue_trial({k: v for k, v in defaults.items() if k in _space_keys(method)})
    remaining = max(0, n_trials - len([t for t in study.trials if t.state.is_finished()]))
    study.optimize(run_trial, n_trials=remaining, timeout=timeout, gc_after_trial=True)

    best = {**build(method).params, **study.best_params, **fixed}
    save_json(best, out_dir / "best_params.json")
    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)
    default_trial = study.trials[0]
    summary = {
        "objective": objective, "n_trials": len(study.trials),
        "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "default_value": default_trial.value, "best_value": study.best_value, "best_trial": study.best_trial.number,
        "best_params": study.best_params, "fixed": fixed,
    }
    try:
        summary["param_importance"] = optuna.importance.get_param_importances(study)
    except Exception as e:  # kevés befejezett próbánál nem számolható
        summary["param_importance"] = f"nem számolható: {e}"
    save_json(summary, out_dir / "summary.json")
    append_run_log({"dataset": dataset, "category": category, "method": method, "tag": "hpo",
                    "val_objective_default": default_trial.value, "val_objective_best": study.best_value,
                    "params": best})
    print(f"[{dataset}/{category}] {method}: alap {default_trial.value:.3f} -> legjobb {study.best_value:.3f} "
          f"(#{study.best_trial.number}, {len(study.trials)} próba)")
    return study


def _space_keys(method: str) -> set[str]:
    """A keresési tér paraméterneveinek kiolvasása egy "száraz" próbával."""
    keys: set[str] = set()

    class Recorder:
        def __getattr__(self, name: str) -> Callable[..., Any]:
            def suggest(pname: str, *args: Any, **kwargs: Any) -> Any:
                keys.add(pname)
                if args and isinstance(args[0], list):
                    return args[0][0]
                return args[0] if args else None
            return suggest

    SPACES[method](Recorder())  # type: ignore[arg-type]
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/mvtec")
    ap.add_argument("--category", nargs="+", required=True)
    ap.add_argument("--method", nargs="+", required=True, choices=list(SPACES))
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--objective", choices=["image", "mean"], default="mean")
    ap.add_argument("--epochs", type=int, default=60, help="az autoenkóder epochszáma a keresés alatt")
    ap.add_argument("--timeout", type=float, default=None, help="másodperc, kategóriánként és módszerenként")
    args = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for category in args.category:
        for method in args.method:
            fixed = {"epochs": args.epochs} if method == "autoencoder" else {}
            optimize(args.root, category, method, args.trials, args.objective, fixed, args.timeout)


if __name__ == "__main__":
    main()
