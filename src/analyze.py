"""Az összes futás összesítése: táblázatok (Markdown + CSV) és ábrák a dokumentációhoz.

    python -m src.analyze                 # minden, ami a results/ alatt van
    python -m src.analyze --root data/mvtec --root data/own   # a minőségi ábrákhoz kellenek a képek is

Kimenet: results/summary/  (report.md, *.csv, fig_*.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .common import RESULTS_DIR, load_json
from .data import load_category
from .viz import INK_2, METHOD_COLORS, MUTED, plt, setup

OUT = RESULTS_DIR / "summary"
METHOD_ORDER = ["pca", "autoencoder", "patchcore"]
SHORT = {"pca": "PCA", "autoencoder": "Autoenkóder", "patchcore": "PatchCore"}


def collect() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS_DIR.glob("*/*/*/*/metrics.json")):
        if path.parts[-5] in {"hpo", "summary", "splits"}:
            continue
        r = load_json(path)
        t, v = r["test"], r["val"]
        rows.append({
            "dataset": r["dataset"], "category": r["category"], "method": r["method"], "tag": r["tag"],
            "image_auroc": t["image_auroc"], "pixel_auroc": t.get("pixel_auroc", np.nan),
            "aupro": t.get("aupro", np.nan), "f1": t["f1"], "precision": t["precision"], "recall": t["recall"],
            "accuracy": t["accuracy"], "f1_oracle": t.get("f1_oracle", np.nan),
            "val_image_auroc": v["image_auroc"], "fit_sec": r["timing"]["fit_sec"],
            "infer_ms": r["timing"]["infer_ms_per_image"], "dir": str(path.parent),
        })
    return pd.DataFrame(rows)


def best_tag(df: pd.DataFrame) -> pd.DataFrame:
    """Módszerenként a 'tuned' futás, ha van, különben a 'default' (a fő összehasonlításhoz)."""
    main = df[df["tag"].isin(["default", "tuned"])].copy()
    main["rank"] = (main["tag"] == "tuned").astype(int)
    return main.sort_values("rank").groupby(["dataset", "category", "method"], as_index=False).last()


def pivot(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    p = df.pivot_table(index="category", columns="method", values=metric)
    p = p[[m for m in METHOD_ORDER if m in p.columns]]
    p.loc["átlag"] = p.mean()
    return p.rename(columns=SHORT)


def md(df: pd.DataFrame, digits: int = 3) -> str:
    return df.to_markdown(floatfmt=f".{digits}f") if len(df) else "_nincs adat_"


# ---------------------------------------------------------------- ábrák

def fig_grouped_bars(df: pd.DataFrame, metric: str, title: str, path: Path) -> None:
    p = df.pivot_table(index="category", columns="method", values=metric)
    methods = [m for m in METHOD_ORDER if m in p.columns]
    cats = list(p.index)
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(cats), 3.6))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        x = np.arange(len(cats)) + (i - (len(methods) - 1) / 2) * width
        vals = p[m].values
        ax.bar(x, vals, width * 0.92, color=METHOD_COLORS[m], label=SHORT[m])
        for xi, v in zip(x, vals, strict=False):
            if np.isfinite(v):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylim(0.4, 1.06)
    ax.set_ylabel({"image_auroc": "kép-AUROC", "pixel_auroc": "pixel-AUROC"}.get(metric, metric))
    ax.set_title(title, loc="left")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.legend(ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(path)
    plt.close(fig)


def fig_default_vs_tuned(df: pd.DataFrame, path: Path) -> pd.DataFrame | None:
    d = df[df["tag"].isin(["default", "tuned"])]
    p = d.pivot_table(index=["category", "method"], columns="tag", values="image_auroc").dropna()
    if p.empty or "tuned" not in p.columns:
        return None
    p["javulás"] = p["tuned"] - p["default"]
    p = p.reset_index()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(p) + 1.2))
    for i, r in enumerate(p.itertuples()):
        c = METHOD_COLORS[r.method]
        ax.plot([r.default, r.tuned], [i, i], color=c, lw=2)
        ax.scatter([r.default], [i], s=40, facecolor="white", edgecolor=c, zorder=3, lw=2)
        ax.scatter([r.tuned], [i], s=40, color=c, zorder=3)
    ax.set_yticks(range(len(p)), [f"{r.category} · {SHORT[r.method]}" for r in p.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("teszt kép-AUROC  (○ alap → ● hangolt)")
    ax.set_title("Mennyit javított a hiperparaméter-keresés?", loc="left")
    fig.savefig(path)
    plt.close(fig)
    return p


def fig_roc(df: pd.DataFrame, dataset: str, path: Path) -> None:
    d = df[df["dataset"] == dataset]
    cats = sorted(d["category"].unique())
    if not cats:
        return
    fig, axes = plt.subplots(1, len(cats), figsize=(3.2 * len(cats), 3.3), squeeze=False)
    for ax, cat in zip(axes[0], cats, strict=False):
        for m in METHOD_ORDER:
            row = d[(d["category"] == cat) & (d["method"] == m)]
            if row.empty:
                continue
            pred = np.load(Path(row.iloc[0]["dir"]) / "predictions.npz")
            fpr, tpr, _ = roc_curve(pred["test_labels"], pred["test_scores"])
            ax.plot(fpr, tpr, color=METHOD_COLORS[m], label=f"{SHORT[m]} ({row.iloc[0]['image_auroc']:.2f})")
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
        ax.set_title(cat, loc="left")
        ax.set_xlabel("álpozitív arány")
        ax.legend(loc="lower right", fontsize=7)
    axes[0][0].set_ylabel("valódi pozitív arány")
    fig.suptitle(f"ROC-görbék a teszthalmazon ({dataset})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_qualitative(df: pd.DataFrame, root: Path, category: str, path: Path, max_rows: int = 5) -> None:
    """Soronként egy tesztkép: eredeti, maszk, és a három módszer hőtérképe ugyanarra a képre."""
    d = df[(df["dataset"] == root.name) & (df["category"] == category)]
    methods = [m for m in METHOD_ORDER if m in set(d["method"])]
    if not methods:
        return
    test = load_category(root, category)["test"]
    preds = {m: np.load(Path(d[d["method"] == m].iloc[0]["dir"]) / "predictions.npz") for m in methods}
    vis_idx = preds[methods[0]]["vis_idx"]
    anomalous = [j for j, i in enumerate(vis_idx) if test.labels[i] == 1]
    good = [j for j, i in enumerate(vis_idx) if test.labels[i] == 0]
    rows = (anomalous[: max_rows - 1] + good[:1])[:max_rows]
    has_mask = test.masks is not None
    ncols = 1 + int(has_mask) + len(methods)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(2.1 * ncols, 2.1 * len(rows)), squeeze=False)
    for r, j in enumerate(rows):
        i = vis_idx[j]
        img = test.images[i].permute(1, 2, 0).numpy()
        cells = [("kép", img, None)]
        if has_mask:
            cells.append(("maszk", test.masks[i].numpy(), "gray"))
        for m in methods:
            cells.append((SHORT[m], preds[m]["vis_maps"][j].astype(np.float32), "overlay"))
        for c, (name, data, cmap) in enumerate(cells):
            ax = axes[r][c]
            if cmap == "overlay":
                ax.imshow(img)
                ax.imshow(data, cmap="inferno", alpha=0.55)
            elif cmap:
                ax.imshow(data, cmap=cmap)
            else:
                ax.imshow(data)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=9, loc="left")
        axes[r][0].set_ylabel(test.defect_types[i], fontsize=8, color=INK_2)
    fig.suptitle(f"Hőtérképek – {root.name}/{category}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_reconstructions(run: Path, path: Path, n: int = 4) -> None:
    f = run / "reconstructions.npz"
    if not f.exists():
        return
    z = np.load(f)
    x, r = z["inputs"][:n], z["recon"][:n]
    fig, axes = plt.subplots(3, len(x), figsize=(2 * len(x), 6.2), squeeze=False)
    for j in range(len(x)):
        xi, ri = x[j].transpose(1, 2, 0), r[j].transpose(1, 2, 0)
        err = ((xi.astype(float) - ri.astype(float)) ** 2).mean(axis=2)
        for k, (data, name) in enumerate([(xi, "bemenet"), (ri, "rekonstrukció"), (err, "hiba")]):
            ax = axes[k][j]
            ax.imshow(data, cmap="inferno" if k == 2 else None)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j == 0:
                ax.set_ylabel(name, fontsize=9, color=INK_2)
    fig.suptitle("Az autoenkóder rekonstrukciói", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_loss_curves(df: pd.DataFrame, path: Path) -> None:
    d = df[(df["method"] == "autoencoder") & (df["tag"].isin(["default", "tuned"]))]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    cats = sorted(d["category"].unique())
    shades = plt.cm.Oranges(np.linspace(0.45, 0.95, len(cats)))
    for c, shade in zip(cats, shades, strict=False):
        for tag, ls in (("default", ":"), ("tuned", "-")):
            row = d[(d["category"] == c) & (d["tag"] == tag)]
            if row.empty:
                continue
            h = load_json(Path(row.iloc[0]["dir"]) / "metrics.json").get("history", [])
            if h:
                ax.plot([e["epoch"] for e in h], [e["train_loss"] for e in h], color=shade, ls=ls,
                        label=f"{c} ({'hangolt' if tag == 'tuned' else 'alap'})")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("tanítási veszteség")
    ax.set_title("Autoenkóder tanulási görbék", loc="left")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(path)
    plt.close(fig)


def fig_hpo_history(path: Path) -> pd.DataFrame:
    studies = sorted((RESULTS_DIR / "hpo").glob("*/trials.csv"))
    rows = []
    if not studies:
        return pd.DataFrame()
    n = len(studies)
    cols = min(4, n)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.3 * cols, 2.7 * ((n + cols - 1) // cols)),
                             squeeze=False)
    for ax, f in zip(axes.flat, studies, strict=False):
        name = f.parent.name
        method = next(m for m in METHOD_ORDER if name.endswith(m))
        t = pd.read_csv(f)
        done = t[t["state"] == "COMPLETE"]
        pruned = t[t["state"] == "PRUNED"]
        ax.scatter(done["number"], done["value"], s=14, color=METHOD_COLORS[method], alpha=0.7)
        if len(pruned):
            ax.scatter(pruned["number"], [done["value"].min()] * len(pruned), marker="x", s=14, color=MUTED,
                       label="leállított")
            ax.legend(fontsize=7, loc="lower right")
        ax.plot(done["number"], done["value"].cummax(), color=METHOD_COLORS[method], lw=2)
        ax.set_title(name.split("_", 1)[1].replace("_", " · "), fontsize=9, loc="left")
        ax.set_xlabel("próba", fontsize=8)
        s = load_json(f.parent / "summary.json")
        rows.append({"tanulmány": name, "próbák": s["n_trials"], "leállított": s["n_pruned"],
                     "alap (val)": s["default_value"], "legjobb (val)": s["best_value"],
                     "legjobb paraméterek": s["best_params"],
                     "legfontosabb paraméter": (max(s["param_importance"], key=s["param_importance"].get)
                                                if isinstance(s["param_importance"], dict) and s["param_importance"]
                                                else "-")})
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes[0][0].set_ylabel("validációs cél")
    fig.suptitle("Optuna-keresés: próbák és az eddigi legjobb", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_speed(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in METHOD_ORDER:
        d = df[df["method"] == m]
        if len(d):
            ax.scatter(d["infer_ms"], d["image_auroc"], s=40, color=METHOD_COLORS[m], label=SHORT[m],
                       edgecolor="white", lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("következtetési idő / kép [ms, log]")
    ax.set_ylabel("teszt kép-AUROC")
    ax.set_title("Pontosság és sebesség", loc="left")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- összesítés

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", default=[], help="adathalmaz-gyökér a minőségi ábrákhoz")
    args = ap.parse_args()
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    if df.empty:
        print("nincs még eredmény a results/ alatt")
        return
    df.to_csv(OUT / "all_runs.csv", index=False)
    main_df = best_tag(df)
    lines = ["# Eredmények összesítése", "", "Minden szám a TESZThalmazon (a küszöb a validációról jön).", ""]

    for dataset in sorted(main_df["dataset"].unique()):
        d = main_df[main_df["dataset"] == dataset]
        lines += [f"## {dataset}", ""]
        for metric, label in [("image_auroc", "Kép szintű AUROC"), ("pixel_auroc", "Pixel szintű AUROC"),
                              ("aupro", "AUPRO (FPR ≤ 0,3)"), ("f1", "F1 a validáción választott küszöbbel")]:
            p = pivot(d, metric)
            if p.notna().to_numpy().any():
                p.to_csv(OUT / f"{dataset}_{metric}.csv")
                lines += [f"### {label}", "", md(p), ""]
        t = d.groupby("method")[["fit_sec", "infer_ms"]].mean().rename(index=SHORT)
        lines += ["### Futási idő (átlag)", "", md(t.rename(columns={"fit_sec": "tanítás [s]",
                                                                      "infer_ms": "ms / kép"}), 1), ""]
        fig_grouped_bars(d, "image_auroc", f"Kép szintű AUROC – {dataset}", OUT / f"fig_{dataset}_image_auroc.png")
        if d["pixel_auroc"].notna().any():
            fig_grouped_bars(d, "pixel_auroc", f"Pixel szintű AUROC – {dataset}",
                             OUT / f"fig_{dataset}_pixel_auroc.png")
        fig_roc(d, dataset, OUT / f"fig_{dataset}_roc.png")
        lines += [f"![](fig_{dataset}_image_auroc.png)", ""]

    tuned = fig_default_vs_tuned(df, OUT / "fig_default_vs_tuned.png")
    if tuned is not None:
        tuned.to_csv(OUT / "default_vs_tuned.csv", index=False)
        lines += ["## Alap vs. hangolt beállítás (teszt kép-AUROC)", "", md(tuned.set_index(["category", "method"])),
                  "", "![](fig_default_vs_tuned.png)", ""]
    hpo = fig_hpo_history(OUT / "fig_hpo_history.png")
    if len(hpo):
        hpo.to_csv(OUT / "hpo_summary.csv", index=False)
        lines += ["## Hiperparaméter-keresés (validációs cél)", "", hpo.to_markdown(index=False, floatfmt=".3f"), "",
                  "![](fig_hpo_history.png)", ""]

    ablations = df[~df["tag"].isin(["default", "tuned"])]
    if len(ablations):
        cols = ["dataset", "category", "method", "tag", "image_auroc", "pixel_auroc", "aupro", "fit_sec"]
        # az ablációk az alapbeállításból egyetlen paramétert változtatnak, ezért ahhoz hasonlítjuk őket
        ref = df[df["tag"] == "default"][cols[:3] + ["image_auroc"]].rename(columns={"image_auroc": "alap AUROC"})
        a = ablations[cols].merge(ref, on=["dataset", "category", "method"], how="left")
        a.to_csv(OUT / "ablations.csv", index=False)
        lines += ["## Ablációs kísérletek", "", a.to_markdown(index=False, floatfmt=".3f"), ""]

    fig_loss_curves(df, OUT / "fig_ae_loss.png")
    fig_speed(main_df, OUT / "fig_speed.png")
    for root in map(Path, args.root):
        for cat in sorted(main_df[main_df["dataset"] == root.name]["category"].unique()):
            fig_qualitative(main_df, root, cat, OUT / f"fig_maps_{root.name}_{cat}.png")
            ae = main_df[(main_df["dataset"] == root.name) & (main_df["category"] == cat)
                         & (main_df["method"] == "autoencoder")]
            if len(ae):
                fig_reconstructions(Path(ae.iloc[0]["dir"]), OUT / f"fig_recon_{root.name}_{cat}.png")
            lines += [f"![](fig_maps_{root.name}_{cat}.png)", ""]

    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"kész: {OUT / 'report.md'}")
    for dataset in sorted(main_df["dataset"].unique()):
        table = pivot(main_df[main_df["dataset"] == dataset], "image_auroc").round(3)
        print(f"\n{dataset} – teszt kép-AUROC:\n{table}")


if __name__ == "__main__":
    main()
