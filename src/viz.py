import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHOD_COLORS = {"pca": "#2a78d6", "autoencoder": "#eb6834", "patchcore": "#1baf7a"}
INK = "#222"
INK_2 = "#555"
MUTED = "#999"
GRID = "#e0e0e0"
SURFACE = "#fafafa"


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
