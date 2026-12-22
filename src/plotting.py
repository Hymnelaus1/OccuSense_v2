"""One plot style for the report and the slides."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import FIGURES

CLASS_COLORS = ["#9aa5b1", "#4c78a8", "#f58518", "#e45756"]
BLUE, ORANGE, GREY = "#4c78a8", "#f58518", "#9aa5b1"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=220)
    plt.close(fig)
