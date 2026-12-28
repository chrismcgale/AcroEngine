"""Figure style of the repo: white background, serif text, thin black axes, Okabe-Ito colours."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from common import IMAGES  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# One colour and one name for each method in all figures.
COLOUR = {"pd": "#0072B2", "lqr": "#D55E00", "mpc": "#009E73"}
NAME = {"pd": "geometric PD", "lqr": "LQR", "mpc": "linear MPC"}
GREY = "#d9d9d9"
ERROR_MAP = LinearSegmentedColormap.from_list("error", ["#ffffff", "#9ecae1", "#08306b"])
ERROR_MAP.set_bad(GREY)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
        "svg.hashsalt": "quadarena",
    }
)


def save(figure, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    path = IMAGES / name
    meta = {"Date": None} if path.suffix == ".svg" else None
    figure.savefig(path, metadata=meta, dpi=200)
    plt.close(figure)
