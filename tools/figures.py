"""Static figures from the files in docs/results and from new runs of the simulator."""

import sys

import numpy as np
from common import RANGES, RESULTS, load_json
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from study import MAP_AXES, TUNE_SPEEDS
from style import COLOUR, ERROR_MAP, GREY, NAME, plt, save

from quadarena import reference, sim
from quadarena.params import Quad

QUAD = Quad()
METHODS = sim.METHODS


def method_legend(figure, extra=(), y=-0.02, ncol=None):
    handles = [Line2D([], [], color=COLOUR[m], lw=1.6, label=NAME[m]) for m in METHODS]
    handles += list(extra)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
                  ncol=ncol or len(handles))  # fmt: skip


def speed():
    test = load_json("test.json")["methods"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    figure.subplots_adjust(wspace=0.28)
    for method in METHODS:
        for key, style, marker in (("retuned", "-", "o"), ("fixed_6", "--", None)):
            entry = test[method][key]
            v = np.array(entry["speeds"])
            axes[0].plot(v, entry["success"], style, color=COLOUR[method], marker=marker, ms=3)
            err = np.array([np.nan if e is None else e for e in entry["rms_median"]]) * 100
            axes[1].plot(v, err, style, color=COLOUR[method], marker=marker, ms=3)
    axes[0].set(xlabel="peak reference speed [m/s]", ylabel="share of runs that succeed",
                ylim=(-0.03, 1.03), title="(a) success")  # fmt: skip
    axes[1].set(xlabel="peak reference speed [m/s]", ylabel="median RMS error [cm]", yscale="log",
                title="(b) error of the runs that succeed")  # fmt: skip
    for ax in axes:
        ax.set_xlim(2.8, 8.1)
        ax.axvline(reference_limit(), color="black", ls=":", lw=0.9)
    method_legend(figure, [
        Line2D([], [], color="black", ls="-", marker="o", ms=3, label="retuned at each speed"),
        Line2D([], [], color="black", ls="--", label="one gain set, tuned at 6 m/s"),
        Line2D([], [], color="black", ls=":", label="reference needs more than 4 N"),
    ], y=-0.06, ncol=3)  # fmt: skip
    save(figure, "speed.svg")


def reference_limit() -> float:
    """Peak speed at which the reference itself needs the maximum rotor thrust."""
    low, high = 5.0, 10.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        peak = reference.table(QUAD, mid)[:, reference.THRUST].max()
        low, high = (mid, high) if peak < QUAD.thrust_max else (low, mid)
    return low


def draw_map(ax, method, data, rms=None):
    """One gain map. Returns the image."""
    rms = data[f"{method}_rms"] if rms is None else rms
    x, y = data[f"{method}_x"], data[f"{method}_y"]
    image = ax.pcolormesh(x, y, np.ma.masked_invalid(rms * 100), cmap=ERROR_MAP,
                          norm=LogNorm(1, 100), shading="nearest", rasterized=True)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    return image


AXIS_LABEL = {
    "pd": (r"position frequency $\omega_p$ [rad/s]", r"attitude frequency $\omega_a$ [rad/s]"),
    "lqr": (r"position weight $q_p$", r"thrust weight $r$"),
}
AXIS_LABEL["mpc"] = AXIS_LABEL["lqr"]


def maps():
    record = load_json("maps.json")
    data = np.load(RESULTS / "maps.npz")
    figure, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    figure.subplots_adjust(wspace=0.42)
    for ax, method, letter in zip(axes, METHODS, "abc", strict=True):
        image = draw_map(ax, method, data)
        share = record[method]["stable_share"]
        ax.set_title(f"({letter}) {NAME[method]}: {share:.0%} fly", color=COLOUR[method])
        ax.set(xlabel=AXIS_LABEL[method][0], ylabel=AXIS_LABEL[method][1])
    bar = figure.colorbar(image, ax=axes, shrink=0.9, pad=0.02, aspect=25)
    bar.set_label("RMS error [cm]")
    figure.text(0.5, -0.13, "grey: the flight left the 1 m tube in at least one of 2 wind seeds",
                ha="center")  # fmt: skip
    save(figure, "maps.png")


def stability():
    tuned = load_json("tune.json")["methods"]
    paired = load_json("check.json")["paired_screen"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    figure.subplots_adjust(wspace=0.3)
    for method in METHODS:
        axes[0].plot(TUNE_SPEEDS, np.array(tuned[method]["stable_share"]) * 100,
                     marker="o", ms=3, color=COLOUR[method])  # fmt: skip
    axes[0].set(xlabel="peak reference speed [m/s]", ylabel="gain sets that fly [%]",
                title="(a) share of 4096 gain sets", ylim=(0, None))  # fmt: skip
    v = np.array(paired["speeds"])
    axes[1].plot(v, paired["mpc_only"], marker="o", ms=3, color=COLOUR["mpc"])
    axes[1].plot(v, paired["lqr_only"], marker="o", ms=3, color=COLOUR["lqr"])
    axes[1].set(xlabel="peak reference speed [m/s]", ylabel="gain sets", ylim=(0, None),
                title="(b) same weights: only one of LQR and MPC flies")  # fmt: skip
    method_legend(figure, y=-0.07)
    save(figure, "stability.svg")


def flights(speed_value, seeds=tuple(range(100, 130))):
    """Retuned gains of each method at one tuning speed, on the test seeds, with traces."""
    tuned = load_json("tune.json")["methods"]
    sc = sim.scenarios(QUAD, [speed_value], seeds)
    out = {}
    for method in METHODS:
        theta = np.array([tuned[method]["best"][TUNE_SPEEDS.index(speed_value)]["theta"]])
        gains = sim.make_gains(QUAD, method, theta).take(np.zeros(len(seeds), int))
        out[method] = sim.run(QUAD, gains, sc, 0, np.arange(len(seeds)), trace=True)
    return sc, out


def paths():
    speeds = (4.0, 6.0, 7.5)
    figure, axes = plt.subplots(3, 3, figsize=(7.2, 5.0), sharex=True, sharey=True)
    figure.subplots_adjust(wspace=0.08, hspace=0.22)
    for column, speed_value in enumerate(speeds):
        sc, out = flights(speed_value)
        goal = sc.refs[0, :, :3]
        for row, method in enumerate(METHODS):
            ax, result = axes[row, column], out[method]
            for i, fail in enumerate(result.fail_step):
                end = fail + 1 if fail >= 0 else len(goal)
                path = result.states[i, :end, :3]
                ax.plot(path[:, 0], path[:, 1], color=COLOUR[method], lw=0.5, alpha=0.35)
                if fail >= 0:
                    ax.plot(*path[-1, :2], "x", color="black", ms=3, mew=0.7)
            ax.plot(goal[:, 0], goal[:, 1], "k--", lw=0.7)
            ok = int((result.fail_step < 0).sum())
            ax.set_title(f"{NAME[method]}, {speed_value:g} m/s: {ok}/{len(result.rms)}",
                         color=COLOUR[method])  # fmt: skip
            ax.set_aspect("equal")
    for ax in axes[-1]:
        ax.set_xlabel("x [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [m]")
    figure.legend(handles=[
        Line2D([], [], color="black", ls="--", label="reference"),
        Line2D([], [], color="black", ls="", marker="x", ms=4, label="1 m from the reference"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=2)  # fmt: skip
    save(figure, "paths.png")


def box(ax, x, y, w, h, text, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fill, ec="black", lw=0.7))  # fmt: skip
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.4)


def arrow(ax, points, label="", at=None):
    for a, b in zip(points[:-2], points[1:-1], strict=True):
        ax.plot(*zip(a, b, strict=True), color="black", lw=0.7)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=8,
                                 color="black", lw=0.7, shrinkA=0, shrinkB=0))  # fmt: skip
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=8)


def loop():
    """Diagram of the closed loop."""
    figure, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.set(xlim=(0, 100), ylim=(0, 33))
    ax.axis("off")
    box(ax, 0, 19, 14, 10, "reference\nfigure-eight", GREY)
    for i, method in enumerate(METHODS):
        y = 25.5 - 6.5 * i
        label = {"pd": "geometric PD", "lqr": "LQR", "mpc": "MPC, rotor limits"}[method]
        box(ax, 23, y, 19, 5.5, label)
        ax.plot([23.6, 23.6], [y + 1, y + 4.5], color=COLOUR[method], lw=2.5)
    box(ax, 51, 19, 14, 10, "rotor limit\n0.05 to 4 N")
    box(ax, 71, 19, 12, 10, "motor lag\n33 ms")
    box(ax, 87, 19, 13, 10, "rigid body\nand drag")
    box(ax, 87, 2, 13, 8, "wind", GREY)
    arrow(ax, [(14, 24), (22.5, 24)], "p, v, a,\nR, $\\omega$, f", (18.3, 28))
    arrow(ax, [(42.5, 21.75), (50.5, 21.75)], "f", (46.5, 23.2))
    arrow(ax, [(65, 24), (70.5, 24)])
    arrow(ax, [(83, 24), (86.5, 24)])
    arrow(ax, [(93.5, 10), (93.5, 18.5)])
    arrow(ax, [(97, 29), (97, 32.5), (32.5, 32.5), (32.5, 31.5)], "full state, 100 Hz",
          (68, 30.8))  # fmt: skip
    ax.text(32.5, 8.5, "one of three", ha="center", fontsize=8)
    ax.text(58, 16, "changes PD and LQR commands;\nMPC keeps the limits itself", ha="center", fontsize=8,
            va="top")  # fmt: skip
    save(figure, "loop.svg")


FIGURES = {"loop": loop, "speed": speed, "maps": maps, "stability": stability, "paths": paths}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
