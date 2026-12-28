"""The two animations: the arena (many drones on one track) and the gain map that fills in."""

import sys

import numpy as np
from common import IMAGES, RESULTS, load_json
from figures import AXIS_LABEL, draw_map, flights
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from PIL import Image
from style import COLOUR, ERROR_MAP, GREY, NAME, plt

from quadarena import sim
from quadarena.model import rotation
from quadarena.params import CONTROL_DT, Quad

QUAD = Quad()
FPS = 20
SPEED = 7.5  # m/s, peak reference speed of the arena
GLYPH = 1.8  # the drones are drawn larger than their true size
STAGGER = 0.07  # s between the starts of two wind seeds in the animation
TARGET = np.array([0.0, 0.0, 1.3])


def camera(points, azimuth=-72.0, elevation=38.0, distance=16.0):
    """Perspective projection of world points (..., 3) to the image plane."""
    a, e = np.radians(azimuth), np.radians(elevation)
    forward = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = points - (TARGET - distance * forward)
    return np.stack([relative @ right, relative @ up], -1) / (relative @ forward)[..., None]


def glyph() -> list:
    """Body-frame polylines of one drone: two arms and four rotor discs."""
    a = QUAD.arm / np.sqrt(2)
    rotors = np.array([[a, a, 0], [-a, -a, 0], [a, -a, 0], [-a, a, 0]])
    angle = np.linspace(0, 2 * np.pi, 11)
    disc = 0.065 * np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)
    return [rotors[:2], rotors[2:]] + [r + disc for r in rotors]


def save_webp(frames, name, hold=1.0):
    durations = [round(1000 / FPS)] * len(frames)
    durations[-1] = round(1000 * hold)
    path = IMAGES / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   quality=72, method=4)  # fmt: skip
    print(name, len(frames), "frames", round(path.stat().st_size / 1e6, 2), "MB")


def grab(figure):
    figure.canvas.draw()
    return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())


def arena():
    sc, out = flights(SPEED)
    steps = int(sc.steps[0])
    goal = sc.refs[0, : steps + 1, :3]
    parts = glyph()
    figure = plt.figure(figsize=(8.0, 4.0), dpi=120)
    ax = figure.add_axes([0, 0, 1, 0.92])
    ax.axis("off")
    ax.set_aspect("equal")
    floor = goal * [1, 1, 0]
    ax.plot(*camera(floor).T, color=GREY, lw=1.2)
    for x in np.arange(-4, 4.1, 1):
        ax.plot(*camera(np.array([[x, -2.5, 0], [x, 2.5, 0]])).T, color="#eeeeee", lw=0.6, zorder=0)
    for y in np.arange(-2.5, 2.6, 1.25):
        ax.plot(*camera(np.array([[-4, y, 0], [4, y, 0]])).T, color="#eeeeee", lw=0.6, zorder=0)
    ax.plot(*camera(goal).T, "k--", lw=0.8)
    ax.plot(*camera(np.array([[-4, -2.5, 0], [-3, -2.5, 0]])).T, color="black", lw=1.2)
    ax.text(*camera(np.array([-3.5, -2.85, 0])), "1 m", ha="center", fontsize=8)
    extent = camera(
        np.array([[x, y, z] for x in (-3.7, 3.7) for y in (-2.0, 2.0) for z in (0, 2.0)])
    )
    ax.set_xlim(extent[:, 0].min(), extent[:, 0].max())
    ax.set_ylim(extent[:, 1].min(), extent[:, 1].max())
    # One collection for all methods, in a fixed random order, so no colour is always on top.
    drones = LineCollection([], linewidths=0.8, alpha=0.5)
    trails = LineCollection([], linewidths=0.6, alpha=0.2)
    ax.add_collection(trails)
    ax.add_collection(drones)
    crosses, labels = {}, {}
    for i, method in enumerate(sim.METHODS):
        (crosses[method],) = ax.plot([], [], "x", color=COLOUR[method], ms=5, mew=0.9, alpha=0.8)
        labels[method] = figure.text(0.04 + 0.25 * i, 0.945, "", color=COLOUR[method], fontsize=11)
    clock = figure.text(0.98, 0.945, "", ha="right", fontsize=10)
    figure.text(0.5, 0.02, f"{SPEED:g} m/s peak reference, 30 wind seeds per method, gains retuned "
                f"at this speed. Seed i starts {STAGGER:g} i s later, at real speed; "
                f"drones drawn {GLYPH:g}x", ha="center", fontsize=8.5)  # fmt: skip
    count = len(out["pd"].fail_step)
    delay = np.round(STAGGER * np.arange(count) / CONTROL_DT).astype(int)
    order = np.random.default_rng(0).permutation(count * len(sim.METHODS))
    frames = []
    stride = int(round(1 / FPS / CONTROL_DT))
    end = steps + delay[-1]
    for k in [*range(0, end, stride), end]:
        local = np.clip(k - delay, 0, steps)  # own step of each seed
        lines, colours, tails = [], [], []
        for method in sim.METHODS:
            result = out[method]
            fail = result.fail_step
            alive = (fail < 0) | (fail > local)
            state = result.states[np.arange(count), local]
            rot = rotation(state[:, 6:10])
            position = state[:, :3]
            for i in range(count):
                if not alive[i] or k < delay[i]:
                    lines.append([])
                    tails.append([])
                else:
                    lines.append([camera(position[i] + GLYPH * part @ rot[i].T) for part in parts])
                    trail = result.states[i, max(local[i] - 25, 0) : local[i] + 1, :3]
                    tails.append(camera(trail))
                colours.append(COLOUR[method])
            lost = np.nonzero(~alive)[0]
            where = np.array([result.states[i, fail[i], :3] for i in lost]).reshape(-1, 3)
            points = camera(where)
            crosses[method].set_data(points[:, 0], points[:, 1])
            labels[method].set_text(f"{NAME[method]}: {count - len(lost)}/{count}")
        drones.set_segments([line for i in order for line in lines[i]])
        drones.set_color([colours[i] for i in order for _ in lines[i]])
        trails.set_segments([tails[i] for i in order if len(tails[i])])
        trails.set_color([colours[i] for i in order if len(tails[i])])
        clock.set_text(f"t = {k * CONTROL_DT:.1f} s")
        frames.append(grab(figure))
    plt.close(figure)
    save_webp(frames, "arena.webp", hold=1.6)


def gainmap():
    record = load_json("maps.json")
    data = np.load(RESULTS / "maps.npz")
    size = record["size"]
    order = np.random.default_rng(0).permutation(size * size)
    figure, axes = plt.subplots(1, 3, figsize=(8.0, 3.2), dpi=110)
    figure.subplots_adjust(left=0.075, right=0.89, bottom=0.2, top=0.85, wspace=0.45)
    meshes = {}
    blank = np.full((size, size), np.nan)
    for ax, method in zip(axes, sim.METHODS, strict=True):
        meshes[method] = draw_map(ax, method, data, blank + 1.0)
        ax.set_title(NAME[method], color=COLOUR[method], fontsize=10)
        ax.set(xlabel=AXIS_LABEL[method][0], ylabel=AXIS_LABEL[method][1])
    # White marks a cell without a result, grey a cell that did not fly.
    cmap = ERROR_MAP.copy()
    cmap.set_bad(GREY)
    bar = figure.colorbar(meshes["mpc"], cax=figure.add_axes([0.91, 0.2, 0.012, 0.65]))
    bar.set_label("RMS error [cm]")
    counter = figure.text(0.5, 0.955, "", ha="center", fontsize=10)
    seconds = ", ".join(f"{NAME[m]} {record[m]['simulate_s']:.1f} s" for m in sim.METHODS)
    figure.text(0.5, 0.025, f"cells in random order, not in real time. GPU time of each full map: "
                f"{seconds}", ha="center", fontsize=8.5)  # fmt: skip
    figure.legend(handles=[Line2D([], [], color=GREY, marker="s", ls="", label="did not fly")],
                  loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=8)  # fmt: skip
    frames = []
    total = size * size
    for count in np.unique((total * np.linspace(0, 1, 6 * FPS) ** 1.6).astype(int)):
        shown = np.zeros(total, bool)
        shown[order[:count]] = True
        for method in sim.METHODS:
            values = data[f"{method}_rms"].ravel() * 100
            face = cmap(meshes[method].norm(np.clip(values, 1, 100)))
            face[~np.isfinite(values)] = (0.851, 0.851, 0.851, 1.0)
            face[~shown] = (1, 1, 1, 1)
            meshes[method].set_array(None)
            meshes[method].set_facecolor(face)
        counter.set_text(f"gain sets simulated: {3 * count:,} of {3 * total:,} "
                         f"at {record['speed']:g} m/s, 2 wind seeds each")  # fmt: skip
        frames.append(grab(figure))
    plt.close(figure)
    save_webp(frames, "gainmap.webp", hold=2.5)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["arena", "gainmap"]:
        {"arena": arena, "gainmap": gainmap}[name]()
