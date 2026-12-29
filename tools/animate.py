"""The two animations: the arena (many drones on one track) and the gain maps against speed."""

import sys

import numpy as np
from common import IMAGES, RESULTS, load_json
from figures import AXIS_LABEL, draw_map, flights, one_lap
from matplotlib.collections import LineCollection
from PIL import Image
from style import COLOUR, GREY, NAME, plt

from acro import sim
from acro.model import rotation
from acro.params import CONTROL_DT, Quad

QUAD = Quad()
FPS = 20
SPEED = 7.5  # m/s, peak reference speed of the arena
GLYPH = 1.6  # the drones are drawn larger than their true size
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


def draw_track(ax):
    """Floor grid, the track and its shadow on the floor, and a 1 m bar."""
    lap = one_lap()
    ax.plot(*camera(lap * [1, 1, 0]).T, color=GREY, lw=1.0)
    for x in np.arange(-4, 4.1, 1):
        line = np.array([[x, -2.5, 0], [x, 2.5, 0]])
        ax.plot(*camera(line).T, color="#eeeeee", lw=0.6, zorder=0)
    for y in np.arange(-2.5, 2.6, 1.25):
        line = np.array([[-4, y, 0], [4, y, 0]])
        ax.plot(*camera(line).T, color="#eeeeee", lw=0.6, zorder=0)
    ax.plot(*camera(lap).T, "k--", lw=0.7)
    ax.plot(*camera(np.array([[-4, -2.5, 0], [-3, -2.5, 0]])).T, color="black", lw=1.2)
    ax.text(*camera(np.array([-3.5, -2.95, 0])), "1 m", ha="center", fontsize=8)
    extent = camera(
        np.array([[x, y, z] for x in (-3.9, 3.9) for y in (-2.4, 2.2) for z in (0, 2.1)])
    )
    ax.set_xlim(extent[:, 0].min(), extent[:, 0].max())
    ax.set_ylim(extent[:, 1].min(), extent[:, 1].max())


def arena():
    """One panel for each method, the same 30 wind seeds in each."""
    sc, out = flights(SPEED)
    steps = int(sc.steps[0])
    parts = glyph()
    figure = plt.figure(figsize=(6.0, 7.6), dpi=110)
    drones, trails, crosses, labels = {}, {}, {}, {}
    for row, method in enumerate(sim.METHODS):
        ax = figure.add_axes([0, 0.67 - 0.315 * row, 1, 0.3])
        ax.axis("off")
        ax.set_aspect("equal")
        draw_track(ax)
        trails[method] = LineCollection([], linewidths=0.6, alpha=0.3, colors=COLOUR[method])
        drones[method] = LineCollection([], linewidths=0.8, alpha=0.75, colors=COLOUR[method])
        ax.add_collection(trails[method])
        ax.add_collection(drones[method])
        (crosses[method],) = ax.plot([], [], "x", color="black", ms=5, mew=0.9)
        labels[method] = figure.text(
            0.02, 0.955 - 0.315 * row, "", color=COLOUR[method], fontsize=11
        )
    clock = figure.text(0.98, 0.977, "", ha="right", fontsize=10)
    count = len(out["pd"].fail_step)
    note = (
        f"{SPEED:g} m/s peak reference, {count} wind seeds, gains tuned for this speed.\n"
        f"Real speed. Seed i starts {STAGGER:g} i s late. Drones drawn {GLYPH:g}x.\n"
        "A cross marks where a drone is 1 m from the reference."
    )
    figure.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=8.5)
    delay = np.round(STAGGER * np.arange(count) / CONTROL_DT).astype(int)
    frames = []
    stride = int(round(1 / FPS / CONTROL_DT))
    end = steps + delay[-1]
    for k in [*range(0, end, stride), end]:
        local = np.clip(k - delay, 0, steps)  # own step of each seed
        for method in sim.METHODS:
            result = out[method]
            fail = result.fail_step
            lost = (fail >= 0) & (fail <= local)
            state = result.states[np.arange(count), local]
            rot = rotation(state[:, 6:10])
            lines, tails = [], []
            for i in np.nonzero(~lost & (k >= delay))[0]:
                lines += [camera(state[i, :3] + GLYPH * part @ rot[i].T) for part in parts]
                tails.append(camera(result.states[i, max(local[i] - 25, 0) : local[i] + 1, :3]))
            drones[method].set_segments(lines)
            trails[method].set_segments(tails)
            where = np.array([result.states[i, fail[i], :3] for i in np.nonzero(lost)[0]])
            points = camera(where.reshape(-1, 3))
            crosses[method].set_data(points[:, 0], points[:, 1])
            word = "passed" if k == end else "on track"
            labels[method].set_text(f"{NAME[method]}: {count - lost.sum()}/{count} {word}")
        clock.set_text(f"t = {k * CONTROL_DT:.1f} s")
        frames.append(grab(figure))
    plt.close(figure)
    save_webp(frames, "arena.webp", hold=1.8)


def gainmap():
    """The gain maps at each tuning speed: the set of gains that fly shrinks."""
    record = load_json("maps.json")
    data = np.load(RESULTS / "maps.npz")
    figure, axes = plt.subplots(1, 3, figsize=(8.0, 3.2), dpi=110)
    figure.subplots_adjust(left=0.075, right=0.89, bottom=0.2, top=0.82, wspace=0.45)
    frames, durations = [], []
    meshes = {}
    for ax, method in zip(axes, sim.METHODS, strict=True):
        meshes[method] = draw_map(ax, method, data, data[f"{method}_rms"][0])
        ax.set(xlabel=AXIS_LABEL[method][0], ylabel=AXIS_LABEL[method][1])
    bar = figure.colorbar(meshes["mpc"], cax=figure.add_axes([0.91, 0.2, 0.012, 0.62]))
    bar.set_label("RMS error [cm]")
    counter = figure.text(0.5, 0.94, "", ha="center", fontsize=10.5)
    figure.text(0.5, 0.025, f"{record['size']} x {record['size']} gain sets in each map, 2 wind "
                "seeds each. Grey: did not fly.", ha="center", fontsize=8.5)  # fmt: skip
    for index, speed in enumerate(record["speeds"]):
        for ax, method in zip(axes, sim.METHODS, strict=True):
            values = data[f"{method}_rms"][index] * 100
            meshes[method].set_array(np.ma.masked_invalid(values))
            share = record[method]["stable_share"][index]
            ax.set_title(f"{NAME[method]}: {share:.0%} fly", color=COLOUR[method], fontsize=10)
        counter.set_text(f"peak reference speed {speed:g} m/s")
        frames.append(grab(figure))
        durations.append(1000)
    plt.close(figure)
    durations[-1] = 2500
    path = IMAGES / "gainmap.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   quality=85, method=4)  # fmt: skip
    print(path.name, len(frames), "frames", round(path.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["arena", "gainmap"]:
        {"arena": arena, "gainmap": gainmap}[name]()
