"""Step 5. Figures 1-5 and the two supplementary movies -> figures/.

usage: python code/make_figures.py [stimuli] [results]   (default: both)
Needs numpy, scipy, matplotlib and pillow; FlyVis is not required.
data/motion_input.npz holds the luminance actually given to the networks.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from common import (DATA, DIRECTIONS, FIGURES, GROUPS, LATTICE, SIZE, SNAKE, UNITS, pooled_spearman, spearman)

BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})
C = (SIZE - 1) / 2
GRAY = dict(cmap="gray", vmin=0, vmax=1)
ARROW = dict(arrowstyle="-|>", color=BLUE, lw=2.2)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def smooth_disk(levels, n=600):
    y, x = np.mgrid[:3 * n, :3 * n] - (3 * n - 1) / 2
    r, a = np.hypot(x, y) / (1.5 * n), np.degrees(np.arctan2(y, x)) % 360
    image = np.array(levels, float)[(a / (360 / len(levels))).astype(int) % len(levels)]
    image[(r > 1) | (r < 27.5 / 191)] = 255
    return image.reshape(n, 3, n, 3).mean((1, 3)) / 255


def figure1():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    back = SNAKE[::-1]
    for ax, levels, title in zip(axes, (SNAKE * UNITS, back * UNITS, (SNAKE + back) * (UNITS // 2)),
                                 ("Snake", "Mirror", "Static control")):
        ax.imshow(smooth_disk(levels), **GRAY)
        ax.set_title(title, fontsize=16)
        ax.axis("off")
    save(fig, "figure1.png")


def lattice_view(ax, values, size):
    dots = ax.scatter(LATTICE[:, 1], LATTICE[:, 0], c=values, s=size, marker="h", linewidths=0, **GRAY)
    ax.set(xlim=(-200, 200), ylim=(200, -200), aspect="equal")
    ax.axis("off")
    return dots


def figure2_and_movies():
    from make_real_motion import contrast, expand, rotate, translate
    with np.load(DATA / "motion_input.npz") as f:
        seen, noisy = f["speed2"], f["noise"]
    movie = translate(14, 2, 0)
    unit = np.array([np.cos(DIRECTIONS[0]), np.sin(DIRECTIONS[0])])
    start = np.array([130.0, 175.0])

    def displacement(ax, frame, origin):
        ax.plot(*(start - origin), "o", ms=5, mfc="none", mec=BLUE, mew=1.3)
        if frame:
            ax.annotate("", xy=start + 2 * frame * unit - origin, xytext=start - origin,
                        arrowprops=dict(ARROW, shrinkA=3, shrinkB=0))

    fig = plt.figure(figsize=(12, 10.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.2, 1])
    axes = top.subplots(2, 4)
    for j, frame in enumerate((0, 10, 20, 31)):
        axes[0, j].imshow(movie[frame], **GRAY)
        axes[0, j].axis("off")
        axes[0, j].set_title(f"{frame * 20} ms", fontsize=13)
        displacement(axes[0, j], frame, 0)
        lattice_view(axes[1, j], seen[frame], 38)
        displacement(axes[1, j], frame, C)
    for ax, text in zip(axes[:, 0], ("Movie", "Network input (721 points)")):
        ax.text(-0.06, 0.5, text, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=13)
    top.suptitle("A   Real motion at speed 2 (2 px per frame); arrows show the displacement from the start",
                 x=0.01, ha="left", fontsize=14)
    base = translate(14, 4, 0)
    examples = [("Fine", translate(6, 4, 0)[0], "t"), ("Coarse", translate(28, 4, 0)[0], "t"),
                ("Low contrast (0.1)", contrast(base[0], 0.1), "t"), ("With noise", None, "t"),
                ("Rotation", rotate(1, 1)[0], "r"), ("Expansion", expand(1, 1)[16], "e")]
    for ax, (title, image, kind) in zip(bottom.subplots(1, 6), examples):
        origin = C if image is None else 0
        if image is None:
            lattice_view(ax, noisy, 13)
        else:
            ax.imshow(image, **GRAY)
            ax.axis("off")
        ax.set_title(title, fontsize=12)
        polar = lambda deg, r: C + r * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        if kind == "t":
            ax.annotate("", xy=C + 55 * unit - origin, xytext=C - 55 * unit - origin, arrowprops=ARROW)
        elif kind == "r":
            for d in (0, 180):
                ax.annotate("", xy=polar(d + 50, 110), xytext=polar(d - 50, 110),
                            arrowprops=dict(ARROW, connectionstyle="arc3,rad=-.45"))
        else:
            for d in (45, 135, 225, 315):
                ax.annotate("", xy=polar(d, 140), xytext=polar(d, 50), arrowprops=ARROW)
    bottom.suptitle("B   Other real-motion conditions; arrows show the direction of motion", x=0.01, ha="left", fontsize=14)
    save(fig, "figure2.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
    image, dots = left.imshow(movie[0], **GRAY), lattice_view(right, seen[0], 24)
    left.axis("off")
    left.set_title("Movie (speed 2)")
    right.set_title("Network input")
    fig.suptitle("played at one fifth of the real speed", fontsize=10, color="#666666")
    FuncAnimation(fig, lambda k: (image.set_data(movie[k]), dots.set_array(seen[k])), frames=32).save(
        FIGURES / "movie1_real_motion.gif", writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)
    clips = [("Speed 1", translate(14, 1, 0)), ("Speed 4", base), ("Speed 8", translate(14, 8, 0)),
             ("Fine", translate(6, 4, 0)), ("Coarse", translate(28, 4, 0)), ("Low contrast (0.1)", contrast(base, 0.1)),
             ("Rotation", rotate(1, 1)), ("Expansion", expand(1, 1))]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6), layout="constrained")
    images = []
    for ax, (title, clip) in zip(axes.flat, clips):
        images.append(ax.imshow(clip[0], **GRAY))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("played at one fifth of the real speed", fontsize=10, color="#666666")
    FuncAnimation(fig, lambda k: [i.set_data(c[k]) for i, (_, c) in zip(images, clips)], frames=32).save(
        FIGURES / "movie2_conditions.gif", writer=PillowWriter(fps=10), dpi=70)
    plt.close(fig)


def result_figures():
    rows = list(csv.DictReader(open(DATA / "networks.csv")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    group = np.array([r["group"] for r in rows])
    sets = {g: np.where(group == g)[0] for g in GROUPS}
    snake = col("snake_rotation")
    illusion, control, accuracy = abs(snake), abs(col("control_response")), col("accuracy:speed2")

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True, layout="constrained")
    for j, (g, i) in enumerate(sets.items()):
        same = snake[i] > 0
        for ax, y, color in zip(axes[:, j], (illusion, control), (BLUE, ORANGE)):
            show = ~same if color == BLUE else np.ones(len(i), bool)
            ax.scatter(accuracy[i][show], y[i][show], s=38, c=color, edgecolors="#fff", linewidths=1,
                       label="illusion opposite to human" if color == BLUE else None)
            ax.text(0.03, 0.96, f"rank correlation {spearman(accuracy[i], y[i]):.2f}", transform=ax.transAxes, va="top")
            ax.grid(color="#efefef")
            ax.set_axisbelow(True)
        axes[0, j].scatter(accuracy[i][same], illusion[i][same], s=42, facecolors="#fff", edgecolors=INK,
                           linewidths=1.5, zorder=3, label="illusion as in human")
        axes[0, j].set_title(f"{g} ({len(i)} networks)", fontsize=13)
        axes[1, j].set_xlabel("Real-motion direction accuracy")
    axes[0, 0].set(xlim=(0.58, 0.93), ylabel="Snake: illusion magnitude")
    axes[1, 0].set_ylabel("Static control: response magnitude")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
    save(fig, "figure3.png")

    def forest(table, name, xlabel, size):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        n = len(table)
        for k, (_, pairs) in enumerate(table):
            for (value, ci), dy, color, marker, label in zip(pairs, (0.14, -0.14), (BLUE, ORANGE), "oD",
                                                             ("snake (illusion)", "static control")):
                y = n - 1 - k + dy
                ax.plot(ci, [y, y], color=color, lw=2.2, solid_capstyle="round")
                ax.scatter(value, y, s=70, c=color, marker=marker, edgecolors="#fff", zorder=3, label=None if k else label)
                ax.text(1.0, y, f"{value:.2f}", va="center", ha="right", fontsize=10.5)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_yticks(range(n), [t[0] for t in table][::-1], fontsize=12)
        ax.tick_params(axis="y", colors=INK, length=0)
        ax.set(xlim=(-0.25, 1.02), ylim=(-0.5, n - 0.5), xlabel=xlabel, xticks=np.arange(-0.2, 1, 0.2))
        ax.grid(axis="x", color="#efefef")
        ax.set_axisbelow(True)
        fig.legend(loc="outside upper right", ncols=2, frameon=False)
        save(fig, name)

    percentile = lambda v: np.percentile(v, [2.5, 97.5])
    table = []
    for g, key, label in (("Published", "accuracy:speed2", "speed 2"), ("Trained-1", "accuracy:fine", "fine pattern"),
                          ("Trained-2", "accuracy:speed2", "speed 2")):
        x, i = col(key), sets[g]
        draws = i[np.random.default_rng(0).integers(0, len(i), (5000, len(i)))]
        table.append((f"{g}\nselected: direction accuracy, {label}",
                      [(spearman(x[i], y[i]), percentile([spearman(x[d], y[d]) for d in draws])) for y in (illusion, control)]))
    forest(table, "figure4.png", "Rank correlation in the held-out group (bars: 95% CI)", (9.5, 3.9))

    rng, index_sets = np.random.default_rng(3), list(sets.values())
    resampled = [[rng.choice(i, len(i)) for i in index_sets] for _ in range(3000)]
    table = []
    for key, label in (("accuracy:speed2", "Direction accuracy, speed 2"), ("accuracy:fine", "Direction accuracy, fine pattern"),
                       ("accuracy:noise0.1", "Direction accuracy, with noise"),
                       ("accuracy:turn_back", "Direction accuracy, turning back"),
                       ("accuracy:rotation", "Direction accuracy, rotation"), ("gain:speed1", "Response gain, speed 1"),
                       ("gain:speed4", "Response gain, speed 4"),
                       ("false_response:stationary", "False response, stationary pattern"),
                       ("false_response:flicker", "False response, flicker")):
        x = col(key)
        table.append((label, [(pooled_spearman(x, y, index_sets), percentile([pooled_spearman(x, y, s) for s in resampled]))
                              for y in (illusion, control)]))
    forest(table, "figure5.png", "Rank correlation across 130 networks (bars: 95% CI)", (9.5, 7.2))


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["stimuli", "results"]
    if "stimuli" in parts:
        figure1()
        figure2_and_movies()
    if "results" in parts:
        result_figures()
