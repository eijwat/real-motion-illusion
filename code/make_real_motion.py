"""Step 1. Make the 27 test conditions (6 movies each) -> cache/real_motion.npz.

The moving patterns are random cloud-like textures: Gaussian-blurred white noise passed
through a logistic function. X: (condition, movie, frame, lattice point);
U, V: the true flow (px/frame; V positive downward; NaN where it is not scored).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from common import CACHE, DIRECTIONS, LATTICE, SIZE, to_lattice

T = 32
rng = np.random.default_rng(20261229)


def texture(blur):
    z = gaussian_filter(rng.normal(size=(700, 700)), blur, mode="wrap")
    return 1 / (1 + np.exp(-2 * (z - z.mean()) / z.std()))


TEXTURES = {blur: [texture(blur) for _ in range(6)] for blur in (6, 14, 28)}
Y, X = np.mgrid[:SIZE, :SIZE].astype(float)
C = (SIZE - 1) / 2
CY, CX = LATTICE.T
ONES = np.ones(len(CY))


def sample(tex, y, x):
    return map_coordinates(tex, [y, x], order=1, mode="grid-wrap")


def translate(blur, speed, k, position=None):
    position = np.arange(T) * speed if position is None else position
    a = DIRECTIONS[k]
    return np.stack([sample(TEXTURES[blur][k], Y - p * np.sin(a), X - p * np.cos(a)) for p in position])


def rotate(k, sign, w=4 / 150):
    out = []
    for f in range(T):
        a = -sign * w * f
        out.append(sample(TEXTURES[14][k], C + np.cos(a) * (Y - C) + np.sin(a) * (X - C),
                          C - np.sin(a) * (Y - C) + np.cos(a) * (X - C)))
    return np.stack(out)


def expand(k, sign, w=4 / 150):
    zoom = [np.exp(-sign * w * (f - T / 2)) for f in range(T)]
    return np.stack([sample(TEXTURES[14][k], C + z * (Y - C), C + z * (X - C)) for z in zoom])


def edge(a, sign):
    distance = (X - C) * np.cos(a) + (Y - C) * np.sin(a)
    front = lambda f: 1 / (1 + np.exp(np.clip((distance - (-200 + 12.5 * f)) / 4, -50, 50)))
    return np.stack([0.5 + sign * 0.5 * (front(f) - 0.5) for f in range(T)])


def linear(speed):
    return [(speed * np.cos(a) * ONES, speed * np.sin(a) * ONES) for a in DIRECTIONS]


def contrast(movie, c):
    return 0.5 + c * (movie - 0.5)


def main():
    movies, flows = {}, {}

    def add(name, m, uv):
        movies[name], flows[name] = m, uv

    for v in (0.25, 0.5, 1, 2, 4, 8, 16):
        add(f"speed{v}", [translate(14, v, k) for k in range(6)], linear(v))
    base = [translate(14, 4, k) for k in range(6)]
    for c in (0.05, 0.1, 0.2, 0.4):
        add(f"contrast{c}", [contrast(m, c) for m in base], linear(4))
    for q in (0.1, 0.3):
        add(f"luminance{q}", [m * q for m in base], linear(4))
    add("fine", [translate(6, 4, k) for k in range(6)], linear(4))
    add("coarse", [translate(28, 4, k) for k in range(6)], linear(4))
    add("slow_faint", [contrast(translate(14, 1, k), 0.2) for k in range(6)], linear(1))
    w, signs = 4 / 150, [1 if k % 2 else -1 for k in range(6)]
    add("rotation", [rotate(k, s) for k, s in enumerate(signs)], [(-s * w * CY, s * w * CX) for s in signs])
    add("expansion", [expand(k, s) for k, s in enumerate(signs)], [(s * w * CX, s * w * CY) for s in signs])
    inside, scored = np.hypot(Y - C, X - C) < 80, np.hypot(CY, CX) < 70
    add("small_patch", [np.where(inside, m, TEXTURES[14][(k + 1) % 6][:SIZE, :SIZE]) for k, m in enumerate(base)],
        [(np.where(scored, u, np.nan), np.where(scored, v, np.nan)) for u, v in linear(4)])
    add("bright_edge", [edge(a, 1) for a in DIRECTIONS], linear(12.5))
    add("dark_edge", [edge(a, -1) for a in DIRECTIONS], linear(12.5))
    flip = (-1.0) ** (np.arange(T) // 2)
    add("reverse_phi", [0.5 + (m - 0.5) * flip[:, None, None] for m in base], linear(4))
    path = np.where(np.arange(T) < 20, np.arange(T), 40 - np.arange(T)) * 4.0
    add("turn_back", [translate(14, 4, k, path) for k in range(6)], [(-u, -v) for u, v in linear(4)])
    wave = np.sin(2 * np.pi * 5 * np.arange(T) * 0.02)
    still = [TEXTURES[14][k][:SIZE, :SIZE] for k in range(6)]
    add("flicker", [0.5 + (m - 0.5) * wave[:, None, None] for m in still], linear(0))
    add("stationary", [np.repeat(m[None], T, 0) for m in still], linear(0))

    names = list(movies)
    lattice = np.stack([np.stack([to_lattice(m) for m in movies[n]]) for n in names])
    for q in (0.1, 0.3):  # white noise added at the lattice points
        noisy = lattice[names.index("speed4")] + q * rng.normal(size=lattice.shape[1:])
        lattice = np.concatenate([lattice, noisy[None]])
        names.append(f"noise{q}")
        flows[f"noise{q}"] = linear(4)
    U, V = (np.array([[uv[i] for uv in flows[n]] for n in names]) for i in (0, 1))
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / "real_motion.npz", X=lattice.astype("f4"), U=U, V=V, names=names)
    print(lattice.shape, names)


if __name__ == "__main__":
    main()
