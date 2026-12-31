"""Step 2. Show every stimulus to the networks -> cache/<measurement>/<network>.npy.

usage: python code/run_networks.py MEASUREMENT [--part I N] [--device cuda] [--only NAME ...]
MEASUREMENT: motion   decoded flow for the 27 conditions            (27, 6, 2, 721)
             static4  decoded flow for the twelve four-level disks  (12, 2, 721)
             static3  decoded flow for the three-level disks and 30 shuffled ones (124, 2, 721)
             cells    T4/T5 activity for speeds 2 and 4 and the three-level disks (16, 8, 721)
             timestep decoded flow at 20-ms and 5-ms integration steps            (2, 21, 2, 721)
--part I N runs every N-th network starting at I, to share the work among processes.
"""
import argparse

import numpy as np

from common import CACHE, DT, NETWORKS, SIZE, FlyNetwork, four_level_disks, ring, three_level_disks, to_lattice

DISK_FRAMES, DISK_FROM = 12, 6      # disks: 240 ms, flow averaged over the last 120 ms
MOVIE_FROM, TURN_FROM = 12, 26      # movies: 640 ms, flow averaged from frame 13 (turn_back: last 6 frames)


def hold(images, frames=DISK_FRAMES):
    return np.repeat(to_lattice(images)[:, None], frames, 1)


def motion(fly, s):
    out = []
    for k, name in enumerate(s["names"]):
        out.append(fly.flow(s["X"][k])[:, TURN_FROM if name == "turn_back" else MOVIE_FROM:].mean(1))
    return np.stack(out)


def disks(fly, movie):
    return np.concatenate([fly.flow(movie[b:b + 4])[:, DISK_FROM:].mean(1) for b in range(0, len(movie), 4)])


def cells(fly, s):
    index = np.stack([fly.net.connectome.nodes.layer_index[a + b][:] for a in ("T4", "T5") for b in "abcd"])
    mean = lambda movie, start: fly.activity(movie)[:, start:].clamp(min=0).mean(1).cpu().numpy()[:, index]
    disk = mean(s["disks"], DISK_FROM)                      # first disk is uniform gray: the baseline
    return np.concatenate([mean(s["speed2"], MOVIE_FROM), mean(s["speed4"], MOVIE_FROM), disk[1:]]) - disk[:1]


def timestep(fly, s):
    out = []
    for k in (1, 4):                                         # 20-ms and 5-ms steps, same frame duration
        rows = []
        for b in range(0, len(s["X"]), 7):
            activity = fly.activity(np.repeat(s["X"][b:b + 7], k, 1), DT / k)[:, k - 1::k]
            rows.append(fly.decode(activity[:, 10:]).mean(1))
        out.append(np.concatenate(rows))
    return np.stack(out)


def stimuli(what):
    if what == "static4":
        return hold(four_level_disks())
    if what == "static3":
        return hold(three_level_disks())
    with np.load(CACHE / "real_motion.npz") as f:
        s = {k: f[k] for k in f}
    names = list(s["names"])
    if what == "motion":
        return s
    speed2, speed4 = s["X"][names.index("speed2")], s["X"][names.index("speed4")]
    if what == "cells":
        gray = [np.full((SIZE, SIZE), 0.5)]
        return dict(speed2=speed2, speed4=speed4,
                    disks=hold(gray + [ring(l * 24) for g in (48, 207) for l in ([0, g, 255], [255, g, 0])]))
    return dict(X=np.concatenate([hold(four_level_disks()[:9], 30), speed2[:, :30], speed4[:, :30]]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["motion", "static4", "static3", "cells", "timestep"])
    p.add_argument("--part", nargs=2, type=int, default=(0, 1))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only", nargs="*")
    p.add_argument("--out", default=str(CACHE))
    a = p.parse_args()
    from pathlib import Path
    folder = Path(a.out) / a.what
    folder.mkdir(parents=True, exist_ok=True)
    fly, s = FlyNetwork(a.device), stimuli(a.what)
    fly.torch.set_num_threads(a.threads)
    run = {"motion": motion, "static4": disks, "static3": disks, "cells": cells, "timestep": timestep}[a.what]
    for name in (a.only or NETWORKS)[a.part[0]::a.part[1]]:
        target = folder / f"{name}.npy"
        if not target.exists():
            fly.load(name)
            np.save(target, run(fly, s).astype("f4"))
            print(name, flush=True)
