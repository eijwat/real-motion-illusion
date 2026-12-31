"""Step 3. Reduce the network outputs in cache/ to the tables used in the paper.

Writes data/networks.csv (one row per network), data/shuffled_disks.csv and
data/static_flow.npz. Column definitions are in data/README.md.
"""
import csv

import numpy as np

from common import (CACHE, DATA, DIRECTIONS, GROUPS, MODELS, NETWORKS, RING3, RING4, tangential, unit_sign)

with np.load(CACHE / "real_motion.npz") as f:
    CONDITIONS, U, V = [str(n) for n in f["names"]], f["U"], f["V"]
FALSE_RESPONSE = ("flicker", "stationary")          # no true motion: any decoded flow is false


def motion_indices(flow):
    """Accuracy, gain or false response for each condition. flow: (27, 6, 2, 721)."""
    x, y, out = flow[:, :, 0], -flow[:, :, 1], {}
    for k, name in enumerate(CONDITIONS):
        if name in FALSE_RESPONSE:
            out[f"false_response:{name}"] = np.hypot(x[k], y[k]).mean()
            continue
        scored = ~np.isnan(U[k])
        u, v, a, b = (np.where(scored, z, 0) for z in (U[k], V[k], x[k], y[k]))
        dot, true = (a * u + b * v).sum(1), (u ** 2 + v ** 2).sum(1)
        out[f"gain:{name}"] = (dot / true).mean()
        out[f"accuracy:{name}"] = (dot / np.sqrt((a ** 2 + b ** 2).sum(1) * true)).mean()
    reference = out["gain:speed4"]
    ratios = {f"relative_{k}": v / reference for k, v in out.items()
              if k.startswith(("gain", "false")) and k != "gain:speed4"}
    return {**out, **ratios}


def uniformity(z):
    """Length of the mean flow vector over the RMS flow; z: complex flow (movies, 721)."""
    return (abs(z.mean(1)) / np.sqrt((abs(z) ** 2).mean(1))).mean()


def mean_direction(z):
    """Cosine between the direction of the mean flow and the true direction."""
    return np.cos(np.angle(z.mean(1) * np.exp(-1j * DIRECTIONS))).mean()


def three_level_rotation(flow):
    """Rotation for the light-gray minus the dark-gray disk, halved; one value per sector order."""
    t = tangential(flow)[:, RING3].mean(1).reshape(-1, 2, 2)   # order, gray level, (disk, mirror)
    a = (t[:, :, 0] - t[:, :, 1]) / 2
    return (a[:, 1] - a[:, 0]) / 2


def four_level_rotation(flow):
    """Signed snake and control responses from the first nine disks (clockwise positive)."""
    t = tangential(flow[:9]).reshape(3, 3, 721)
    snake = (t[:, 0] - t[:, 1])[:, RING4].mean() / 2
    return snake, (t[:, 2] * unit_sign())[:, RING4].mean()


def cell_indices(r):
    """Linear read-out of flow from T4a-d and T5a-d. r: (16, 8, 721)."""
    speed2, speed4, disks = r[:6].astype(float), r[6:12].astype(float), r[12:].astype(float)
    X = np.concatenate([m.T for m in speed4])
    Y = np.repeat(np.exp(1j * DIRECTIONS), 721)
    G = X.T @ X
    weights = np.linalg.solve(G + 1e-4 * np.trace(G) / 8 * np.eye(8), X.T @ Y)
    z = np.stack([m.T @ weights for m in speed2])
    g = np.stack([m.T @ weights for m in disks])
    rotation = three_level_rotation(np.stack([g.real, -g.imag], 1))[0]
    return uniformity(z), mean_direction(z), rotation


def timestep_indices(r):
    """Snake response and mean accuracy for speeds 2 and 4, for each integration step."""
    out = []
    for flow in r.astype(float):
        snake = (lambda t: (t[:, 0] - t[:, 1])[:, RING4].mean() / 2)(tangential(flow[:9]).reshape(3, 3, 721))
        z = (flow[9:, 0] - 1j * flow[9:, 1]).reshape(2, 6, 721)
        true = np.exp(1j * DIRECTIONS)[None, :, None]
        out += [snake, ((z * true.conj()).real.sum(2) / np.sqrt((abs(z) ** 2).sum(2) * 721)).mean()]
    return out


def main():
    loss = {r["network"]: float(r["validation_loss"]) for r in csv.DictReader(open(MODELS / "index.csv"))}
    loss.update({n: i for i, n in enumerate(GROUPS["Published"])})
    rows, shuffled, static = [], [], []
    for group, names in GROUPS.items():
        for name in names:
            motion = np.load(CACHE / "motion" / f"{name}.npy").astype(float)
            four = np.load(CACHE / "static4" / f"{name}.npy").astype(float)
            three = three_level_rotation(np.load(CACHE / "static3" / f"{name}.npy").astype(float))
            snake, control = four_level_rotation(four)
            speed2 = motion[CONDITIONS.index("speed2")]
            z = speed2[:, 0] - 1j * speed2[:, 1]
            cell = cell_indices(np.load(CACHE / "cells" / f"{name}.npy"))
            step = timestep_indices(np.load(CACHE / "timestep" / f"{name}.npy"))
            row = dict(group=group, network=name, snake_rotation=snake, control_response=control,
                       three_level_rotation=three[0], uniformity_speed2=uniformity(z),
                       mean_direction_speed2=mean_direction(z), cell_uniformity=cell[0],
                       cell_mean_direction=cell[1], cell_three_level_rotation=cell[2],
                       snake_rotation_20ms=step[0], accuracy_20ms=step[1],
                       snake_rotation_5ms=step[2], accuracy_5ms=step[3], **motion_indices(motion))
            row["validation_error"] = loss[name]
            rows.append(row)
            static.append(four.astype("f4"))
            if len(three) > 1:
                shuffled.append([name, *three[1:]])
    show = lambda v: v if isinstance(v, str) else f"{v:.7g}"
    with open(DATA / "networks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerows([[show(v) for v in r.values()] for r in rows])
    with open(DATA / "shuffled_disks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network"] + [f"order{i:02d}" for i in range(1, len(shuffled[0]))])
        w.writerows([[show(v) for v in r] for r in shuffled])
    np.savez_compressed(DATA / "static_flow.npz", flow=np.stack(static), network=NETWORKS)
    print(len(rows), "networks,", len(rows[0]), "columns;", len(shuffled), "networks with shuffled disks")


if __name__ == "__main__":
    main()
