"""Shared helpers: network list, stimuli, FlyVis wrappers and small statistics.

Every script is run from the repository root, for example `python code/paper_statistics.py`.
FlyVis and PyTorch are imported only inside the functions that need them, so the
statistics and the result figures run without FlyVis.
"""
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, CACHE = ROOT / "data", ROOT / "models", ROOT / "cache"
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

# ---------------------------------------------------------------- networks
# "pub00".."pub49": the 50 networks published with FlyVis (flow/0000/000-049).
# "seed1004"...: the 80 networks trained for this study; the name is the random seed.
GROUPS = {
    "Published": [f"pub{i:02d}" for i in range(50)],
    "Trained-1": [f"seed{1000 + i}" for i in [*range(4, 24), *range(44, 64)]],
    "Trained-2": [f"seed{1000 + i}" for i in [*range(24, 40), *range(64, 88)]],
}
NETWORKS = [name for names in GROUPS.values() for name in names]

DT = 0.02            # s, duration of one movie frame
SIZE = 382           # px, side of a stimulus frame
SETTLE = 1.0         # s, time for which a network settles on the first frame
DIRECTIONS = np.radians(np.arange(6) * 60 + 10)  # screen angle, clockwise from rightward

# ---------------------------------------------------------------- static disks
SNAKE = [0, 64, 255, 192]        # black, dark gray, white, light gray (clockwise)
UNITS = 12                       # four-level units per ring (30 deg each)
PHASES = np.array([0, 20, 40])   # start angles (deg)


def ring(levels, phase=0.0):
    """Disk with equal sectors of the given luminances (0-255), clockwise from the right."""
    y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
    r, angle = np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360
    sector = (((angle - phase) % 360) / (360 / len(levels))).astype(int) % len(levels)
    image = np.array(levels, float)[sector] / 255
    image[(r > SIZE / 2) | (r < 55 / 2)] = 1.0
    return image


def four_level_disks():
    """Twelve disks: for each phase, snake, mirror, control; then the control shifted by one unit."""
    forward, backward = SNAKE, SNAKE[::-1]
    disks = [ring(levels, p) for p in PHASES
             for levels in (forward * UNITS, backward * UNITS, (forward + backward) * (UNITS // 2))]
    return disks + [ring((backward + forward) * (UNITS // 2), p) for p in PHASES]


def three_level_disks(n_shuffled=30):
    """Black/gray/white disks (gray 48 or 207) and their mirrors, ordered and with shuffled sectors."""
    rng = np.random.default_rng(20261228)
    orders = [np.arange(72)] + [rng.permutation(72) for _ in range(n_shuffled)]
    disks = []
    for order in orders:
        for gray in (48, 207):
            levels = np.tile([0, gray, 255], 24)[order]
            disks += [ring(levels), ring(levels[::-1])]
    return disks


# ---------------------------------------------------------------- lattice and flow
LATTICE = np.load(DATA / "lattice.npy") if (DATA / "lattice.npy").exists() else None  # (721, 2): row, column (px)


def tangential(flow):
    """Clockwise component of flow fields shaped (..., 2, 721). FlyVis flow has y pointing up."""
    cy, cx = LATTICE.T
    return (-flow[..., 0, :] * cy - flow[..., 1, :] * cx) / np.maximum(np.hypot(cx, cy), 1)


def ring_mask(inner):
    r = np.hypot(*LATTICE.T)
    return (r >= inner * r.max()) & (r <= 0.98 * r.max())


RING4, RING3 = (ring_mask(0.35), ring_mask(0.14)) if LATTICE is not None else (None, None)


def unit_sign():
    """+1 where a control unit runs as in the snake, -1 where it runs as in the mirror; (3, 721)."""
    cy, cx = LATTICE.T
    angle = np.degrees(np.arctan2(cy, cx)) % 360
    return np.stack([1 - 2 * ((((angle - p) % 360) // 30).astype(int) % 2) for p in PHASES])


# ---------------------------------------------------------------- FlyVis
class FlyNetwork:
    """Loads any of the 130 networks and returns the decoded flow."""

    def __init__(self, device="cpu"):
        import logging
        import warnings
        warnings.filterwarnings("ignore")
        logging.disable(logging.WARNING)
        import torch
        from flyvis.network import NetworkView
        self.torch, self.view, self.device = torch, NetworkView, device
        view = NetworkView("flow/0000/000")
        self.net = view.init_network().to(device).eval()
        self.decoder = view.init_decoder()["flow"].to(device).eval()

    def load(self, name):
        if name.startswith("pub"):
            view = self.view(f"flow/0000/{int(name[3:]):03d}")
            self.net = view.init_network(network=self.net).to(self.device)
            self.decoder = view.init_decoder()["flow"].to(self.device).eval()
        else:
            from flyvis.utils.chkpt_utils import recover_decoder, recover_network
            state = self.torch.load(MODELS / f"{name}.pt", map_location=self.device, weights_only=True)
            recover_network(self.net, state)
            recover_decoder({"flow": self.decoder}, state)

    def activity(self, movie, dt=DT):
        """movie: (batch, frames, 721) luminance in 0-1. Returns activity of all cells."""
        x = self.torch.as_tensor(np.asarray(movie), dtype=self.torch.float32, device=self.device)[:, :, None]
        with self.torch.no_grad():
            return self.net.simulate(x, dt, initial_state=self.net.fade_in_state(SETTLE, dt, x[:, 0]))

    def decode(self, activity):
        with self.torch.no_grad():
            return self.decoder(activity).cpu().numpy()

    def flow(self, movie, dt=DT):
        return self.decode(self.activity(movie, dt))


def to_lattice(images):
    """Average the luminance of (n, SIZE, SIZE) images over the 721 hexagonal lattice points."""
    import torch
    from flyvis.datasets.rendering import BoxEye
    eye = BoxEye(extent=15, kernel_size=13)
    return eye(torch.tensor(np.asarray(images), dtype=torch.float32)[:, None]).reshape(len(images), -1).numpy()


def lattice_positions():
    from flyvis.datasets.rendering import BoxEye
    c = np.asarray(BoxEye(extent=15, kernel_size=13).receptor_centers).reshape(-1, 2).astype(float)
    return c - c.mean(0)


# ---------------------------------------------------------------- statistics
def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def partial_spearman(a, b, z):
    """Rank correlation of a and b after removing the linear effect of the ranks of z."""
    a, b, z = map(rankdata, (a, b, z))
    residual = lambda v: v - np.polyval(np.polyfit(z, v, 1), z)
    return np.corrcoef(residual(a), residual(b))[0, 1]


def centered_rank(v):
    return (rankdata(v) - (len(v) + 1) / 2) / len(v)


def pooled_spearman(a, b, index_sets):
    """Correlation of ranks taken within each group and then pooled over groups."""
    return np.corrcoef(np.concatenate([centered_rank(a[i]) for i in index_sets]),
                       np.concatenate([centered_rank(b[i]) for i in index_sets]))[0, 1]
