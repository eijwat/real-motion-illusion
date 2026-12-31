"""Step 4. Every number reported in the paper, from data/ only -> results/statistics.txt.

Needs numpy and scipy only; takes about a minute. FlyVis is not required.
Also writes results/all_indices.csv, the correlations of all 79 indices (Table S3).
"""
import csv

import numpy as np
from scipy.stats import rankdata, spearmanr

from common import (centered_rank, DATA, GROUPS, RESULTS, RING4, centered_rank, partial_spearman, pooled_spearman, spearman, tangential, unit_sign)

N_BOOT = 5000
lines = []


def say(*parts):
    lines.append(" ".join(str(p) for p in parts))
    print(lines[-1])


def head(title):
    say("\n== " + title)


def p2(v):
    return f"{v:.2f}".replace("-0.00", "0.00")


def interval(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return f"[{p2(lo)}, {p2(hi)}]"


# ---------------------------------------------------------------- data
rows = list(csv.DictReader(open(DATA / "networks.csv")))
group = np.array([r["group"] for r in rows])
D = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in ("group", "network")}
KEYS = list(D)
INDICES = KEYS[KEYS.index("accuracy_5ms") + 1:]        # the 79 functional indices
IX = {g: np.where(group == g)[0] for g in GROUPS}
SETS = list(IX.values())
illusion, control = abs(D["snake_rotation"]), abs(D["control_response"])
illusion3 = abs(D["three_level_rotation"])
MAIN = "accuracy:speed2"
accuracy = D[MAIN]
matrix = np.stack([D[k] for k in INDICES], 1)


def boot(n, seed=0, size=N_BOOT):
    return np.random.default_rng(seed).integers(0, n, (size, n))


def row_corr(x, y):
    """Pearson correlation of matching rows."""
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))


def boot_corr(a, b, j):
    """Spearman correlation for each row of resampled positions j."""
    return row_corr(rankdata(a[j], axis=1), rankdata(b[j], axis=1))


def corr_ci(a, b):
    return f"{p2(spearman(a, b))} {interval(boot_corr(a, b, boot(len(a))))}"


def correlations(i, y):
    z = lambda X: (X - X.mean(0)) / X.std(0)
    R = np.apply_along_axis(rankdata, 0, matrix[i])
    return z(R), z(rankdata(y[i])[:, None])[:, 0]


def scan(i, y, seed, size=10000):
    """Strongest of the 79 correlations, with a permutation p value for the maximum."""
    X, v = correlations(i, y)
    r = X.T @ v / len(i)
    rng = np.random.default_rng(seed)
    largest = np.array([abs(X.T @ rng.permutation(v)).max() / len(i) for _ in range(size)])
    count = int((largest >= abs(r).max() - 1e-12).sum())
    best = int(abs(r).argmax())
    return INDICES[best], r[best], count, size, np.quantile(largest, 0.95), int((abs(r) >= abs(r[INDICES.index(MAIN)])).sum())


head("Networks and indices")
say("networks", {g: len(i) for g, i in IX.items()}, "| indices", len(INDICES))
for g, i in IX.items():
    say(g, "median accuracy (speed 2)", p2(np.median(accuracy[i])), "median illusion magnitude", f"{np.median(illusion[i]):.3f}")

# ---------------------------------------------------------------- stage 1
head("Stage 1, exploration: three-level disks, 79 indices")
for g in ("Published", "Trained-1"):
    i = IX[g]
    best, r, count, size, chance, _ = scan(i, illusion3, 1)
    say(g, "strongest index", best, corr_ci(D[best][i], illusion3[i]), f"| permutations reaching the maximum: {count}/{size}",
        "| 95% point of the chance maximum", p2(chance))
head("Stage 1, confirmation in Trained-2 (criterion fixed beforehand: at least 0.31)")
i = IX["Trained-2"]
say("accuracy (speed 2) vs three-level illusion", corr_ci(accuracy[i], illusion3[i]))
say("validation error partialled out", p2(partial_spearman(accuracy[i], illusion3[i], D["validation_error"][i])))
best20 = i[np.argsort(D["validation_error"][i])[:20]]
r = spearmanr(accuracy[best20], illusion3[best20])
say("20 networks with the lowest validation error (criterion 0.44):", p2(r.statistic), f"p = {r.pvalue:.2f}")
for name in ("uniformity_speed2", "mean_direction_speed2"):
    r = spearmanr(D[name][i], illusion3[i])
    say(name, p2(r.statistic), f"p = {r.pvalue:.4f}")
say("median mean-direction cosine", {g: p2(np.median(D["mean_direction_speed2"][k])) for g, k in IX.items()})
head("Disks with shuffled sectors, Trained-2")
table = {r["network"]: r for r in csv.DictReader(open(DATA / "shuffled_disks.csv"))}
S = np.array([[float(table[rows[k]["network"]][f"order{m:02d}"]) for m in range(1, 31)] for k in i])
mean10 = abs(S[:, :10]).mean(1)
say("mean of the first 10 orders", corr_ci(accuracy[i], mean10), "| ordered minus shuffled",
    interval(boot_corr(accuracy[i], illusion3[i], boot(len(i))) - boot_corr(accuracy[i], mean10, boot(len(i)))))
single = np.array([spearman(accuracy[i], abs(S[:, m])) for m in range(30)])
say("rank of the ordered disk among 31 orders", 1 + int((single >= spearman(accuracy[i], illusion3[i])).sum()))

# ---------------------------------------------------------------- stage 2
head("Stage 2: four-level snake")
for g, i in IX.items():
    best, r, count, size, _, rank = scan(i, illusion, 2, 5000)
    say(g, "accuracy vs illusion", corr_ci(accuracy[i], illusion[i]), "| control", corr_ci(accuracy[i], control[i]),
        "| strongest index", best, p2(r), f"({count}/{size} permutations), rank of {MAIN}: {rank}")
C = {g: np.array([spearman(matrix[i, k], illusion[i]) for k in range(len(INDICES))]) for g, i in IX.items()}
head("Stage 2: index chosen in two groups, tested in the third")
for g, i in IX.items():
    k = int(abs(np.mean([np.arctanh(C[h]) for h in GROUPS if h != g], 0)).argmax())
    say(g, INDICES[k], corr_ci(matrix[i, k], illusion[i]), "| control", corr_ci(matrix[i, k], control[i]))
head("Direction of the illusory response (negative = opposite to human perception)")
same = D["snake_rotation"] > 0
say("opposite", {g: f"{int((~same[i]).sum())}/{len(i)}" for g, i in IX.items()}, "total", int((~same).sum()))
low = np.zeros(len(rows), bool)
for i in SETS:
    low[i] = accuracy[i] < np.quantile(accuracy[i], 0.25)
say("same as human:", int(same.sum()), "of which in the lowest accuracy quarter of their group:", int((same & low).sum()))
say("correlation in the opposite-direction networks only",
    {g: p2(spearman(accuracy[i[~same[i]]], illusion[i[~same[i]]])) for g, i in IX.items()})

head("All 130 networks (ranks within group): illusion | control | difference")
rng = np.random.default_rng(3)
DRAWS = [[rng.choice(i, len(i)) for i in SETS] for _ in range(3000)]
RESAMPLED = [np.stack([d[k] for d in DRAWS]) for k in range(3)]


def pooled_rows(v, index=None):
    """Ranks within group, pooled: one row per bootstrap sample."""
    return np.concatenate([(rankdata(v[j], axis=1) - (j.shape[1] + 1) / 2) / j.shape[1] for j in index or RESAMPLED], 1)


Y_ILLUSION, Y_CONTROL = pooled_rows(illusion), pooled_rows(control)


def pooled(name):
    x = pooled_rows(D[name])
    v = pooled_spearman(D[name], illusion, SETS), pooled_spearman(D[name], control, SETS)
    return v, np.stack([row_corr(x, Y_ILLUSION), row_corr(x, Y_CONTROL)], 1)


def pooled_ci(a, b, sets=SETS):
    rng = np.random.default_rng(4)
    draws = [np.stack([rng.choice(i, len(i)) for _ in range(3000)]) for i in sets]
    return f"{p2(pooled_spearman(a, b, sets))} {interval(row_corr(pooled_rows(a, draws), pooled_rows(b, draws)))}"


def pooled_partial(a, b, z):
    a, b, z = (np.concatenate([centered_rank(v[i]) for i in SETS]) for v in (a, b, z))
    residual = lambda v: v - z * (v @ z) / (z @ z)
    return p2(np.corrcoef(residual(a), residual(b))[0, 1])


POOLED = ["accuracy:speed2", "accuracy:fine", "accuracy:noise0.1", "accuracy:turn_back", "accuracy:rotation",
          "gain:speed1", "gain:speed4", "false_response:stationary", "false_response:flicker"]
for name in POOLED:
    (a, b), e = pooled(name)
    say(f"{name:26s}", p2(a), interval(e[:, 0]), "|", p2(b), interval(e[:, 1]), "|", p2(a - b), interval(e[:, 0] - e[:, 1]))

with open(RESULTS / "all_indices.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["index", "illusion", "illusion_95ci", "static_control", "static_control_95ci"])
    for name in INDICES:
        (a, b), e = pooled(name)
        w.writerow([name, p2(a), interval(e[:, 0]), p2(b), interval(e[:, 1])])
head("All 130 networks: what accuracy consists of, and other explanations")
for name in ("uniformity_speed2", "mean_direction_speed2", "validation_error"):
    say(name, "vs illusion", pooled_ci(D[name], illusion))
say("accuracy vs uniformity", p2(pooled_spearman(accuracy, D["uniformity_speed2"], SETS)))
for name in ("gain:speed1", "gain:speed4", "validation_error"):
    say("accuracy vs illusion, partial for", name, pooled_partial(accuracy, illusion, D[name]))
say("gain by speed", {v: p2(pooled_spearman(D[f"gain:speed{v}"], illusion, SETS)) for v in ("0.25", "0.5", "1", "2", "4", "8", "16")})
say("median magnitude, snake and control", {g: (f"{np.median(illusion[i]):.3f}", f"{np.median(control[i]):.3f}") for g, i in IX.items()})
say("illusion magnitude relative to the decoded speed of real motion at speed 4: median",
    f"{100 * np.median(illusion / (4 * D['gain:speed4'])):.1f}%")

head("Without the lowest accuracy quarter of each group")
kept = [i[~low[i]] for i in SETS]
say("pooled:", len(np.concatenate(kept)), "networks, illusion", pooled_ci(accuracy, illusion, kept), "| control", pooled_ci(accuracy, control, kept))
for g, i in IX.items():
    j = i[~low[i]]
    say(g, "illusion", corr_ci(accuracy[j], illusion[j]), "| control", p2(spearman(accuracy[j], control[j])))

# ---------------------------------------------------------------- checks
head("How much follows from response consistency alone (local magnitudes exchanged among networks)")
with np.load(DATA / "static_flow.npz") as f:
    T = tangential(f["flow"].astype(float))[:, :, RING4]
nine, shifted = T[:, :9].reshape(-1, 3, 3, T.shape[-1]), T[:, 9:]
snake = (nine[:, :, 0] - nine[:, :, 1]) / 2
ctrl = (nine[:, :, 2] - shifted) / 2 * unit_sign()[None][:, :, RING4]
local, coherence = abs(snake).mean((1, 2)), abs(snake.mean((1, 2))) / abs(snake).mean((1, 2))
say("illusion = local size x consistency around the ring. accuracy vs consistency", pooled_ci(accuracy, coherence),
    "| vs local size", pooled_ci(accuracy, local), "| local size, partial for consistency", pooled_partial(accuracy, local, coherence),
    "| consistency, partial for local size", pooled_partial(accuracy, coherence, local))
for g, i in IX.items():
    local = [abs(z[i]).mean((1, 2)) for z in (snake, ctrl)]
    coherence = [abs(z[i].mean((1, 2))) / m for z, m in zip((snake, ctrl), local)]
    x = accuracy[i]
    actual = [spearman(x, m * c) for m, c in zip(local, coherence)]
    rng = np.random.default_rng(1)
    q = np.array([[spearman(x, m[s] * c) for m, c in zip(local, coherence)]
                  for s in (rng.permutation(len(i)) for _ in range(2000))])
    d = q[:, 0] - q[:, 1]
    say(g, "actual difference", p2(actual[0] - actual[1]), "| exchanged", p2(np.median(d)), interval(d),
        "| ratio", p2(np.median(d) / (actual[0] - actual[1])))
head("T4/T5 read-out")
for g, i in IX.items():
    r = spearmanr(D["cell_uniformity"][i], abs(D["cell_three_level_rotation"][i]))
    say(g, "cell uniformity vs cell illusion", p2(r.statistic), f"p = {r.pvalue:.4f}", "| vs decoded illusion",
        p2(spearman(D["cell_uniformity"][i], illusion3[i])), "| median direction cosine", p2(np.median(D["cell_mean_direction"][i])))
head("Integration step (accuracy averaged over speeds 2 and 4)")
for s in ("20ms", "5ms"):
    a, b = D[f"accuracy_{s}"], abs(D[f"snake_rotation_{s}"])
    say(s, "130 networks", corr_ci(a, b), {g: p2(spearman(a[i], b[i])) for g, i in IX.items()})

RESULTS.mkdir(exist_ok=True)
(RESULTS / "statistics.txt").write_text("\n".join(lines).strip() + "\n")
