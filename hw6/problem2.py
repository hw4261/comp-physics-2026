import math
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

# Dimer covering problem (Newman Exercise 10.11) with simulated annealing
# Energy E = -(number of dimers). Two random neighbouring sites are chosen each step:
#   both empty         -> always add a dimer (lowers E)
#   joined by a dimer  -> remove it with probability exp(-1/T)
#   anything else      -> do nothing
# Exponential cooling T(t) = T0 exp(-t/tau), stopped when T < T_MIN.

L = 50
T0 = 10.0
T_MIN = 0.05
TAUS = [1_000, 10_000, 100_000, 1_000_000]
SEEDS = [1, 2, 3]
SNAP_TAU = 100_000          # schedule used for the early/final comparison plot

def anneal(tau, seed, snap_step=None):
    """Run one cooling schedule. partner[s] is the site joined to s by a dimer, or -1.
    Returns (final partner list, number of dimers, snapshot at snap_step, steps)."""
    rnd = random.Random(seed)
    partner = [-1] * (L * L)
    n_dimers = 0
    n_steps = int(math.ceil(tau * math.log(T0 / T_MIN)))
    snap = None
    for t in range(n_steps):
        if t == snap_step:
            snap = partner.copy()
        i, j = rnd.randrange(L), rnd.randrange(L)
        d = rnd.randrange(4)
        if d == 0:
            if i == L - 1: continue
            i2, j2 = i + 1, j
        elif d == 1:
            if i == 0: continue
            i2, j2 = i - 1, j
        elif d == 2:
            if j == L - 1: continue
            i2, j2 = i, j + 1
        else:
            if j == 0: continue
            i2, j2 = i, j - 1
        s1, s2 = i * L + j, i2 * L + j2
        if partner[s1] == -1 and partner[s2] == -1:
            partner[s1], partner[s2] = s2, s1
            n_dimers += 1
        elif partner[s1] == s2:
            T = T0 * math.exp(-t / tau)
            if rnd.random() < math.exp(-1 / T):
                partner[s1] = partner[s2] = -1
                n_dimers -= 1
    return partner, n_dimers, snap, n_steps

def holes(partner):
    """Number of empty sites and size of the largest connected empty region"""
    empty = (np.array(partner) == -1).reshape(L, L)
    labels, n = ndimage.label(empty)
    largest = np.bincount(labels.ravel())[1:].max() if n > 0 else 0
    return empty.sum(), largest

# Run all schedules
results = {}
for tau in TAUS:
    for seed in SEEDS:
        snap_step = tau if (tau == SNAP_TAU and seed == SEEDS[0]) else None
        partner, n, snap, n_steps = anneal(tau, seed, snap_step)
        results[(tau, seed)] = (partner, n, snap, n_steps)
        n_empty, largest = holes(partner)
        print(f"tau = {tau:8d}  seed = {seed}  steps = {n_steps:9d}  dimers = {n:4d}  "
              f"filled = {2 * n / L**2:.4f}  empty = {n_empty:3d}  largest hole = {largest}")

print(f"\nperfect covering: {L * L // 2} dimers")
print(f"{'tau':>9s}{'steps':>11s}{'dimers':>16s}{'fill fraction':>16s}{'empty sites':>14s}{'largest hole':>14s}")
for tau in TAUS:
    ns = np.array([results[(tau, s)][1] for s in SEEDS])
    hs = np.array([holes(results[(tau, s)][0]) for s in SEEDS])
    print(f"{tau:9d}{results[(tau, SEEDS[0])][3]:11d}{ns.mean():10.1f} +- {ns.std(ddof=1):4.1f}"
          f"{2 * ns.mean() / L**2:16.4f}{hs[:, 0].mean():14.1f}{hs[:, 1].mean():14.1f}")

snap = results[(SNAP_TAU, SEEDS[0])][2]
print(f"\nearly state (tau = {SNAP_TAU}, t = tau, T = {T0 / np.e:.2f}): "
      f"{sum(p != -1 for p in snap) // 2} dimers")

# Plot
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "axes.labelsize": 20, "axes.titlesize": 18, "axes.linewidth": 1.3,
    "xtick.labelsize": 16, "ytick.labelsize": 16,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 8, "ytick.major.size": 8,
    "xtick.minor.size": 4, "ytick.minor.size": 4,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3,
})

def draw(ax, partner, title):
    """Dimers as dumbbells, empty sites shaded"""
    empty = (np.array(partner) == -1).reshape(L, L)
    ax.imshow(empty.T, origin="lower", cmap="Oranges", vmin=0, vmax=2.5,
              extent=(-0.5, L - 0.5, -0.5, L - 0.5))
    segs = [(divmod(s, L), divmod(p, L)) for s, p in enumerate(partner) if p > s]
    for (i1, j1), (i2, j2) in segs:
        ax.plot([i1, i2], [j1, j2], "-", color="#0072B2", lw=1.0)
    pts = np.array([divmod(s, L) for s, p in enumerate(partner) if p != -1])
    if len(pts):
        ax.plot(pts[:, 0], pts[:, 1], "o", color="#0072B2", ms=1.6)
    n = len(segs)
    ax.set_title(f"{title}: {n} dimers ({2 * n / L**2:.1%})", loc="left", fontsize=15)
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(-0.5, L - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

fig, axes = plt.subplots(1, 2, figsize=(12, 6.3))
draw(axes[0], snap, f"(a) early, $T = {T0 / np.e:.1f}$")
draw(axes[1], results[(SNAP_TAU, SEEDS[0])][0], f"(b) final, $T = {T_MIN}$")
fig.tight_layout()
plt.savefig("problem2_early_final.png", dpi=300)

fig, axes = plt.subplots(1, len(TAUS), figsize=(16, 4.6))
for ax, tau in zip(axes, TAUS):
    draw(ax, results[(tau, SEEDS[0])][0], rf"$\tau = 10^{{{int(np.log10(tau))}}}$")
    ax.title.set_fontsize(13)
fig.tight_layout()
plt.savefig("problem2_schedules.png", dpi=300)
plt.show()
