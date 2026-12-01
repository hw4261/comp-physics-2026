import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.linalg import solve_banded

# Electron in a box, solved with the Crank-Nicolson method
hbar = 1.0546e-34
M = 9.109e-31
L = 1e-8
N = 1000
a = L / N
h = 1e-18

# Initial wave packet
x0 = L / 2
sigma = 1e-10
kappa = 5e10

NSTEPS = 6000
SNAP_STEPS = [0, 400, 860, 1730, 2600]
SAVE_ANIM = True

x = np.linspace(0, L, N + 1)
psi0 = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(1j * kappa * x)
psi0[0] = psi0[-1] = 0

# Matrix elements, A is stored in banded form (same as Newman's banded.py)
a1 = 1 + h * 1j * hbar / (2 * M * a**2)
a2 = -h * 1j * hbar / (4 * M * a**2)
b1 = 1 - h * 1j * hbar / (2 * M * a**2)
b2 = h * 1j * hbar / (4 * M * a**2)

A = np.empty((3, N - 1), complex)
A[0, :] = a2
A[1, :] = a1
A[2, :] = a2

def cn_step(psi):
    """One Crank-Nicolson step for the interior points: solve A psi(t+h) = B psi(t)"""
    v = b1 * psi
    v[1:] += b2 * psi[:-1]
    v[:-1] += b2 * psi[1:]
    return solve_banded((1, 1), A, v)

def full(psi):
    """Add the boundary points psi = 0 at x = 0 and x = L"""
    return np.concatenate(([0], psi, [0]))

def moments(psi):
    """Norm, mean position and width of the packet"""
    p = np.abs(full(psi))**2
    norm = np.sum(p) * a
    xm = np.sum(x * p) * a / norm
    width = np.sqrt(np.sum((x - xm)**2 * p) * a / norm)
    return norm, xm, width

# Time evolution
psi = psi0[1:-1].copy()
frames = []
snaps = {}
norm0 = moments(psi)[0]
for n in range(NSTEPS + 1):
    if n in SNAP_STEPS:
        snaps[n] = full(psi)
    if n % 20 == 0:
        frames.append(full(psi).real)
    if n < NSTEPS:
        psi = cn_step(psi)

v_group = hbar * kappa / M
print(f"group velocity = {v_group:.3e} m/s,  hits the wall at t = "
      f"{(L - x0) / v_group:.3e} s (step {(L - x0) / v_group / h:.0f})")
print(f"{'step':>6s}{'t [s]':>11s}{'<x> [m]':>12s}{'width [m]':>12s}{'norm/norm0':>16s}")
for n, p in snaps.items():
    norm, xm, width = moments(p[1:-1])
    print(f"{n:6d}{n * h:11.2e}{xm:12.3e}{width:12.3e}{norm / norm0:16.12f}")
print(f"norm after {NSTEPS} steps / initial norm = {moments(psi)[0] / norm0:.12f}")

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

fig, axes = plt.subplots(len(SNAP_STEPS), 1, figsize=(8, 10), sharex=True, sharey=True)
for ax, n in zip(axes, SNAP_STEPS):
    p = snaps[n]
    ax.plot(x * 1e9, p.real, "-", color="#0072B2", lw=1.0, label=r"Re $\psi$")
    ax.plot(x * 1e9, np.abs(p), "--", color="#D55E00", lw=1.4, label=r"$|\psi|$")
    ax.text(0.02, 0.8, f"$t = {n * h * 1e15:.2f}$ fs", transform=ax.transAxes, fontsize=14)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([-1, 0, 1])
axes[0].legend(fontsize=12, loc="upper right")
axes[-1].set_xlabel("$x$  [nm]")
axes[len(SNAP_STEPS) // 2].set_ylabel(r"$\psi(x, t)$")
axes[-1].set_xlim(0, L * 1e9)
fig.tight_layout()
plt.savefig("problem1_snapshots.png", dpi=300)

# Animation of the real part
fig_a, ax_a = plt.subplots(figsize=(8, 4.5))
line, = ax_a.plot(x * 1e9, frames[0], color="#0072B2", lw=1.2)
label = ax_a.text(0.02, 0.9, "", transform=ax_a.transAxes, fontsize=14)
ax_a.set_xlim(0, L * 1e9)
ax_a.set_ylim(-1.1, 1.1)
ax_a.set_xlabel("$x$  [nm]")
ax_a.set_ylabel(r"Re $\psi$")
fig_a.tight_layout()

def update(k):
    line.set_ydata(frames[k])
    label.set_text(f"$t = {20 * k * h * 1e15:.2f}$ fs")
    return line, label

anim = FuncAnimation(fig_a, update, frames=len(frames), interval=30, blit=True)
if SAVE_ANIM:
    anim.save("problem1_anim.gif", writer="pillow", fps=30, dpi=100)
plt.show()
