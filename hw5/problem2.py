import time
import numpy as np
import matplotlib.pyplot as plt

# Potential of charged particles in a grounded box, solved with relaxation
# Poisson's equation: laplacian(phi) = -rho / eps0
e = 1.602e-19
eps0 = 8.854e-12
q = -e
M = 100 
a = 1.0 
TARGET = 1e-10 

xp, yp = np.loadtxt("particles.dat", unpack=True)

def cloud_in_cell(x, y):
    """Assign each particle to the 4 nearest cells (centers at i+0.5, j+0.5)
    with weights from the overlap area. Returns rho[j, i] (row = y, column = x)."""
    fx, fy = x - 0.5, y - 0.5
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    dx, dy = fx - i, fy - j
    rho = np.zeros((M, M))
    for di, wx in ((0, 1 - dx), (1, dx)):
        for dj, wy in ((0, 1 - dy), (1, dy)):
            np.add.at(rho, (j + dj, i + di), q * wx * wy)
    return rho / a**3

# Grounded walls at x, y = 0 and M lie on the outer cell faces, half a cell from the
# edge cell centres. Setting phi = 0 there (ghost cell = -edge cell) puts 5 instead
# of 4 in the denominator for edge cells, and 6 for corner cells.
D = np.full((M, M), 4.0)
D[0, :] += 1
D[-1, :] += 1
D[:, 0] += 1
D[:, -1] += 1

def neighbours(phi):
    """Sum of the 4 neighbours of every interior cell (ghost cells stay 0)"""
    return phi[2:, 1:-1] + phi[:-2, 1:-1] + phi[1:-1, 2:] + phi[1:-1, :-2]

def jacobi(rho, max_iter=1_000_000):
    """Standard (Jacobi) relaxation: every cell is updated from the old values"""
    phi = np.zeros((M + 2, M + 2))
    src = a**2 * rho / eps0
    for n in range(1, max_iter + 1):
        new = (neighbours(phi) + src) / D
        delta = np.max(np.abs(new - phi[1:-1, 1:-1]))
        phi[1:-1, 1:-1] = new
        if delta < TARGET:
            return phi[1:-1, 1:-1], n
    raise RuntimeError("did not converge")

# Each cell's 4 neighbours have the other colour,
# so updating all cells of one colour at once uses the newest values of its neighbours.
# This is vectorized Gauss-Seidel
ii, jj = np.meshgrid(np.arange(M), np.arange(M))
RED = (ii + jj) % 2 == 0
BLACK = ~RED

def gauss_seidel(rho, omega, max_iter=100_000):
    """Gauss-Seidel with overrelaxation, returns (phi, number of iterations)"""
    phi = np.zeros((M + 2, M + 2))
    src = a**2 * rho / eps0
    inner = phi[1:-1, 1:-1]
    for n in range(1, max_iter + 1):
        delta = 0.0
        for colour in (RED, BLACK):
            change = omega * ((neighbours(phi) + src) / D - inner)[colour]
            inner[colour] += change
            delta = max(delta, np.max(np.abs(change)))
        if not np.isfinite(delta):
            return inner, max_iter
        if delta < TARGET:
            return inner, n
    return inner, max_iter

def golden_search(f, x1, x4, accuracy):
    """Golden ratio search for the minimum of f between x1 and x4.
    Returns the best estimate after every step."""
    z = (1 + np.sqrt(5)) / 2
    x2 = x4 - (x4 - x1) / z
    x3 = x1 + (x4 - x1) / z
    f2, f3 = f(x2), f(x3)
    history = [0.5 * (x1 + x4)]
    while x4 - x1 > accuracy:
        if f2 < f3:
            x4, x3, f3 = x3, x2, f2
            x2 = x4 - (x4 - x1) / z
            f2 = f(x2)
        else:
            x1, x2, f2 = x2, x3, f3
            x3 = x1 + (x4 - x1) / z
            f3 = f(x3)
        history.append(0.5 * (x1 + x4))
    return np.array(history)

# (a) Charge density
rho = cloud_in_cell(xp, yp)
print(f"{len(xp)} particles, total charge on grid = {rho.sum() * a**3:.4e} C "
      f"(expected {len(xp) * q:.4e} C)")

# (b) Standard relaxation
t0 = time.time()
phi_j, n_j = jacobi(rho)
print(f"(b) Jacobi: {n_j} iterations ({time.time() - t0:.1f} s),  "
      f"phi from {phi_j.min():.4e} to {phi_j.max():.4e} V")

# (c) Gauss-Seidel overrelaxation, optimal omega from golden ratio search
evals = []
def n_iter(omega):
    n = gauss_seidel(rho, omega)[1]
    evals.append((omega, n))
    print(f"    omega = {omega:.5f}   iterations = {n}")
    return n

print("(c) golden ratio search:")
t0 = time.time()
history = golden_search(n_iter, 1.0, 1.99, 1e-3)
omega_best = history[-1]
phi_gs, n_gs = gauss_seidel(rho, omega_best)
print(f"    optimal omega = {omega_best:.3f}  ({len(history) - 1} steps, "
      f"{time.time() - t0:.1f} s)")
print(f"    Gauss-Seidel with omega = {omega_best:.3f}: {n_gs} iterations "
      f"(Jacobi: {n_j})")
print(f"    theory for a square grid: omega = 2/(1+sin(pi/M)) = "
      f"{2 / (1 + np.sin(np.pi / M)):.3f}")
print(f"    max |phi_GS - phi_Jacobi| = {np.max(np.abs(phi_gs - phi_j)):.2e} V")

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

for data, cmap, clabel, fname in [
        (rho / 1e-18, "viridis_r", r"$\rho$  [$10^{-18}$ C m$^{-3}$]", "problem2a.png"),
        (phi_j / 1e-6, "viridis_r", r"$\phi$  [$\mu$V]", "problem2b.png")]:
    fig, ax = plt.subplots(figsize=(7, 5.8))
    im = ax.imshow(data, origin="lower", extent=(0, M, 0, M), cmap=cmap)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(clabel, fontsize=18)
    cb.ax.tick_params(labelsize=14)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    fig.tight_layout()
    plt.savefig(fname, dpi=300)

fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(np.arange(len(history)), history, "o-", color="#0072B2", lw=1.6, ms=5)
ax.axhline(omega_best, color="0.55", ls="--", lw=1.5)
ax.text(len(history) - 1, omega_best - 0.03, rf"$\omega = {omega_best:.3f}$",
        ha="right", va="top", fontsize=15, color="0.3")
ax.set_xlabel("step")
ax.set_xticks(np.arange(0, len(history), 3))
ax.set_ylabel(r"$\omega$")
fig.tight_layout()
plt.savefig("problem2c.png", dpi=300)
plt.show()
