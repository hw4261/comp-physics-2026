import numpy as np
import matplotlib.pyplot as plt

a = 1.0
b = 3.0
t0, tf = 0.0, 20.0
delta = 1e-10
nmax = 8

def f(r):
    """Right-hand side of the Brusselator equations."""
    x, y = r
    fx = 1 - (b + 1) * x + a * x**2 * y
    fy = b * x - a * x**2 * y
    return np.array([fx, fy], float)


def modified_midpoint(r, H, n):
    """Take n modified-midpoint steps of size h = H/n from r
    Returns the final estimate of r(t+H)"""
    h = H / n
    r1 = r + 0.5 * h * f(r)
    r2 = r + h * f(r1)
    for i in range(n - 1):
        r1 += h * f(r2)
        r2 += h * f(r1)
    return 0.5 * (r1 + r2 + 0.5 * h * f(r2))


def bulirsch_stoer_step(r, H):
    """Try to advance r across an interval H using Richardson extrapolation
    with up to nmax modified-midpoint steps, returns (new_r, True) on success"""
    # n = 1
    R1 = np.empty([1, 2], float)
    R1[0] = modified_midpoint(r, H, 1)

    for n in range(2, nmax + 1):
        R2 = R1
        R1 = np.empty([n, 2], float)
        R1[0] = modified_midpoint(r, H, n)
        # Richardson extrapolation
        for m in range(1, n):
            epsilon = (R1[m - 1] - R2[m - 1]) / ((n / (n - 1))**(2 * m) - 1)
            R1[m] = R1[m - 1] + epsilon
        # error estimate for the highest-order estimate in this row
        error = np.max(np.abs(epsilon))
        if error < H * delta:
            return R1[n - 1], True

    return None, False


def solve(r, t, H, tpoints, xpoints, ypoints):
    """Recursively solve from t to t+H"""
    r_new, ok = bulirsch_stoer_step(r, H)
    if ok:
        tpoints.append(t + H)
        xpoints.append(r_new[0])
        ypoints.append(r_new[1])
        return r_new
    # not converged, split in two and recurse
    r_mid = solve(r, t, H / 2, tpoints, xpoints, ypoints)
    return solve(r_mid, t + H / 2, H / 2, tpoints, xpoints, ypoints)


r0 = np.array([0.0, 0.0], float)
tpoints, xpoints, ypoints = [t0], [r0[0]], [r0[1]]

with np.errstate(over="ignore", invalid="ignore"):
    solve(r0, t0, tf - t0, tpoints, xpoints, ypoints)

tpoints = np.array(tpoints)
xpoints = np.array(xpoints)
ypoints = np.array(ypoints)

steps = np.diff(tpoints)
print(f"Number of accepted intervals: {len(steps)}")
print(f"Smallest interval: {steps.min():.6g}   Largest interval: {steps.max():.6g}")
print(f"x(20) = {xpoints[-1]:.12f},  y(20) = {ypoints[-1]:.12f}")

# Numbers quoted in the report
ipk = np.where((xpoints[1:-1] > xpoints[:-2]) & (xpoints[1:-1] > xpoints[2:]))[0] + 1
print(f"x peaks at t = {tpoints[ipk]},  period = {np.diff(tpoints[ipk])}")
late = tpoints > 5
print(f"x max = {xpoints.max():.2f}, x min = {xpoints[late].min():.2f}, "
      f"y max = {ypoints.max():.2f}, y min = {ypoints[late].min():.2f}")

k = np.round(np.log2((tf - t0) / steps)).astype(int)
print("k   width     count")
for kk in np.unique(k):
    print(f"{kk:<3d} {(tf - t0) / 2**kk:<9.4g} {np.sum(k == kk)}")

tmid = 0.5 * (tpoints[1:] + tpoints[:-1])
fast = ((tmid > 8.5) & (tmid < 10)) | ((tmid > 15.5) & (tmid < 17))
print(f"intervals in fast windows: {fast.sum()} of {len(steps)}")

from scipy.integrate import solve_ivp
sol = solve_ivp(lambda t, r: f(r), [t0, tf], [0.0, 0.0], method="DOP853",
                rtol=1e-12, atol=1e-12)
print(f"SciPy check: x(20) = {sol.y[0, -1]:.8f},  y(20) = {sol.y[1, -1]:.8f}")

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
 
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.plot(tpoints, xpoints, "o-", color="#0072B2", lw=1.6, ms=4, label="$x$")
ax.plot(tpoints, ypoints, "o-", color="#D55E00", lw=1.6, ms=4, label="$y$")
ax.set_xlabel("$t$")
ax.set_ylabel("concentration")
ax.set_xlim(0, 20)
ax.legend(fontsize=13)
fig.tight_layout()
plt.savefig("brusselator.png", dpi=300)
plt.show()