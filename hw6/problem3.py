import numpy as np
import matplotlib.pyplot as plt

# Power spectra of random numbers and random walks

# (a) Linear congruential generator, constants from Newman Sec. 10.1:
#     x' = (a x + c) mod m, with a = 1664525, c = 1013904223, m = 2^32
A_LCG = 1664525
C_LCG = 1013904223
M_LCG = 2**32
SEED = 1
N = 10_000

class LCG:
    def __init__(self, seed):
        self.x = seed

    def random(self):
        """Uniform random number in [0, 1)"""
        self.x = (A_LCG * self.x + C_LCG) % M_LCG
        return self.x / M_LCG

    def gauss(self):
        """Unit Gaussian random number from the Box-Muller transform.
        Two uniform numbers give a radius r and an angle theta, and
        x = r cos(theta), y = r sin(theta) are two independent Gaussians."""
        if getattr(self, "spare", None) is not None:
            g, self.spare = self.spare, None
            return g
        r = np.sqrt(-2 * np.log(1 - self.random()))
        theta = 2 * np.pi * self.random()
        self.spare = r * np.sin(theta)
        return r * np.cos(theta)

rng = LCG(SEED)
u = np.array([rng.random() for _ in range(N)])
print(f"(a) LCG uniform: mean = {u.mean():.4f} (expected 0.5), "
      f"variance = {u.var():.4f} (expected {1/12:.4f}), min = {u.min():.5f}, max = {u.max():.5f}")

# (b) Gaussian random numbers
g = np.array([rng.gauss() for _ in range(N)])
print(f"(b) Gaussian: mean = {g.mean():.4f}, std = {g.std():.4f}, "
      f"skewness = {np.mean(g**3) / g.std()**3:.4f}, "
      f"excess kurtosis = {np.mean(g**4) / g.std()**4 - 3:.4f}")
for s in (2, 3, 4):
    from math import erfc, sqrt
    print(f"    |x| > {s}: {np.sum(np.abs(g) > s):5d} values, expected {N * erfc(s / sqrt(2)):7.1f}")

# (c) Power spectrum, P_k = |c_k|^2 with the DFT from HW3 (np.fft.rfft)
def power_spectrum(y):
    c = np.fft.rfft(y)
    return np.arange(len(c)), np.abs(c)**2

def log_binned(k, P, n_bins=25):
    """Average P in logarithmic bins of k (k >= 1)"""
    edges = np.logspace(0, np.log10(k.max() + 1), n_bins + 1)
    kb, Pb = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (k >= lo) & (k < hi)
        if sel.any():
            kb.append(np.exp(np.mean(np.log(k[sel]))))
            Pb.append(P[sel].mean())
    return np.array(kb), np.array(Pb)

def fit_slope(k, P, kmax):
    sel = k <= kmax
    return np.polyfit(np.log10(k[sel]), np.log10(P[sel]), 1)

k, P_g = power_spectrum(g)
kb_g, Pb_g = log_binned(k[1:], P_g[1:])
slope_g, icpt_g = fit_slope(kb_g, Pb_g, k.max())
print(f"(c) Gaussian numbers: power spectrum slope = {slope_g:.3f} (expected 0), "
      f"mean P = {P_g[1:].mean():.0f} (expected N sigma^2 = {N})")

# (d) Random walk
walk = np.cumsum(g)
print(f"(d) random walk: final value = {walk[-1]:.1f}, "
      f"rms displacement expected sqrt(N) = {np.sqrt(N):.0f}")

# (e) Power spectrum of the random walk
_, P_w = power_spectrum(walk)
kb_w, Pb_w = log_binned(k[1:], P_w[1:])
KFIT = N // 10
slope_w, icpt_w = fit_slope(kb_w, Pb_w, KFIT)
P_theory = N / (4 * np.sin(np.pi * k[1:] / N)**2)
print(f"(e) random walk: power spectrum slope for k <= {KFIT} = {slope_w:.3f} (expected -2)")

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

# (b) histogram
fig, ax = plt.subplots(figsize=(7, 5.5))
bins = np.linspace(-5, 5, 41)
counts, _ = np.histogram(g, bins=bins)
centers = 0.5 * (bins[1:] + bins[:-1])
width = bins[1] - bins[0]
ax.errorbar(centers[counts > 0], counts[counts > 0], yerr=np.sqrt(counts[counts > 0]),
            fmt="o", color="#0072B2", ms=5, capsize=3, label=f"LCG + Box-Muller, $N={N}$")
xx = np.linspace(-5, 5, 400)
ax.plot(xx, N * width * np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi), "-", color="#D55E00",
        lw=1.8, label="unit Gaussian")
ax.set_yscale("log")
ax.set_ylim(0.3, 3000)
ax.set_xlim(-5, 5)
ax.set_xlabel("$x$")
ax.set_ylabel("counts per bin")
ax.legend(fontsize=12, loc="lower center")
fig.tight_layout()
plt.savefig("problem3b.png", dpi=300)

# (c) and (e) power spectra
for P, kb, Pb, slope, icpt, kfit, theory, name, fname in [
        (P_g, kb_g, Pb_g, slope_g, icpt_g, k.max(), np.full(len(k) - 1, N), "Gaussian numbers", "problem3c.png"),
        (P_w, kb_w, Pb_w, slope_w, icpt_w, KFIT, P_theory, "random walk", "problem3e.png")]:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(np.log10(k[1:]), np.log10(P[1:]), ".", color="0.75", ms=2, label=r"$|c_k|^2$")
    ax.plot(np.log10(kb), np.log10(Pb), "o", color="#0072B2", ms=6, label="log-binned mean")
    ax.plot(np.log10(k[1:]), np.log10(theory), "-", color="#D55E00", lw=1.6, label="expected")
    kk = np.log10(kb[kb <= kfit])
    ax.plot(kk, icpt + slope * kk, "--", color="0.2", lw=1.5, label=f"fit, slope = {slope:.2f}")
    ax.set_xlabel(r"$\log_{10} k$")
    ax.set_ylabel(r"$\log_{10} P(k)$")
    ax.set_xlim(0, np.log10(k.max()))
    ax.legend(fontsize=12, loc="lower left" if P is P_w else "lower right")
    fig.tight_layout()
    plt.savefig(fname, dpi=300)

# (d) random walk
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(np.arange(1, N + 1), walk, "-", color="#0072B2", lw=0.8)
ax.axhline(0, color="0.6", lw=1)
ax.set_xlabel("iteration $i$")
ax.set_ylabel("$y_i$")
ax.set_xlim(0, N)
fig.tight_layout()
plt.savefig("problem3d.png", dpi=300)
plt.show()
