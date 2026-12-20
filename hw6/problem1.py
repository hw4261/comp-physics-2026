import numpy as np
import matplotlib.pyplot as plt

# MCMC fit of the Schechter function to the COSMOS stellar mass function (HW2 data)
# Metropolis-Hastings with a Gaussian proposal, several chains from different starts,
# convergence checked with the Gelman-Rubin statistic (Gelman & Rubin 1992).

rng = np.random.default_rng(42)

logM, n_data, n_err = np.loadtxt("smf_cosmos.dat", unpack=True)

NAMES = [r"$\log_{10}\phi^*$", r"$\log_{10}M^*$", r"$\alpha$"]
BOUNDS = np.array([[-6.0, 0.0], [9.0, 13.0], [-3.0, 1.0]])   # flat priors
N_STEPS = 50_000
N_BURN = 5_000
STARTS = np.array([[-3.5, 10.5, -0.5],
                   [-2.8, 11.1, -0.8],
                   [-3.0, 11.3, -1.3],
                   [-2.2, 10.7, -1.5]])

def schechter(logM, p):
    """n(M) = ln(10) phi* (M/M*)^(alpha+1) exp(-M/M*), p = [log10 phi*, log10 M*, alpha]"""
    log_phi, log_Mstar, alpha = p
    ratio = 10**(logM - log_Mstar)
    return np.log(10) * 10**log_phi * ratio**(alpha + 1) * np.exp(-ratio)

def chi2(p):
    return np.sum(((n_data - schechter(logM, p)) / n_err)**2)

def log_post(p):
    """log posterior = -chi^2/2 inside the flat prior box, -inf outside"""
    if np.any(p < BOUNDS[:, 0]) or np.any(p > BOUNDS[:, 1]):
        return -np.inf
    return -0.5 * chi2(p)

# Gradient descent from HW2, for comparison
def numerical_gradient(f, x, h=1e-5):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        dx = np.zeros_like(x); dx[i] = h
        grad[i] = (f(x + dx) - f(x - dx)) / (2 * h)
    return grad

def gradient_descent(f, x0, step0=1.0, tol=1e-10, max_iter=20000):
    x = np.asarray(x0, dtype=float)
    fx = f(x)
    for _ in range(max_iter):
        grad = numerical_gradient(f, x)
        gg = np.dot(grad, grad)
        step = step0
        while step > 1e-16:
            with np.errstate(all="ignore"):
                f_try = f(x - step * grad)
            if np.isfinite(f_try) and f_try <= fx - 1e-4 * step * gg:
                break
            step *= 0.5
        x_new = x - step * grad
        f_new = f(x_new)
        if abs(fx - f_new) < tol:
            return x_new
        x, fx = x_new, f_new
    return x

def metropolis(p0, cov, n_steps):
    """Metropolis-Hastings chain with Gaussian proposal of covariance cov"""
    L = np.linalg.cholesky(cov)
    chain = np.empty((n_steps, len(p0)))
    p, lp = np.array(p0, float), log_post(p0)
    n_acc = 0
    for i in range(n_steps):
        p_try = p + L @ rng.standard_normal(len(p))
        lp_try = log_post(p_try)
        if np.log(rng.random()) < lp_try - lp:
            p, lp = p_try, lp_try
            n_acc += 1
        chain[i] = p
    return chain, n_acc / n_steps

def gelman_rubin(chains):
    """R-hat for each parameter, chains has shape (m chains, n steps, d params)"""
    m, n, _ = chains.shape
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    B = n * chains.mean(axis=1).var(axis=0, ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return np.sqrt(var_hat / W)

def autocorr_time(x, c=5):
    """Integrated autocorrelation time with an automatic window (Sokal 1997)"""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    taus = 2 * np.cumsum(acf) - 1
    window = np.argmax(np.arange(n) >= c * taus)
    return taus[window]

# Best fit from gradient descent
with np.errstate(all="ignore"):
    p_gd = gradient_descent(chi2, STARTS[0])
print(f"gradient descent: log_phi = {p_gd[0]:.4f}, log_Mstar = {p_gd[1]:.4f}, "
      f"alpha = {p_gd[2]:.4f}, chi2 = {chi2(p_gd):.4f}")

# Pilot run to estimate the posterior covariance, then use the optimal scaling
# 2.38^2/d (Gelman, Roberts & Gilks 1996) for the proposal of the main runs
pilot, acc = metropolis(p_gd, np.diag([0.02, 0.02, 0.02])**2, 20_000)
cov = 2.38**2 / 3 * np.cov(pilot[2000:].T)
print(f"pilot acceptance = {acc:.2f}")

chains, accs = [], []
for p0 in STARTS:
    ch, acc = metropolis(p0, cov, N_STEPS)
    chains.append(ch); accs.append(acc)
chains = np.array(chains)
print(f"acceptance rates: {np.round(accs, 3)}")

post = chains[:, N_BURN:, :]
samples = post.reshape(-1, 3)
R = gelman_rubin(post)
taus = np.array([[autocorr_time(post[c, :, k]) for k in range(3)] for c in range(len(STARTS))])
print(f"\nGelman-Rubin R-hat (after burn-in): {np.round(R, 4)}")
print(f"autocorrelation time (steps, mean over chains): {np.round(taus.mean(axis=0), 1)}")
print(f"effective samples: {np.round(samples.shape[0] / taus.mean(axis=0)).astype(int)}")

print(f"\n{'param':>10s}{'median':>10s}{'-1sigma':>10s}{'+1sigma':>10s}{'grad. desc.':>13s}")
for k, name in enumerate(["log_phi", "log_Mstar", "alpha"]):
    lo, med, hi = np.percentile(samples[:, k], [16, 50, 84])
    print(f"{name:>10s}{med:10.4f}{med - lo:10.4f}{hi - med:10.4f}{p_gd[k]:13.4f}")
print(f"correlation matrix:\n{np.round(np.corrcoef(samples.T), 3)}")

# R-hat as a function of chain length
lengths = np.unique(np.logspace(np.log10(200), np.log10(N_STEPS - N_BURN), 40).astype(int))
R_vs_n = np.array([gelman_rubin(chains[:, N_BURN:N_BURN + n, :]) for n in lengths])
R_noburn = np.array([gelman_rubin(chains[:, :n, :]) for n in lengths])
print(f"R-hat < 1.01 for all parameters after "
      f"{lengths[np.argmax(np.all(R_vs_n < 1.01, axis=1))]} post-burn-in steps per chain")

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
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

def contour_levels(H, fracs=(0.95, 0.68)):
    """Histogram heights that enclose the given fractions of the samples"""
    h = np.sort(H.ravel())[::-1]
    cum = np.cumsum(h) / h.sum()
    return [h[np.searchsorted(cum, f)] for f in fracs]

# Corner plot
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        ax.tick_params(labelsize=12)
        if j > i:
            ax.axis("off")
            continue
        if i == j:
            ax.hist(samples[:, i], bins=50, histtype="step", color=COLORS[0], lw=1.6)
            for q in np.percentile(samples[:, i], [16, 50, 84]):
                ax.axvline(q, color="0.55", ls="--", lw=1.2)
            ax.axvline(p_gd[i], color=COLORS[1], lw=1.6)
            ax.set_yticks([])
        else:
            H, xe, ye = np.histogram2d(samples[:, j], samples[:, i], bins=40)
            xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
            ax.contourf(xc, yc, H.T, levels=contour_levels(H) + [H.max()],
                        colors=["#9ecae1", "#3182bd"])
            ax.plot(p_gd[j], p_gd[i], "*", color=COLORS[1], ms=14)
        if i == 2:
            ax.set_xlabel(NAMES[j], fontsize=18)
        else:
            ax.set_xticklabels([])
        if j == 0 and i > 0:
            ax.set_ylabel(NAMES[i], fontsize=18)
        elif j > 0 and i != j:
            ax.set_yticklabels([])
lims = np.percentile(samples, [0.05, 99.95], axis=0).T
for i in range(3):
    for j in range(i + 1):
        axes[i, j].set_xlim(lims[j])
        if j < i:
            axes[i, j].set_ylim(lims[i])
axes[0, 2].plot([], [], "-", color=COLORS[0], lw=1.6, label="MCMC posterior")
axes[0, 2].plot([], [], "--", color="0.55", lw=1.2, label="16, 50, 84%")
axes[0, 2].plot([], [], "*", color=COLORS[1], ms=14, label="gradient descent")
axes[0, 2].legend(fontsize=14, loc="center")
fig.tight_layout()
plt.savefig("problem1_corner.png", dpi=300)

# Trace plots
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
for k in range(3):
    for c in range(len(STARTS)):
        axes[k].plot(chains[c, ::20, k], color=COLORS[c], lw=0.6)
    axes[k].axvline(N_BURN / 20, color="0.3", ls="--", lw=1.2)
    axes[k].set_ylabel(NAMES[k])
axes[-1].set_xlabel("step / 20")
axes[-1].set_xlim(0, N_STEPS / 20)
fig.tight_layout()
plt.savefig("problem1_trace.png", dpi=300)

# Gelman-Rubin vs chain length
fig, ax = plt.subplots(figsize=(7, 5.5))
for k in range(3):
    ax.loglog(lengths, R_vs_n[:, k] - 1, "o-", color=COLORS[k], lw=1.6, ms=4, label=NAMES[k])
ax.axhline(0.01, color="0.55", ls="--", lw=1.5)
ax.text(lengths[-1], 0.012, r"$\hat R = 1.01$", ha="right", fontsize=14, color="0.3")
ax.set_xlabel("steps per chain (after burn-in)")
ax.set_ylabel(r"$\hat R - 1$")
ax.legend(fontsize=13)
fig.tight_layout()
plt.savefig("problem1_rhat.png", dpi=300)
plt.show()
