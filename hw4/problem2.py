import math
import numpy as np
import matplotlib.pyplot as plt

RS = 1e-7

G_SI, C_SI = 6.674e-11, 2.998e8
PC = 3.0857e16
MSUN = 1.989e30 
MYR = 3.156e13
L_UNIT = 100 * PC
M_BH = RS * L_UNIT * C_SI**2 / (2 * G_SI)
T_UNIT_MYR = math.sqrt(L_UNIT**3 / (G_SI * M_BH)) / MYR


def make_f(A, B):
    """Right-hand side for state (x, y, vx, vy)."""
    def f(x, y, vx, vy):
        r = math.sqrt(x*x + y*y)
        g = -0.25 / (r*r*r)
        if A == 0:
            d = 0.0
        else:
            v = math.sqrt(vx*vx + vy*vy)
            d = -A / (v*v*v + B)
        return vx, vy, g*x + d*vx, g*y + d*vy
    return f


def rk4_step(f, s, h):
    x, y, vx, vy = s
    k1 = f(x, y, vx, vy)
    k2 = f(x + 0.5*h*k1[0], y + 0.5*h*k1[1], vx + 0.5*h*k1[2], vy + 0.5*h*k1[3])
    k3 = f(x + 0.5*h*k2[0], y + 0.5*h*k2[1], vx + 0.5*h*k2[2], vy + 0.5*h*k2[3])
    k4 = f(x + h*k3[0], y + h*k3[1], vx + h*k3[2], vy + h*k3[3])
    return (x  + h*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])/6,
            y  + h*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])/6,
            vx + h*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])/6,
            vy + h*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])/6)


def integrate(A, B, v0, delta, tmax, rstop=0.0, h=1e-3, save=True,
              max_steps=100_000_000):
    """Adaptive RK4 from (x, y) = (1, 0), (vx, vy) = (0, v0),
    stops at t = tmax or when r < rstop. Returns t array and state array.
    """
    f = make_f(A, B)
    nsteps = 0
    s = (1.0, 0.0, 0.0, v0)
    t = 0.0
    ts, ss = [t], [s]
    while t < tmax:
        s1 = rk4_step(f, rk4_step(f, s, h), h)
        s2 = rk4_step(f, s, 2*h) 
        ex = (s1[0] - s2[0]) / 30
        ey = (s1[1] - s2[1]) / 30
        err = math.sqrt(ex*ex + ey*ey)
        rho = h * delta / err if err > 0 else 16.0
        if rho >= 1:
            t += 2*h
            s = s1
            if save:
                ts.append(t); ss.append(s)
            if math.hypot(s[0], s[1]) < rstop:
                break
        h *= min(rho**0.25, 2.0)
        nsteps += 1
        if nsteps > max_steps:
            raise RuntimeError("too many steps: delta too small for double precision?")
    if not save:
        ts.append(t); ss.append(s)
    return np.array(ts), np.array(ss)


def v_circ(r=1.0):
    return math.sqrt(0.25 / r)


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
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]

if __name__ == "__main__":
    print(f"Mass unit  = {M_BH/MSUN:.3e} Msun")
    print(f"Time unit  = {T_UNIT_MYR:.4f} Myr\n")

    # (a) choose delta
    # Start at apocentre r_a = 1; choose v so that r_peri = r_s (Kepler, GM_eff = 1/4)
    ra, rp = 1.0, RS
    va = math.sqrt(2 * 0.25 * rp / (ra * (ra + rp)))
    a_orb = 0.5 * (ra + rp)
    T_orb = 2 * math.pi * math.sqrt(a_orb**3 / 0.25)
    E0 = 0.5 * va**2 - 0.25 / ra
    print(f"(a) v0 = {va:.6e},  orbital period = {T_orb:.4f}")
    print(f"{'delta':>8s}{'steps':>9s}{'max |dE/E|':>13s}"
          f"{'r_peri (first)':>17s}{'r_peri (last)':>16s}")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for delta, c in zip([1e-6, 1e-7, 1e-8, 1e-9, 1e-10], COLORS):
        t, s = integrate(0, 1, va, delta, 10.5 * T_orb)
        r = np.hypot(s[:, 0], s[:, 1])
        E = 0.5 * (s[:, 2]**2 + s[:, 3]**2) - 0.25 / r
        dE = np.abs((E - E0) / E0)
        # pericentres = local minima of r
        imin = np.where((r[1:-1] < r[:-2]) & (r[1:-1] < r[2:]))[0] + 1
        print(f"{delta:8.0e}{len(t):9d}{dE.max():13.2e}"
              f"{r[imin[0]]:17.6e}{r[imin[-1]]:16.6e}")
        ax.semilogy(t / T_orb, dE + 1e-16, color=c, lw=1.6,
                    label=rf"$\delta=10^{{{int(round(np.log10(delta)))}}}$")
    ax.set_xlabel("time  [orbits]")
    ax.set_ylabel(r"$|\Delta E / E_0|$")
    ax.set_xlim(0, 10.5)
    ax.legend(fontsize=13, loc="lower right")
    fig.tight_layout()
    plt.savefig("problem2a.png", dpi=300)

    DELTA = 1e-10
    print(f"-> using delta = {DELTA:g}\n")

    # (b) A = B = 1
    v0 = 0.8 * v_circ(1.0)
    t, s = integrate(1, 1, v0, DELTA, 1e4, rstop=RS)
    r = np.hypot(s[:, 0], s[:, 1])
    print(f"(b) A = B = 1: reached r_s at t = {t[-1]:.4f} "
          f"= {t[-1]*T_UNIT_MYR:.3f} Myr  ({len(t)} steps)")
    # convergence check
    t_chk, _ = integrate(1, 1, v0, DELTA / 10, 1e4, rstop=RS, save=False)
    print(f"    check with delta/10: t = {t_chk[-1]:.4f}")

    imin = np.where((r[1:-1] < r[:-2]) & (r[1:-1] < r[2:]))[0] + 1
    imax = np.where((r[1:-1] > r[:-2]) & (r[1:-1] > r[2:]))[0] + 1
    dlog = np.diff(np.log10(r[imin]))
    print(f"    orbits: {len(imin)},  first pericentre r = {r[imin[0]]:.2e} "
          f"at t = {t[imin[0]]:.2f}")
    print(f"    pericentre drop per orbit: first {-dlog[0]:.2f} dex, "
          f"last 10 avg {-dlog[-10:].mean():.2f} dex")
    print(f"    apocentres: first {r[imax[0]]:.2f}, last {r[imax[-1]]:.2f}")
    print(f"    eccentricity of last orbit: "
          f"{(r[imax[-1]] - r[imin[-1]]) / (r[imax[-1]] + r[imin[-1]]):.6f}\n")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(s[:, 0], s[:, 1], color=COLORS[0], lw=1.2)
    ax.plot(s[0, 0], s[0, 1], "o", color=COLORS[1], ms=7, label="start")
    ax.plot(0, 0, "+", color="k", ms=12, mew=1.5)
    ax.set_xlabel("$x$  [100 pc]")
    ax.set_ylabel("$y$  [100 pc]")
    ax.set_aspect("equal")
    ax.legend(fontsize=13)
    fig.tight_layout()
    plt.savefig("problem2b_orbit.png", dpi=300)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(t, np.log10(r), color=COLORS[0], lw=1.6)
    ax.axhline(np.log10(RS), color="0.55", ls="--", lw=1.5)
    ax.text(0.3, np.log10(RS) + 0.25, r"$r_s$", fontsize=15, color="0.3")
    ax.set_xlabel("$t$  [code units]")
    ax.set_ylabel(r"$\log_{10}\, r$")
    ax.set_xlim(0, t[-1])
    fig.tight_layout()
    plt.savefig("problem2b_logr.png", dpi=300)

    # (c) vary B/A
    DELTA_SCAN = 1e-8
    t_loose, _ = integrate(1, 1, v0, DELTA_SCAN, 1e4, rstop=RS, save=False)
    print(f"    t_s with delta = {DELTA_SCAN:g}: {t_loose[-1]:.5f}  "
          f"(relative difference {abs(t_loose[-1]/t[-1]-1):.1e})\n")

    import os
    vals = np.array([0.5, 1, 2, 5, 10])
    if os.path.exists("problem2c_data.npy"):
        rows = np.load("problem2c_data.npy")
    else:
        rows = []
        for A in vals:
            for B in vals:
                tt, _ = integrate(A, B, v0, DELTA_SCAN, 1e5, rstop=RS, save=False)
                rows.append((A, B, B / A, tt[-1] * T_UNIT_MYR))
                print(f"   A={A:4.1f} B={B:4.1f} done", flush=True)
        rows = np.array(rows)
        np.save("problem2c_data.npy", rows)
    print("(c)  A      B     B/A    t_s [Myr]")
    for A, B, ratio, ts_myr in rows:
        print(f"   {A:5.1f} {B:5.1f} {ratio:7.2f} {ts_myr:11.3f}")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    markers = ["o", "s", "^", "D", "v"]
    for A, c, m in zip(vals, COLORS, markers):
        sel = rows[:, 0] == A
        ax.loglog(rows[sel, 2], rows[sel, 3], m, color=c, ms=8, mfc="none",
                  mew=1.6, label=f"$A={A:g}$")
    # reference line t ∝ B/A through the A = B = 1 point
    xr = np.logspace(np.log10(0.05), np.log10(20), 50)
    t11 = rows[(rows[:, 0] == 1) & (rows[:, 1] == 1), 3][0]
    ax.loglog(xr[xr > 0.4], t11 * xr[xr > 0.4], "--", color="0.55", lw=1.5,
              label=r"$\propto B/A$")
    # overdamped branch t ∝ A/B, through the A = 10, B = 0.5 point
    t_od = rows[(rows[:, 0] == 10) & (rows[:, 1] == 0.5), 3][0]
    xo = xr[xr < 0.6]
    ax.loglog(xo, t_od * 0.05 / xo, ":", color="0.35", lw=1.8,
              label=r"$\propto A/B$")
    ax.set_xlabel("$B/A$")
    ax.set_ylabel(r"$t_{\rm s}$  [Myr]")
    ax.legend(fontsize=12)
    fig.tight_layout()
    plt.savefig("problem2c.png", dpi=300)

    # (d) vary v0
    print("\n(d) A = B = 1, vary initial speed")
    print("   v0/v_circ   t_s [Myr]")
    for frac in [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
        tt, _ = integrate(1, 1, frac * v_circ(1.0), DELTA_SCAN, 1e5,
                          rstop=RS, save=False)
        print(f"   {frac:8.1f} {tt[-1]*T_UNIT_MYR:11.3f}")

    plt.show()