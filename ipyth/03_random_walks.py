"""
03  Random walks, self-avoiding walks and least squares      (notes §1.2, lectures 3-4)

* 1D walk: <x(N)> = 0, <x^2(N)> = N l^2  -> nu = 1/2, distribution tends to a Gaussian (CLT)
* 2D self-avoiding walk grown by the Rosenbluth method: <R^2> ~ N^{2 nu}, nu = 3/4
* Scaling exponent from a straight-line least-squares fit in log-log coordinates
* First passage to an absorbing wall: density decays as t^{-3/2}
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# --- many 1D walkers at once (vectorised) ------------------------------------------------
M, N = 5000, 1000                                  # walkers, steps
x = np.cumsum(rng.choice([-1, 1], size=(M, N)), axis=1)
Ns = np.arange(1, N + 1)
msd = (x**2).mean(axis=0)
print(f"1D walk: <x(N)> = {x[:, -1].mean():+.2f}, <x^2(N)>/N = {msd[-1]/N:.3f}  (exact 1)")


def fit_nu(Ns, R2, sigma=None):
    """Fit log R2 = 2 nu log N + c; return nu and its standard error."""
    w = None if sigma is None else 1 / sigma
    coef, cov = np.polyfit(np.log(Ns), np.log(R2), 1, w=w, cov="unscaled" if w is not None else True)
    return coef[0] / 2, np.sqrt(cov[0, 0]) / 2


nu, dnu = fit_nu(Ns[9:], msd[9:])
print(f"1D walk: nu = {nu:.4f} +/- {dnu:.4f}  (exact 1/2)")

# --- Rosenbluth self-avoiding walk on the square lattice ---------------------------------
moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def rosenbluth_saw(N):
    """Grow an N-step SAW; return R^2(n) for n = 1..N and the Rosenbluth weight."""
    pos, visited, w = (0, 0), {(0, 0)}, 1.0
    R2 = np.empty(N)
    for n in range(N):
        free = [(pos[0] + dx, pos[1] + dy) for dx, dy in moves
                if (pos[0] + dx, pos[1] + dy) not in visited]
        if not free:
            return None, 0.0                       # trapped: weight zero
        w *= len(free) / 3                         # m / (z - 1), z = 4
        pos = free[rng.integers(len(free))]
        visited.add(pos)
        R2[n] = pos[0]**2 + pos[1]**2
    return R2, w


Nsaw, chains = 60, 4000
R2s, ws = [], []
for _ in range(chains):
    R2, w = rosenbluth_saw(Nsaw)
    if R2 is not None:
        R2s.append(R2); ws.append(w)
R2s, ws = np.array(R2s), np.array(ws)
R2_saw = (ws[:, None] * R2s).sum(axis=0) / ws.sum()      # weighted average <R^2>
print(f"SAW: {len(ws)}/{chains} chains survived to N = {Nsaw}")

# bootstrap error bars on <R^2>(N)
B = 200
boot = np.empty((B, Nsaw))
for b in range(B):
    i = rng.integers(0, len(ws), len(ws))
    boot[b] = (ws[i, None] * R2s[i]).sum(axis=0) / ws[i].sum()
sig = boot.std(axis=0)
nN = np.arange(1, Nsaw + 1)
nu_saw, dnu_saw = fit_nu(nN[4:], R2_saw[4:], sig[4:] / R2_saw[4:])   # error of log R2
print(f"SAW: nu = {nu_saw:.3f} +/- {dnu_saw:.3f}  (Flory / exact 2D: 3/4)")

# --- first passage to an absorbing wall at x = a -----------------------------------------
a, Mfp, Nmax = 10, 20_000, 20_000
xfp = np.zeros(Mfp, dtype=int)
tfp = np.full(Mfp, -1)
alive = np.ones(Mfp, dtype=bool)
for t in range(1, Nmax + 1):
    xfp[alive] += rng.choice([-1, 1], size=alive.sum())
    hit = alive & (xfp == a)
    tfp[hit] = t
    alive &= ~hit
tfp = tfp[tfp > 0]
print(f"first passage: {tfp.size/Mfp:.3f} of walkers absorbed by t = {Nmax} "
      f"(survival ~ t^-1/2 so this tends to 1 only slowly)")

# --- plots ------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
axs[0].loglog(Ns, msd, label="random walk")
axs[0].errorbar(nN, R2_saw, yerr=sig, fmt=".", ms=3, label="Rosenbluth SAW")
axs[0].loglog(Ns, Ns**1.5, "k--", lw=0.8, label="$N^{3/2}$")
axs[0].set(xlabel="$N$", ylabel=r"$\langle R^2\rangle$"); axs[0].legend()
axs[1].hist(x[:, -1], bins=np.arange(-120, 121, 4) - 1, density=True, alpha=0.6)
xx = np.linspace(-120, 120, 300)
axs[1].plot(xx, 2 * np.exp(-xx**2 / (2 * N)) / np.sqrt(2 * np.pi * N))    # factor 2: parity
axs[1].set(title=f"$x(N={N})$ vs Gaussian", xlabel="$x$")
bins = np.logspace(1, np.log10(Nmax), 30)
h, e = np.histogram(tfp, bins=bins)
c = np.sqrt(e[1:] * e[:-1])
dens = h / np.diff(e) / Mfp
axs[2].loglog(c, dens, "o", ms=3)
axs[2].loglog(c, a / np.sqrt(2 * np.pi) * c**-1.5, "k--", lw=0.8, label=r"$\frac{a}{\sqrt{2\pi}}t^{-3/2}$")
axs[2].set(title="first-passage time density", xlabel="$t$"); axs[2].legend()
plt.tight_layout()
plt.show()
