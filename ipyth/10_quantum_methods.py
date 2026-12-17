"""
10  Numerical quantum mechanics                              (notes §4.2-4.7, lectures 13-14)
    hbar = m = 1 throughout.

* Shooting method: integrate phi'' = -2 (E - V) phi with Euler-Cromer from x = 0
  (even: phi=1, phi'=0; odd: phi=0, phi'=1) and bisect on E using the sign of the divergence.
  Test cases: harmonic oscillator E_n = n + 1/2, infinite well E_n = n^2 pi^2 / (2 a^2)
* Split-step Fourier propagation  e^{-iV dt/2} F^{-1} e^{-i p^2 dt/2} F e^{-iV dt/2}:
  free Gaussian spreading vs the analytic width; coherent state oscillating in the HO
* Variational Monte Carlo for the HO with trial Psi = exp(-alpha x^2)
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


# --- shooting ----------------------------------------------------------------------------
def shoot(E, V, x, even=True):
    dx = x[1] - x[0]
    phi, dphi = (1.0, 0.0) if even else (0.0, 1.0)
    for xs in x[:-1]:
        dphi += -2 * (E - V(xs)) * phi * dx
        phi += dphi * dx                             # Euler-Cromer: use the updated slope
    return phi


def bisect(Elo, Ehi, V, x, even, tol=1e-10):
    slo = np.sign(shoot(Elo, V, x, even))
    while Ehi - Elo > tol:
        Em = 0.5 * (Elo + Ehi)
        if np.sign(shoot(Em, V, x, even)) == slo:
            Elo = Em
        else:
            Ehi = Em
    return 0.5 * (Elo + Ehi)


def find_levels(V, x, Emax, dE=0.05):
    """Scan E for sign changes of phi(x_max), then bisect; even and odd parity."""
    levels = []
    for even in (True, False):
        Es = np.arange(dE / 2, Emax, dE)
        s = np.sign([shoot(E, V, x, even) for E in Es])
        for i in np.nonzero(np.diff(s))[0]:
            levels.append(bisect(Es[i], Es[i + 1], V, x, even))
    return np.sort(levels)


x = np.linspace(0, 6, 3001)
E_ho = find_levels(lambda x: 0.5 * x**2, x, 4.0)
print("harmonic oscillator:", np.round(E_ho, 4), " exact: 0.5 1.5 2.5 3.5")

a, V0 = 1.0, 1e6                                    # 'infinite' well |x| < a/2, width a
xw = np.linspace(0, 0.6, 3001)
E_iw = find_levels(lambda x: 0.0 if x < a / 2 else V0, xw, 50.0, dE=0.5)
print("infinite well      :", np.round(E_iw, 3), " exact:",
      np.round(np.arange(1, 4)**2 * np.pi**2 / (2 * a**2), 3))
print("  (finite V0 lets phi leak ~1/sqrt(2 V0) into the wall, so the well is slightly wider)")

# --- split-step Fourier ---------------------------------------------------------------------
xg = np.linspace(-50, 50, 2048, endpoint=False); dx = xg[1] - xg[0]
p = 2 * np.pi * np.fft.fftfreq(xg.size, d=dx)


def evolve(psi, V, dt, nsteps):
    halfV = np.exp(-1j * V * dt / 2); kin = np.exp(-1j * p**2 * dt / 2)
    for _ in range(nsteps):
        psi = halfV * np.fft.ifft(kin * np.fft.fft(halfV * psi))
    return psi


def norm(psi):
    return psi / np.sqrt(np.sum(abs(psi)**2) * dx)


s0, k0, tf = 1.0, 2.0, 5.0                          # initial width, momentum, final time
psi0 = norm(np.exp(-xg**2 / (4 * s0**2) + 1j * k0 * xg).astype(complex))
psi = evolve(psi0, np.zeros_like(xg), 0.01, int(tf / 0.01))
P = abs(psi)**2
mean = np.sum(xg * P) * dx; width = np.sqrt(np.sum((xg - mean)**2 * P) * dx)
print(f"\nfree packet at t={tf}: <x> = {mean:.4f} (exact {k0*tf}), "
      f"width = {width:.4f} (exact {s0*np.sqrt(1+(tf/(2*s0**2))**2):.4f}), "
      f"norm = {np.sum(P)*dx:.6f}")

V_ho = 0.5 * xg**2
psi = norm(np.exp(-(xg - 5)**2 / 2).astype(complex))    # coherent state displaced to x0 = 5
xs, ts = [], np.arange(0, 4 * np.pi, 0.1)
for _ in ts:
    xs.append(np.sum(xg * abs(psi)**2) * dx)
    psi = evolve(psi, V_ho, 0.01, 10)
print(f"coherent state: <x>(t) vs 5 cos t, max deviation {np.abs(np.array(xs) - 5*np.cos(ts)).max():.2e}")


# --- variational Monte Carlo ------------------------------------------------------------------
def vmc_energy(alpha, n=100_000, delta=1.0):
    x, E = 0.0, np.empty(n)
    for i in range(n + 1000):
        xn = x + rng.uniform(-delta, delta)
        if rng.random() < np.exp(-2 * alpha * (xn**2 - x**2)):   # |Psi|^2 ratio
            x = xn
        if i >= 1000:                                            # discard burn-in
            E[i - 1000] = alpha + x**2 * (0.5 - 2 * alpha**2)    # local energy
    return E.mean(), E.std()


print(f"\n{'alpha':>6s} {'<E_L>':>8s} {'std E_L':>8s} {'exact':>8s}")
alphas = [0.3, 0.4, 0.5, 0.6, 0.7]
vmc = [vmc_energy(al) for al in alphas]
for al, (E, s) in zip(alphas, vmc):
    print(f"{al:6.2f} {E:8.4f} {s:8.4f} {al/2 + 1/(8*al):8.4f}")
print("minimum, with zero variance, at alpha = 1/2: the exact ground state")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
axs[0].plot(xg, abs(psi0)**2, label="t = 0"); axs[0].plot(xg, P, label=f"t = {tf}")
axs[0].set(xlim=(-8, 22), title="free Gaussian (split-step)", xlabel="$x$"); axs[0].legend()
axs[1].plot(ts, xs, label=r"$\langle x\rangle$"); axs[1].plot(ts, 5 * np.cos(ts), "k--", lw=0.8)
axs[1].set(title="coherent state in HO", xlabel="$t$")
aa = np.linspace(0.25, 0.75, 100)
axs[2].plot(aa, aa / 2 + 1 / (8 * aa), "k", lw=0.8, label="exact")
axs[2].errorbar(alphas, [v[0] for v in vmc], yerr=[v[1] / 30 for v in vmc], fmt="o", ms=4,
                label="VMC (std/30)")
axs[2].set(title="variational energy", xlabel=r"$\alpha$"); axs[2].legend()
plt.tight_layout()
plt.show()
