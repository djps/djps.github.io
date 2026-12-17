"""
07  Metropolis algorithm and the 2D Ising model              (notes §2.2, App. A8, lecture 8)

* Metropolis for an arbitrary (unnormalised) density: accept with min(1, p_new / p_old)
* Ising model  H = -J sum_<ij> s_i s_j  on an L x L periodic lattice, J = k_B = 1
  Delta E = 2 s_k sum_nn s_j, only exp(-4 beta) and exp(-8 beta) are ever needed
* Energy, |magnetisation|, heat capacity and susceptibility against T;
  Onsager: T_c = 2 / ln(1 + sqrt 2) = 2.269
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)


# --- Metropolis for any density, checked on a Gaussian ---------------------------------------
def metropolis(logp, x0, delta, n):
    x, lp = x0, logp(x0)
    out, acc = np.empty(n), 0
    for i in range(n):
        xn = x + rng.uniform(-delta, delta)
        lpn = logp(xn)
        if np.log(rng.random()) < lpn - lp:
            x, lp, acc = xn, lpn, acc + 1
        out[i] = x                                   # store x even if rejected
    return out, acc / n


s, a = metropolis(lambda x: -x**2 / 2, 0.0, 2.5, 100_000)
print(f"Metropolis on N(0,1): mean {s.mean():+.3f}, var {s.var():.3f}, acceptance {a:.2f}")


# --- Ising model -------------------------------------------------------------------------
def sweep(S, beta):
    """One Monte Carlo sweep = L*L single-spin Metropolis updates at random sites."""
    L = S.shape[0]
    boltz = {4: np.exp(-4 * beta), 8: np.exp(-8 * beta)}
    for _ in range(L * L):
        i, j = rng.integers(L, size=2)
        nn = S[(i + 1) % L, j] + S[i - 1, j] + S[i, (j + 1) % L] + S[i, j - 1]
        dE = 2 * S[i, j] * nn
        if dE <= 0 or rng.random() < boltz[dE]:
            S[i, j] = -S[i, j]


def energy(S):
    return -np.sum(S * (np.roll(S, 1, 0) + np.roll(S, 1, 1)))    # each bond once


L, n_eq, n_meas = 16, 300, 1000
Ts = np.array([1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.7, 3.0, 3.5])
S = np.ones((L, L), dtype=int)                       # start ordered, at low T
res = []
print(f"\nIsing L = {L}  ({n_eq} equilibration + {n_meas} measurement sweeps per T)")
print(f"{'T':>5s} {'e':>8s} {'|m|':>7s} {'c':>7s} {'chi':>7s}")
for T in Ts:                                         # reuse the last state: anneal upwards
    beta = 1 / T
    for _ in range(n_eq):
        sweep(S, beta)
    E, M = np.empty(n_meas), np.empty(n_meas)
    for k in range(n_meas):
        sweep(S, beta)
        E[k], M[k] = energy(S), abs(S.sum())
    N = L * L
    e, m = E.mean() / N, M.mean() / N
    c = beta**2 * E.var() / N                        # C = (<E^2> - <E>^2) / (k_B T^2)
    chi = beta * M.var() / N
    res.append((e, m, c, chi))
    print(f"{T:5.2f} {e:8.3f} {m:7.3f} {c:7.3f} {chi:7.3f}")
res = np.array(res)
Tc = 2 / np.log(1 + np.sqrt(2))
print(f"heat-capacity peak at T = {Ts[res[:, 2].argmax()]}, Onsager T_c = {Tc:.3f} "
      "(finite L shifts and rounds the peak)")

fig, axs = plt.subplots(1, 5, figsize=(15, 3))
TT = np.linspace(1.4, Tc, 200)
for ax, k, lab in zip(axs, range(4), ["$e$", r"$\langle|m|\rangle$", "$c$", r"$\chi$"]):
    ax.plot(Ts, res[:, k], "o-", ms=3); ax.axvline(Tc, color="k", lw=0.6, ls="--")
    ax.set(xlabel="$T$", title=lab)
axs[1].plot(TT, (1 - np.sinh(2 / TT)**-4)**0.125, "k", lw=0.8)   # Onsager magnetisation
axs[4].imshow(S, cmap="gray"); axs[4].set(title=f"spins at T = {Ts[-1]}", xticks=[], yticks=[])
plt.tight_layout()
plt.show()
