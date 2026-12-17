"""
01  Pseudo-random number generators                         (notes §1.1, lecture 1)

* Linear congruential generator (LCG)     x_{n+1} = (a x_n + b) mod c
* Generalised feedback shift register     x_n = x_{n-p} XOR x_{n-q}
* Uniformity tests: chi-squared and Kolmogorov-Smirnov (scipy.stats)
* Correlations: successive pairs (x_n, x_{n+1}) of a poor LCG lie on lines
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(12345)          # good practice: own generator, fixed seed


def lcg(a, b, c, x0, n):
    """n numbers in [0, 1) from the LCG x_{n+1} = (a x_n + b) mod c."""
    x, out = x0, np.empty(n)
    for i in range(n):
        x = (a * x + b) % c
        out[i] = x / c
    return out


def lcg_period(a, b, c, x0):
    """Number of steps before the LCG returns to a value it has already produced."""
    seen, x, n = {}, x0, 0
    while x not in seen:
        seen[x] = n
        x = (a * x + b) % c
        n += 1
    return n - seen[x]


def gfsr(p, q, n, bits=31):
    """Shift-register generator x_n = x_{n-p} ^ x_{n-q}; first p values seeded by another generator."""
    x = list(rng.integers(0, 2**bits, size=p))
    for i in range(p, p + n):
        x.append(x[i - p] ^ x[i - q])
    return np.array(x[p:]) / 2**bits


# --- period: worked example from the lecture, and a full-period choice -------------------
print("period of LCG a=7,  b=0, c=10, x0=1 :", lcg_period(7, 0, 10, 1))      # short: 4
print("period of LCG a=65, b=1, c=2048     :", lcg_period(65, 1, 2048, 1))   # full: 2048
print("worked XOR example: 6 ^ 11 =", 6 ^ 11)                                 # 0110 ^ 1011 = 1101 = 13

# --- uniformity tests ----------------------------------------------------------------------
n, nbins = 20_000, 20
samples = {
    "poor LCG (65, 1, 2048)": lcg(65, 1, 2048, 1, n),
    "RANDU (65539, 0, 2^31)": lcg(65539, 0, 2**31, 1, n),
    "GFSR (p, q) = (250, 103)": gfsr(250, 103, n),
    "numpy PCG64": rng.random(n),
}
print(f"\n{'generator':28s} {'chi^2':>8s} {'p(chi^2)':>9s} {'KS D':>8s} {'p(KS)':>7s}")
for name, u in samples.items():
    counts, _ = np.histogram(u, bins=nbins, range=(0, 1))
    chi2, p_chi2 = stats.chisquare(counts)               # expected n/nbins in each bin
    ks = stats.kstest(u, "uniform")                      # compare with the uniform CDF
    print(f"{name:28s} {chi2:8.2f} {p_chi2:9.3f} {ks.statistic:8.4f} {ks.pvalue:7.3f}")
print("A tiny chi^2 (p ~ 1) is as suspicious as a huge one: the poor LCG is 'too uniform'.")

# --- independence: successive pairs and RANDU's planes in 3D ---------------------------------
fig = plt.figure(figsize=(11, 3.6))
ax = fig.add_subplot(1, 3, 1)
r = samples["poor LCG (65, 1, 2048)"][:2000]
ax.plot(r[:-1], r[1:], ".", ms=2)
ax.set(title="poor LCG: $(x_n, x_{n+1})$", xlabel="$x_n$", ylabel="$x_{n+1}$")
ax = fig.add_subplot(1, 3, 2)
r = samples["numpy PCG64"][:2000]
ax.plot(r[:-1], r[1:], ".", ms=2)
ax.set(title="PCG64: $(x_n, x_{n+1})$", xlabel="$x_n$")
ax = fig.add_subplot(1, 3, 3, projection="3d")
r = samples["RANDU (65539, 0, 2^31)"]
ax.scatter(r[:-2], r[1:-1], r[2:], s=1)
ax.view_init(elev=10, azim=-130)                          # look along the 15 planes
ax.set_title("RANDU triples lie on 15 planes")
plt.tight_layout()
plt.show()
