"""
06  Monte Carlo integration                                  (notes §2.2, lectures 7-8)

* Hit-or-miss and sample-mean estimates of pi, with the standard error sigma / sqrt(n)
* The bootstrap: error bars for any estimator by resampling the data
* Volume of the d-dimensional unit ball: MC error ~ n^{-1/2} in any d,
  grid (midpoint) error ~ n^{-2/d}
* Importance sampling: draw from g(x) close in shape to f(x), average f/g
"""
import numpy as np
from math import gamma, pi

rng = np.random.default_rng(2)
n = 100_000

# --- hit-or-miss vs sample mean for pi -----------------------------------------------------
x = rng.random((n, 2))
inside = (x**2).sum(axis=1) <= 1.0
pi_hm, err_hm = 4 * inside.mean(), 4 * inside.std(ddof=1) / np.sqrt(n)
fx = 4 * np.sqrt(1 - rng.random(n)**2)             # pi = int_0^1 4 sqrt(1 - x^2) dx
pi_sm, err_sm = fx.mean(), fx.std(ddof=1) / np.sqrt(n)
print(f"hit-or-miss : pi = {pi_hm:.5f} +/- {err_hm:.5f}   (true error {abs(pi_hm-pi):.5f})")
print(f"sample mean : pi = {pi_sm:.5f} +/- {err_sm:.5f}   (true error {abs(pi_sm-pi):.5f})")

# --- bootstrap: error of the median of fx (no simple formula) --------------------------------
data = fx[:2000]
G = [np.median(rng.choice(data, size=data.size)) for _ in range(1000)]
print(f"bootstrap   : median of f = {np.median(data):.4f} +/- {np.std(G):.4f}")
G = [rng.choice(data, size=data.size).mean() for _ in range(1000)]
print(f"bootstrap   : mean   of f = {data.mean():.4f} +/- {np.std(G):.4f}  "
      f"(formula: {data.std(ddof=1)/np.sqrt(data.size):.4f})")

# --- d-dimensional unit ball: MC vs grid with the same number of points ---------------------
print(f"\n{'d':>3s} {'exact':>9s} {'MC':>9s} {'MC err':>9s} {'grid':>9s} {'grid err':>9s}")
for d in [2, 4, 6, 8, 10]:
    V = pi**(d / 2) / gamma(d / 2 + 1)
    pts = rng.uniform(-1, 1, (n, d))
    hit = (pts**2).sum(axis=1) <= 1
    V_mc = 2**d * hit.mean()
    m = int(round(n**(1 / d)))                       # m points per axis, m^d <= ~n in total
    c = -1 + (2 * np.arange(m) + 1) / m              # midpoints of m cells on [-1, 1]
    r2 = sum(np.meshgrid(*([c**2] * d), sparse=True))
    V_grid = 2**d * (r2 <= 1).mean()
    print(f"{d:3d} {V:9.4f} {V_mc:9.4f} {abs(V_mc-V):9.4f} {V_grid:9.4f} {abs(V_grid-V):9.4f}")
print("in high d the grid has very few points per axis and loses to Monte Carlo")

# --- importance sampling: I = int_0^inf x^2 e^{-x} / (1 + x) dx ------------------------------
# uniform sampling on [0, 20] versus sampling from g(x) = e^{-x} (inverse transform)
f = lambda x: x**2 * np.exp(-x) / (1 + x)
xu = rng.uniform(0, 20, n); fu = 20 * f(xu)
xg = -np.log(1 - rng.random(n)); fg = f(xg) / np.exp(-xg)
print(f"\nimportance sampling: uniform  I = {fu.mean():.5f} +/- {fu.std(ddof=1)/np.sqrt(n):.5f}")
print(f"                     g = e^-x I = {fg.mean():.5f} +/- {fg.std(ddof=1)/np.sqrt(n):.5f}")
