"""
02  Sampling non-uniform distributions                       (notes §1.1, lecture 2)

* Inverse transform:  x = F^{-1}(r),  e.g. exponential p(x) = a e^{-a x}  ->  x = -ln(1 - r)/a
* Box-Muller:         rho = sqrt(-2 ln(1 - r2)), phi = 2 pi r1  ->  two independent N(0, 1)
* Acceptance-rejection for an arbitrary density with a constant envelope
Always check by overlaying the target density on a normalised histogram.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
n = 100_000

# --- inverse transform: exponential with alpha = 2 ----------------------------------------
alpha = 2.0
x_exp = -np.log(1 - rng.random(n)) / alpha
print(f"exponential: sample mean {x_exp.mean():.4f}  (exact 1/alpha = {1/alpha})")

# --- inverse transform: linear density p(x) = 2x on [0, 1]  ->  F(x) = x^2, x = sqrt(r) -----
x_lin = np.sqrt(rng.random(n))
print(f"linear p=2x: sample mean {x_lin.mean():.4f}  (exact 2/3 = {2/3:.4f})")

# --- Box-Muller ---------------------------------------------------------------------------
r1, r2 = rng.random(n), rng.random(n)
rho, phi = np.sqrt(-2 * np.log(1 - r2)), 2 * np.pi * r1
g1, g2 = rho * np.cos(phi), rho * np.sin(phi)
print(f"Box-Muller: mean {g1.mean():+.4f}, var {g1.var():.4f}, corr(g1, g2) {np.corrcoef(g1, g2)[0, 1]:+.4f}")


# --- acceptance-rejection: p(x) proportional to sin^2(3x) e^{-x^2/2} on [-3, 3] -------------
def p_target(x):
    return np.sin(3 * x)**2 * np.exp(-x**2 / 2)


a, b, pmax = -3.0, 3.0, 1.0                     # envelope: constant pmax >= p(x) on [a, b]
x_try = rng.uniform(a, b, n)
y_try = rng.uniform(0, pmax, n)
x_ar = x_try[y_try < p_target(x_try)]           # keep the points under the curve
Z = np.trapz(p_target(np.linspace(a, b, 2001)), np.linspace(a, b, 2001))
print(f"acceptance-rejection: acceptance rate {x_ar.size/n:.3f} "
      f"(expected area ratio {Z/((b-a)*pmax):.3f})")

# --- check by histogram ------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
xx = np.linspace(0, 4, 200)
axs[0].hist(x_exp, bins=80, range=(0, 4), density=True, alpha=0.6)
axs[0].plot(xx, alpha * np.exp(-alpha * xx)); axs[0].set_title("inverse transform: exp")
xx = np.linspace(0, 1, 200)
axs[1].hist(x_lin, bins=50, density=True, alpha=0.6)
axs[1].plot(xx, 2 * xx); axs[1].set_title("inverse transform: $p=2x$")
xx = np.linspace(-4, 4, 200)
axs[2].hist(g1, bins=80, density=True, alpha=0.6)
axs[2].plot(xx, np.exp(-xx**2 / 2) / np.sqrt(2 * np.pi)); axs[2].set_title("Box-Muller")
xx = np.linspace(a, b, 400)
axs[3].hist(x_ar, bins=120, density=True, alpha=0.6)
axs[3].plot(xx, p_target(xx) / Z); axs[3].set_title("acceptance-rejection")
plt.tight_layout()
plt.show()
