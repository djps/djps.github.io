"""
05  Quadrature in one dimension                              (notes §2.1, lecture 6)

* Rectangle (O(dx)), trapezoidal (O(dx^2)) and Simpson (O(dx^4)) rules on n subintervals
* Measure the convergence order from a log-log fit of error against n
* Richardson extrapolation: (4 T(dx/2) - T(dx)) / 3 cancels the dx^2 term (-> Simpson)
* When the rates fail: an integrand with a sqrt singularity in its derivative
"""
import numpy as np
import matplotlib.pyplot as plt


def rect(f, a, b, n):
    x = np.linspace(a, b, n + 1); dx = (b - a) / n
    return dx * f(x[:-1]).sum()


def trap(f, a, b, n):
    fx = f(np.linspace(a, b, n + 1)); dx = (b - a) / n
    return dx * (fx.sum() - 0.5 * (fx[0] + fx[-1]))


def simpson(f, a, b, n):                          # n must be even
    fx = f(np.linspace(a, b, n + 1)); dx = (b - a) / n
    return dx / 3 * (fx[0] + 4 * fx[1:-1:2].sum() + 2 * fx[2:-1:2].sum() + fx[-1])


rules = {"rectangle": rect, "trapezoidal": trap, "Simpson": simpson}
ns = 2**np.arange(2, 11)

# --- worked example from the slides: int_0^1 e^x dx = e - 1 ----------------------------------
f, a, b, exact = np.exp, 0.0, 1.0, np.e - 1
print(f"{'n':>5s}" + "".join(f"{k:>14s}" for k in rules))
errs = {k: [] for k in rules}
for n in ns:
    for k, rule in rules.items():
        errs[k].append(abs(rule(f, a, b, n) - exact))
    print(f"{n:5d}" + "".join(f"{errs[k][-1]:14.3e}" for k in rules))
for k in rules:
    print(f"{k:12s} observed order {-np.polyfit(np.log(ns), np.log(errs[k]), 1)[0]:.2f}")

# --- Richardson extrapolation of the trapezoidal rule --------------------------------------
n = 8
T1, T2 = trap(f, a, b, n), trap(f, a, b, 2 * n)
R = (4 * T2 - T1) / 3
print(f"\nRichardson: T(n={n}) err {abs(T1-exact):.2e}, T(n={2*n}) err {abs(T2-exact):.2e}, "
      f"extrapolated err {abs(R-exact):.2e}  (= Simpson n={2*n}: {abs(simpson(f,a,b,2*n)-exact):.2e})")

# --- when the rates fail: int_0^1 sqrt(x) dx = 2/3 ----------------------------------------
g, gexact = np.sqrt, 2 / 3
errs_g = {k: [abs(rule(g, 0, 1, n) - gexact) for n in ns] for k, rule in rules.items()}
for k in rules:
    print(f"sqrt(x): {k:12s} order {-np.polyfit(np.log(ns), np.log(errs_g[k]), 1)[0]:.2f}")
print("(derivative is infinite at x = 0, so trapezoidal and Simpson both drop to order 1.5)")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for k in rules:
    axs[0].loglog(ns, errs[k], "o-", ms=3, label=k)
    axs[1].loglog(ns, errs_g[k], "o-", ms=3, label=k)
axs[0].set(title=r"$\int_0^1 e^x\,dx$", xlabel="$n$", ylabel="|error|"); axs[0].legend()
axs[1].set(title=r"$\int_0^1 \sqrt{x}\,dx$", xlabel="$n$")
plt.tight_layout()
plt.show()
