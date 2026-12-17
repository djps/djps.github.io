"""
04  Solving the diffusion equation  dP/dt = D d^2P/dx^2      (notes §1.2, App. A6, lecture 5)

* Explicit (FTCS) scheme: stable only for r = D dt / dx^2 <= 1/2 (von Neumann)
* Crank-Nicolson: unconditionally stable, second order in dt and dx, tridiagonal solve
* Check against the fundamental solution P(x, t) = exp(-x^2 / 4Dt) / sqrt(4 pi D t)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

D, L, t0, t1 = 1.0, 20.0, 0.5, 2.0                 # start from the exact solution at t0


def exact(x, t):
    return np.exp(-x**2 / (4 * D * t)) / np.sqrt(4 * np.pi * D * t)


def grid(J, r):
    """J points on [-L/2, L/2]; whole number of steps to reach t1, r adjusted (down) to fit."""
    x = np.linspace(-L / 2, L / 2, J); dx = x[1] - x[0]
    nsteps = int(np.ceil((t1 - t0) * D / (r * dx**2)))
    return x, (t1 - t0) * D / (nsteps * dx**2), nsteps


def explicit(J, r):
    x, r, nsteps = grid(J, r)
    P = exact(x, t0)
    for _ in range(nsteps):
        P[1:-1] = P[1:-1] + r * (P[2:] - 2 * P[1:-1] + P[:-2])   # P = 0 at both ends
    return x, P


def crank_nicolson(J, r):
    x, r, nsteps = grid(J, r)
    P = exact(x, t0)
    ab = np.zeros((3, J))                         # A in banded form: (1, 1) diagonals
    ab[0, 1:], ab[1, :], ab[2, :-1] = -r, 2 * (1 + r), -r
    ab[0, 1] = ab[2, -2] = 0; ab[1, 0] = ab[1, -1] = 1          # Dirichlet rows
    for _ in range(nsteps):
        rhs = np.zeros(J)
        rhs[1:-1] = r * P[:-2] + 2 * (1 - r) * P[1:-1] + r * P[2:]
        P = solve_banded((1, 1), ab, rhs)
    return x, P


# --- stability: r just below and above 1/2 (round-off grows by |1 - 4r| per step) --
for r in [0.49, 0.55]:
    x, P = explicit(201, r)
    print(f"explicit r = {r}: max error {np.abs(P - exact(x, t1)).max():.2e}")
x, P = crank_nicolson(201, 5.0)
print(f"Crank-Nicolson r = 5.0: max error {np.abs(P - exact(x, t1)).max():.2e}")

# --- convergence in dx (fixed r, so dt ~ dx^2 for both schemes) -------------
print(f"\n{'J':>5s} {'dx':>8s} {'explicit':>10s} {'CN':>10s}")
Js, err_ex, err_cn = [51, 101, 201, 401], [], []
for J in Js:
    x, Pe = explicit(J, 0.4)
    x, Pc = crank_nicolson(J, 0.4)
    err_ex.append(np.abs(Pe - exact(x, t1)).max()); err_cn.append(np.abs(Pc - exact(x, t1)).max())
    print(f"{J:5d} {x[1]-x[0]:8.4f} {err_ex[-1]:10.2e} {err_cn[-1]:10.2e}")
dxs = L / (np.array(Js) - 1)
print("observed order in dx: explicit %.2f, CN %.2f  (expected 2)"
      % (np.polyfit(np.log(dxs), np.log(err_ex), 1)[0], np.polyfit(np.log(dxs), np.log(err_cn), 1)[0]))

# --- plots ------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
xx = np.linspace(-L / 2, L / 2, 400)
axs[0].plot(xx, exact(xx, t0), "k:", label=f"exact, t={t0}")
axs[0].plot(xx, exact(xx, t1), "k-", label=f"exact, t={t1}")
x, P = crank_nicolson(101, 2.0); axs[0].plot(x, P, "o", ms=3, label="CN, r=2")
x, P = explicit(101, 0.4); axs[0].plot(x, P, "s", ms=3, mfc="none", label="explicit, r=0.4")
axs[0].set(xlabel="$x$", ylabel="$P$"); axs[0].legend()
x, P = explicit(201, 0.55)
axs[1].plot(x, P); axs[1].set(title="explicit, r = 0.55: unstable", xlabel="$x$")
plt.tight_layout()
plt.show()
