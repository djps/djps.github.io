"""
08  Fourier series, convolution and correlation              (notes §3.1-3.2, lectures 9-10)

* Partial sums of the square wave 4/pi sum_{k odd} sin(kt)/k: coefficients decay as 1/k,
  the Gibbs overshoot stays at ~9% of the jump
* Triangle wave: continuous, coefficients decay as 1/k^2, no overshoot
* Parseval: (1/2pi) int |f|^2 dt = sum |c_k|^2
* Convolution theorem: two Gaussians convolve to a Gaussian with variances added
* Cross-correlation finds an echo buried in noise
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
t = np.linspace(-np.pi, np.pi, 20_001)


def square_partial(t, K):
    k = np.arange(1, K + 1, 2)[:, None]               # odd k only
    return 4 / np.pi * (np.sin(k * t) / k).sum(axis=0)


def triangle_partial(t, K):                           # |t| on [-pi, pi]
    k = np.arange(1, K + 1, 2)[:, None]
    return np.pi / 2 - 4 / np.pi * (np.cos(k * t) / k**2).sum(axis=0)


print(f"{'K':>5s} {'square overshoot':>17s} {'triangle max err':>17s}")
for K in [5, 21, 101, 501]:
    print(f"{K:5d} {square_partial(t, K).max() - 1:17.4f} "
          f"{np.abs(triangle_partial(t, K) - np.abs(t)).max():17.4f}")
print("square overshoot -> 0.179 = 9% of the jump 2 (Gibbs); triangle error -> 0 like 1/K")

# Parseval for the square wave: (1/2pi) int f^2 = 1;  sum |c_k|^2 = 2 sum_{k odd} (2/(pi k))^2
k = np.arange(1, 200_001, 2)
print(f"Parseval: 1 = {2 * np.sum((2 / (np.pi * k))**2):.6f}")

# --- convolution theorem with the FFT ---------------------------------------------------------
x = np.linspace(-20, 20, 4096, endpoint=False); dx = x[1] - x[0]
gauss = lambda x, s: np.exp(-x**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)
f, g = gauss(x, 1.0), gauss(x, 2.0)
h = np.fft.fftshift(np.fft.ifft(np.fft.fft(f) * np.fft.fft(g)).real) * dx
h = np.roll(h, 1 - (x.size % 2))                     # align the zero of the circular convolution
print(f"convolution theorem: max |f*g - N(0, 1+4)| = {np.abs(h - gauss(x, np.sqrt(5))).max():.2e}")

# --- echo in noise via cross-correlation (try 0.2: the peak is then often lost) ---
ts = np.linspace(0, 1, 4096)
r = np.sin(2 * np.pi * (50 * ts + 200 * ts**2)) * (ts < 0.1)      # chirp pulse
td = 0.43
e = 0.4 * np.interp(ts - td, ts, r, left=0) + rng.normal(0, 1, ts.size)
C = np.correlate(e, r, mode="full")[r.size - 1:]                  # lags >= 0
print(f"echo: true delay {td}, estimated {ts[np.argmax(C)]:.4f}")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for K in [1, 5, 21, 101]:
    axs[0].plot(t, square_partial(t, K), lw=1, label=f"K={K}")
axs[0].set(title="square wave: Gibbs phenomenon", xlabel="$t$"); axs[0].legend(fontsize=8)
kk = np.arange(1, 60, 2)
axs[1].loglog(kk, 4 / (np.pi * kk), "o", ms=3, label="square, $1/k$")
axs[1].loglog(kk, 4 / (np.pi * kk**2), "s", ms=3, label="triangle, $1/k^2$")
axs[1].set(title="coefficient decay", xlabel="$k$"); axs[1].legend()
axs[2].plot(ts, e, lw=0.4, color="0.7", label="signal + noise")
axs[2].plot(ts, C / np.abs(C).max() * 4, label="correlation (scaled)")
axs[2].axvline(td, color="k", ls="--", lw=0.8); axs[2].set(xlabel="lag (s)"); axs[2].legend(fontsize=8)
plt.tight_layout()
plt.show()
