"""
09  DFT, FFT, sampling and Green's functions                 (notes §3.3-3.6, lectures 11-12)

* Direct DFT  g_k = sum_n f_n e^{-2 pi i k n / N}  costs O(N^2); inverse carries the 1/N
* Recursive radix-2 Cooley-Tukey FFT, O(N log N), checked and timed against numpy.fft
* Sampling at f_s: a tone above f_s/2 aliases to |f - m f_s|; a Hann window reduces leakage
* Green's function of the RC circuit  dq/dt + q = f(t):  G(t) = e^{-t} Theta(t),
  so q = G * f, computed with the FFT and compared with the analytic step response
"""
import time
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def dft(f):
    N = len(f)
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)    # N x N matrix: O(N^2)
    return W @ f


def fft_rec(f):
    N = len(f)
    if N == 1:
        return f.astype(complex)
    ge, go = fft_rec(f[0::2]), fft_rec(f[1::2])
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([ge + W * go, ge - W * go])


# --- worked 4-point example and checks ---------------------------------------------------
f4 = np.array([1.0, 2.0, 0.0, -1.0])
print("4-point DFT of", f4, "->", np.round(dft(f4), 10))
f = rng.random(1024)
print("DFT == numpy.fft:", np.allclose(dft(f), np.fft.fft(f)),
      "| FFT == numpy.fft:", np.allclose(fft_rec(f), np.fft.fft(f)),
      "| ifft(fft(f)) == f:", np.allclose(np.fft.ifft(np.fft.fft(f)), f))

print(f"\n{'N':>6s} {'DFT (ms)':>10s} {'recursive FFT':>14s} {'numpy.fft':>10s}")
for p in [6, 8, 10, 12]:
    N = 2**p; f = rng.random(N); row = []
    for fn in (dft, fft_rec, np.fft.fft):
        t0 = time.perf_counter(); fn(f); row.append(1e3 * (time.perf_counter() - t0))
    print(f"{N:6d} {row[0]:10.2f} {row[1]:14.2f} {row[2]:10.3f}")

# --- aliasing and windowing -----------------------------------------------------------------
fs, T = 100.0, 2.0
t = np.arange(0, T, 1 / fs)
x = np.sin(2 * np.pi * 13.3 * t) + 0.5 * np.sin(2 * np.pi * 70 * t)   # 70 Hz > fs/2 = 50 Hz
fr = np.fft.rfftfreq(t.size, 1 / fs)
X_rect = np.abs(np.fft.rfft(x))
X_hann = np.abs(np.fft.rfft(x * np.hanning(t.size)))
is_max = np.r_[False, (X_hann[1:-1] > X_hann[:-2]) & (X_hann[1:-1] > X_hann[2:]), False]
peaks = fr[is_max][np.argsort(X_hann[is_max])[-2:]]          # two largest local maxima
print(f"\nsampled at {fs} Hz: spectral peaks at {sorted(np.round(peaks, 1))} Hz "
      f"(13.3 Hz and the alias 100 - 70 = 30 Hz)")

# --- Green's function for the RC circuit -------------------------------------------------
dt = 0.01
tt = np.arange(0, 40, dt)
f_src = ((tt > 2) & (tt < 10)).astype(float)                       # rectangular voltage pulse
G = np.exp(-tt)                                                    # e^{-t} Theta(t)
Nfft = 2 * tt.size                                                 # zero-pad: no wrap-around
q = np.fft.irfft(np.fft.rfft(G, Nfft) * np.fft.rfft(f_src, Nfft), Nfft)[:tt.size] * dt
q_exact = np.where(tt < 2, 0, np.where(tt < 10, 1 - np.exp(-(tt - 2)),
                                       (np.exp(8) - 1) * np.exp(-(tt - 2))))
print(f"RC circuit via FFT convolution: max error {np.abs(q - q_exact).max():.3e} (O(dt))")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
axs[0].semilogy(fr, X_rect, label="rectangular"); axs[0].semilogy(fr, X_hann, label="Hann")
axs[0].set(title="aliasing and leakage", xlabel="frequency (Hz)"); axs[0].legend()
axs[1].plot(tt, f_src, label="source $f(t)$"); axs[1].plot(tt, q, label="$q = G*f$ (FFT)")
axs[1].plot(tt, q_exact, "k--", lw=0.8, label="analytic")
axs[1].set(xlim=(0, 20), xlabel="$t$", title="RC circuit"); axs[1].legend()
plt.tight_layout()
plt.show()
