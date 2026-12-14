"""DFT from scratch: naive O(N^2) sum, recursive radix-2 FFT, numpy.fft.

    X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2 pi k n / N)

Radix-2 decimation in time splits x into even and odd samples:
    X[k]       = E[k] + W^k O[k]
    X[k + N/2] = E[k] - W^k O[k],   W = exp(-j 2 pi / N),
so an N-point DFT costs two N/2-point DFTs plus N/2 butterflies:
O(N log2 N) instead of O(N^2).
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)


def dft_naive(x):
    N = len(x)
    n = np.arange(N)
    # DFT matrix W[k, n] = exp(-j 2 pi k n / N); N^2 complex multiplies
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W @ x


def dft_loops(x):
    """Same sum written as two loops (slow, only for the timing plot)."""
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        s = 0j
        for n in range(N):
            s += x[n] * np.exp(-2j * np.pi * k * n / N)
        X[k] = s
    return X


def fft_radix2(x):
    N = len(x)
    if N == 1:
        return np.array(x, dtype=complex)
    if N % 2:
        raise ValueError("length must be a power of 2")
    E = fft_radix2(x[0::2])
    O = fft_radix2(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(N // 2) / N) * O   # twiddle factors W^k
    return np.concatenate([E + tw, E - tw])


rng = np.random.default_rng(1)
N = 1024
x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
X_ref = np.fft.fft(x)
err_naive = np.max(np.abs(dft_naive(x) - X_ref))
err_fft = np.max(np.abs(fft_radix2(x) - X_ref))

# timing: loop DFT vs recursive FFT vs numpy
sizes = [16, 32, 64, 128, 256, 512]
t_loop, t_rad, t_np = [], [], []
for M in sizes:
    v = rng.standard_normal(M) + 0j
    for f, store in ((dft_loops, t_loop), (fft_radix2, t_rad), (np.fft.fft, t_np)):
        t0 = time.perf_counter(); f(v); store.append(time.perf_counter() - t0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(sizes, t_loop, "o-", label="DFT, two loops  O(N^2)")
ax.loglog(sizes, t_rad, "s-", label="recursive radix-2 FFT  O(N log N)")
ax.loglog(sizes, t_np, "^-", label="numpy.fft.fft")
ax.set_xlabel("N"); ax.set_ylabel("time (s)"); ax.grid(True, which="both", alpha=0.3); ax.legend()
ax.set_title("Run time (one run each, this machine)")
fig.tight_layout(); fig.savefig(FIG / "dft_timing.png", dpi=120)

for M, a, b, c in zip(sizes, t_loop, t_rad, t_np):
    print(f"N={M:4d}: loops {a*1e3:9.2f} ms   radix-2 {b*1e3:7.3f} ms   numpy {c*1e3:7.4f} ms")
tol = 1e-9 * N           # rounding grows with N; values here are ~sqrt(N)*1
ok1, ok2 = err_naive < tol, err_fft < tol
print(f"max error naive DFT vs numpy.fft (N={N}): {err_naive:.2e}  {'PASS' if ok1 else 'FAIL'}")
print(f"max error radix-2 FFT vs numpy.fft (N={N}): {err_fft:.2e}  {'PASS' if ok2 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2) else 1)
