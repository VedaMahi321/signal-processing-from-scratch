"""Linear vs circular convolution, correlation, overlap-add.

Linear:    y[n] = sum_k x[k] h[n - k],          length Lx + Lh - 1
Circular:  y[n] = sum_k x[k] h[(n - k) mod N],  computed as IFFT(X . H)
Circular convolution equals linear convolution when both inputs are
zero-padded to N >= Lx + Lh - 1 (no wrap-around).
Cross-correlation r[l] = sum_n x[n + l] y*[n] is convolution with the
time-reversed conjugate: r = x * conj(y[-n]).
Overlap-add: cut x into blocks of length L, convolve each block with h by
FFT of size >= L + Lh - 1, and add the overlapping tails.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)


def conv_direct(x, h):
    y = np.zeros(len(x) + len(h) - 1, dtype=np.result_type(x, h))
    for k, xk in enumerate(x):           # each input sample adds a scaled copy of h
        y[k:k + len(h)] += xk * h
    return y


def circ_conv_direct(x, h, N):
    x = np.pad(x, (0, N - len(x)))
    h = np.pad(h, (0, N - len(h)))
    return np.array([sum(x[k] * h[(n - k) % N] for k in range(N)) for n in range(N)])


def circ_conv_fft(x, h, N):
    return np.fft.ifft(np.fft.fft(x, N) * np.fft.fft(h, N))


def overlap_add(x, h, L):
    Nfft = 1 << int(np.ceil(np.log2(L + len(h) - 1)))
    Hf = np.fft.fft(h, Nfft)
    y = np.zeros(len(x) + len(h) - 1, dtype=complex)
    for start in range(0, len(x), L):
        block = x[start:start + L]
        yb = np.fft.ifft(np.fft.fft(block, Nfft) * Hf)[: len(block) + len(h) - 1]
        y[start:start + len(yb)] += yb
    return y


rng = np.random.default_rng(2)
x = rng.standard_normal(40)
h = rng.standard_normal(12)

e_lin = np.max(np.abs(conv_direct(x, h) - np.convolve(x, h)))
N_short = 40                                      # too short: tail wraps around
e_circ = np.max(np.abs(circ_conv_direct(x, h, N_short) - circ_conv_fft(x, h, N_short)))
N_ok = len(x) + len(h) - 1
e_pad = np.max(np.abs(circ_conv_fft(x, h, N_ok) - np.convolve(x, h)))
wrap = np.max(np.abs(circ_conv_fft(x, h, N_short)[: len(h) - 1] - np.convolve(x, h)[: len(h) - 1]))

# correlation as convolution with the reversed conjugate
y = rng.standard_normal(25) + 1j * rng.standard_normal(25)
xc = x + 0j
r_conv = np.convolve(xc, np.conj(y[::-1]))
r_ref = np.correlate(xc, y, mode="full")
e_corr = np.max(np.abs(r_conv - r_ref))

# overlap-add on a long signal
xl = rng.standard_normal(10_000)
hl = rng.standard_normal(101)
e_ola = np.max(np.abs(overlap_add(xl, hl, 512) - np.convolve(xl, hl)))

fig, ax = plt.subplots(2, 1, figsize=(8, 5.5))
ax[0].plot(np.convolve(x, h), "o-", label="linear (length 51)")
ax[0].plot(np.real(circ_conv_fft(x, h, N_short)), "s--", label="circular N = 40 (wrapped)")
ax[0].legend(); ax[0].set_title("Linear vs circular convolution"); ax[0].set_xlabel("n")
lag = np.arange(-len(y) + 1, len(x))
ax[1].plot(lag, np.abs(r_ref), ".-"); ax[1].set_xlabel("lag"); ax[1].set_title("|cross-correlation|")
fig.tight_layout(); fig.savefig(FIG / "convolution.png", dpi=120)

checks = [("direct linear conv vs numpy.convolve", e_lin),
          ("circular conv: direct sum vs FFT (N=40)", e_circ),
          ("zero-padded circular (N=51) vs linear", e_pad),
          ("correlation via reversed conjugate vs numpy.correlate", e_corr),
          ("overlap-add (L=512) vs numpy.convolve, 10000 samples", e_ola)]
ok = True
for name, e in checks:
    good = e < 1e-9
    ok &= good
    print(f"{name}: max error {e:.2e}  {'PASS' if good else 'FAIL'}")
good = wrap > 1e-3
ok &= good
print(f"wrap-around visible when N=40 < 51 (first {len(h)-1} samples differ by {wrap:.2f})  {'PASS' if good else 'FAIL'}")
sys.exit(0 if ok else 1)
