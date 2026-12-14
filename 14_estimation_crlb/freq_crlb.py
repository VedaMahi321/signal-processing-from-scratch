"""Frequency estimation of a complex tone, compared with the Cramer-Rao bound.

Model: x[n] = A exp(j (2 pi f n + phi)) + w[n],  n = 0..N-1,
w complex white Gaussian, variance sigma^2, SNR = A^2 / sigma^2.
CRLB for f in cycles/sample with A and phi unknown (Rife and Boorstyn, IEEE
Trans. Inf. Theory, 1974; the real-tone case is in Kay, Estimation Theory, ch. 3):
    var(f^) >= 6 / ( (2 pi)^2 SNR N (N^2 - 1) )
The maximum-likelihood estimator is the location of the periodogram peak.
Practical version: FFT zero-padded to P*N points, take the largest bin,
then fit a parabola through the peak and its two neighbours:
    delta = 0.5 (y[-1] - y[+1]) / (y[-1] - 2 y[0] + y[+1]),  f^ = (k + delta) / (P N)
(y = |X|). Below a threshold SNR, noise peaks win ("outliers") and the
error jumps far above the bound.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

N = 64
trials = 4000
rng = np.random.default_rng(9)


def crlb(snr_lin):
    return 6.0 / ((2 * np.pi) ** 2 * snr_lin * N * (N**2 - 1))


def estimate(x, P):
    Nfft = P * x.shape[1]
    X = np.abs(np.fft.fft(x, Nfft, axis=1))
    k = np.argmax(X, axis=1)
    r = np.arange(len(k))
    ym, y0, yp = X[r, (k - 1) % Nfft], X[r, k], X[r, (k + 1) % Nfft]
    delta = 0.5 * (ym - yp) / (ym - 2 * y0 + yp)
    return ((k + delta) / Nfft + 0.5) % 1.0 - 0.5          # wrap to [-0.5, 0.5)


snr_db = np.arange(-10, 42, 4)
pads = (1, 4, 16)
mse = {P: [] for P in pads}
n = np.arange(N)
for s in snr_db:
    snr = 10 ** (s / 10)
    f = rng.uniform(-0.4, 0.4, trials)
    phi = rng.uniform(0, 2 * np.pi, trials)
    w = (rng.standard_normal((trials, N)) + 1j * rng.standard_normal((trials, N))) / np.sqrt(2)
    x = np.sqrt(snr) * np.exp(1j * (2 * np.pi * f[:, None] * n + phi[:, None])) + w
    for P in pads:
        err = (estimate(x, P) - f + 0.5) % 1.0 - 0.5
        mse[P].append(np.mean(err**2))
bound = crlb(10 ** (snr_db / 10))

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.semilogy(snr_db, bound, "k-", label="CRLB")
for P, mk in zip(pads, "o^s"):
    ax.semilogy(snr_db, mse[P], mk + "-", label=f"FFT x{P} zero-pad + parabola")
ax.set_xlabel("SNR (dB)"); ax.set_ylabel("MSE (cycles/sample)^2"); ax.grid(True, which="both", alpha=0.3)
ax.set_title(f"Tone frequency estimation, N = {N}, {trials} trials per point"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "freq_crlb.png", dpi=120)

print(" SNR dB   CRLB       " + "  ".join(f"MSE/CRLB x{P:<2d}" for P in pads))
for i, s in enumerate(snr_db):
    print(f"{s:6d}  {bound[i]:.2e}   " + "  ".join(f"{mse[P][i]/bound[i]:12.2f}" for P in pads))
ratio16 = np.array(mse[16]) / bound
band = (snr_db >= 2) & (snr_db <= 38)
# above threshold, the x16 estimator should be within 1 dB of the bound (statistical
# scatter with 4000 trials is ~ +/-0.2 dB); it can sit slightly below the bound by chance
ok1 = np.all(ratio16[band] < 10 ** 0.1)
ok2 = ratio16[snr_db == -10][0] > 10                 # threshold effect is visible
ratio1 = np.array(mse[1]) / bound
ok3 = ratio1[-1] > 3 * ratio16[-1]                    # no padding -> interpolation bias floor
print(f"x16 padding: MSE within 1 dB of CRLB for SNR 2..38 dB (max ratio {ratio16[band].max():.2f})  {'PASS' if ok1 else 'FAIL'}")
print(f"below threshold (-10 dB) MSE/CRLB = {ratio16[0]:.0f} (outliers)  {'PASS' if ok2 else 'FAIL'}")
print(f"without padding the parabola is biased at high SNR: MSE/CRLB at {snr_db[-1]} dB = {ratio1[-1]:.0f}  "
      f"{'PASS' if ok3 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2 and ok3) else 1)
