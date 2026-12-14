"""Carrier frequency offset from a repeated training block (Moose-style estimator).
Two identical blocks s of length L, received with offset f (cycles/sample):
    r[n] = s[n] exp(j 2 pi f n) + w[n],   n = 0..2L-1
    z    = sum_{n=0}^{L-1} r[n+L] r*[n]  ->  angle(z) = 2 pi f L   (noise-free)
    f^   = angle(z) / (2 pi L),   unambiguous for |f| < 1/(2L).
High-SNR variance (SNR = |s|^2 / sigma^2 per sample):
    var(angle z) ~ 1 / (L SNR)   =>   var(f^) ~ 1 / ((2 pi L)^2 L SNR)
Reference: P. H. Moose, IEEE Trans. Commun., 42(10), 1994.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(17)

L, trials = 64, 4000
s = np.exp(1j * 2 * np.pi * rng.random(L))          # unit-modulus training block
f_true = 0.2 / (2 * L)                              # inside the unambiguous range
n = np.arange(2 * L)
snr_db = np.arange(0, 31, 3)
var_meas, var_theory, bias = [], [], []
for sdb in snr_db:
    snr = 10 ** (sdb / 10); sig = np.sqrt(1 / snr)
    tx = np.tile(s, 2) * np.exp(1j * 2 * np.pi * f_true * n)
    w = sig / np.sqrt(2) * (rng.standard_normal((trials, 2 * L)) + 1j * rng.standard_normal((trials, 2 * L)))
    r = tx + w
    z = np.sum(r[:, L:] * np.conj(r[:, :L]), axis=1)
    f_hat = np.angle(z) / (2 * np.pi * L)
    var_meas.append(np.var(f_hat)); bias.append(np.mean(f_hat) - f_true)
    var_theory.append(1 / ((2 * np.pi * L) ** 2 * L * snr))
var_meas, var_theory = np.array(var_meas), np.array(var_theory)
ratio = var_meas / var_theory

plt.figure(figsize=(7, 4))
plt.semilogy(snr_db, var_meas, "o-", label="measured")
plt.semilogy(snr_db, var_theory, "k--", label="1 / ((2 pi L)^2 L SNR)")
plt.xlabel("SNR per sample (dB)"); plt.ylabel("var(f^)  (cycles/sample)^2")
plt.title(f"CFO estimate from two repeated blocks, L = {L}"); plt.legend(); plt.grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "cfo_variance.png", dpi=120)

hi = snr_db >= 12
checks = [
    (f"variance matches theory above 12 dB (ratio {ratio[hi].min():.2f}..{ratio[hi].max():.2f})",
     np.all((ratio[hi] > 0.8) & (ratio[hi] < 1.25))),
    ("estimate unbiased at 30 dB (|bias| < 1% of f)", abs(bias[-1]) < 0.01 * f_true),
    ("offset beyond 1/(2L) wraps around (ambiguity)",
     abs(np.angle(np.exp(1j * 2 * np.pi * (0.6 / L) * L)) / (2 * np.pi * L) - 0.6 / L) > 1e-3),
]
ok = True
for name, c in checks:
    print(("PASS " if c else "FAIL ") + name); ok &= bool(c)
sys.exit(0 if ok else 1)
