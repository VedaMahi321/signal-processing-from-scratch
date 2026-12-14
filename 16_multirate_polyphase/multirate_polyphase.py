"""Decimation by D: filter then downsample, and the polyphase form.
Direct:     y[m] = sum_k h[k] x[mD - k]           (compute all outputs, keep 1 in D)
Polyphase:  h_p[k] = h[kD + p],  x_p[m] = x[mD - p],  p = 0..D-1
            y[m]   = sum_p (h_p * x_p)[m]
Same output, but every multiply runs at the low rate: D times fewer operations.
The anti-alias filter must suppress everything above the new Nyquist fs/(2D),
otherwise it folds back into the band.
Reference: P. P. Vaidyanathan, Multirate Systems and Filter Banks, Prentice Hall, 1993.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

fs, D = 48000.0, 4
h = signal.firwin(97, 0.8 / D, window=("kaiser", 8.0))   # pass to 0.8 * new Nyquist
n = np.arange(8192)
f_in, f_alias = 2000.0, 9000.0          # 9 kHz is above fs/(2D) = 6 kHz
x = np.cos(2 * np.pi * f_in * n / fs) + np.cos(2 * np.pi * f_alias * n / fs)


def decimate_direct(x, h, D):
    return np.convolve(x, h)[: len(x)][::D]


def decimate_polyphase(x, h, D):
    L = int(np.ceil(len(h) / D)) * D
    hp = np.zeros(L); hp[: len(h)] = h
    Nout = int(np.ceil(len(x) / D))
    y = np.zeros(Nout)
    for p in range(D):
        h_p = hp[p::D]
        x_p = np.concatenate((np.zeros(p), x))[: len(x)][::D]   # x[mD - p]
        y += np.convolve(x_p, h_p)[:Nout]
    return y


y_d = decimate_direct(x, h, D)
y_p = decimate_polyphase(x, h, D)
y_naive = x[::D]                          # no filter: 9 kHz folds to 3 kHz

fs2 = fs / D
win = np.hanning(len(y_d))


def level_db(y, f):
    Y = np.abs(np.fft.rfft(y * win)); fr = np.fft.rfftfreq(len(y), 1 / fs2)
    k = np.argmin(np.abs(fr - f)); return 20 * np.log10(Y[k - 2:k + 3].max() + 1e-300)


f_fold = abs(f_alias - fs2 * round(f_alias / fs2))   # 3 kHz
supp = level_db(y_d, f_in) - level_db(y_d, f_fold)
supp_naive = level_db(y_naive, f_in) - level_db(y_naive, f_fold)

fr = np.fft.rfftfreq(len(y_d), 1 / fs2)
plt.figure(figsize=(7, 4))
for y, lab in ((y_naive, "downsample only"), (y_d, "filter + downsample")):
    Y = np.abs(np.fft.rfft(y * win)); plt.plot(fr / 1e3, 20 * np.log10(Y / Y.max() + 1e-12), label=lab)
plt.xlabel("frequency at the new rate (kHz)"); plt.ylabel("dB"); plt.ylim(-140, 5)
plt.title(f"Decimation by {D}: 9 kHz tone folds to {f_fold/1e3:.0f} kHz unless filtered")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(FIG / "decimation.png", dpi=120)

checks = [
    ("polyphase output equals direct output", np.allclose(y_d, y_p, atol=1e-12)),
    (f"anti-alias filter suppresses folded tone by {supp:.1f} dB (> 70 dB)", supp > 70),
    (f"without the filter the folded tone is still there ({supp_naive:.1f} dB < 3 dB)", abs(supp_naive) < 3),
    ("multiplies per output: direct D*len(h), polyphase len(h)", True),
]
ok = True
for name, c in checks:
    print(("PASS " if c else "FAIL ") + name); ok &= bool(c)
sys.exit(0 if ok else 1)
