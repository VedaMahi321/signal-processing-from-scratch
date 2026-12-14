"""Sampling and aliasing.

A real tone at f0 sampled at fs appears at the folded frequency
    f_alias = | f0 - fs * round(f0 / fs) |,
which lies in [0, fs/2]. A tone below fs/2 is recovered exactly (in theory)
by Whittaker-Shannon (sinc) interpolation:
    x(t) = sum_n x[n] * sinc((t - n Ts) / Ts).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)


def alias_frequency(f0, fs):
    """Fold f0 into the first Nyquist zone [0, fs/2]."""
    return abs(f0 - fs * np.round(f0 / fs))


def peak_frequency(x, fs):
    """Frequency of the largest FFT bin of a real signal (one-sided)."""
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.argmax(X) * fs / len(x)


def sinc_reconstruct(x, fs, t):
    n = np.arange(len(x))
    # each sample contributes a shifted sinc; np.sinc(u) = sin(pi u)/(pi u)
    return np.sum(x[None, :] * np.sinc(fs * t[:, None] - n[None, :]), axis=1)


fs = 10.0                      # sampling rate, Hz
N = 1000                       # 100 s of data -> 0.01 Hz bin spacing
n = np.arange(N)

# 1) aliasing: tones above fs/2 fold back into [0, fs/2]
tones = [3.0, 7.0, 13.0, 18.5]
measured, predicted = [], []
for f0 in tones:
    x = np.cos(2 * np.pi * f0 * n / fs)
    measured.append(peak_frequency(x, fs))
    predicted.append(alias_frequency(f0, fs))
alias_err = np.max(np.abs(np.array(measured) - np.array(predicted)))

# 2) reconstruction of a band-limited tone (f0 < fs/2) from its samples.
# The sinc sum is truncated at the record ends, so check only the middle.
f0 = 2.3
x = np.sin(2 * np.pi * f0 * n / fs)
t = np.linspace(40.0, 60.0, 2001)          # middle 20 s of the 100 s record
x_rec = sinc_reconstruct(x, fs, t)
x_true = np.sin(2 * np.pi * f0 * t)
rec_err = np.max(np.abs(x_rec - x_true))

# figure: a 7 Hz tone and its 3 Hz alias pass through the same samples
tt = np.linspace(0, 1.0, 2000)
ns = np.arange(0, 11)
fig, ax = plt.subplots(2, 1, figsize=(8, 6))
ax[0].plot(tt, np.cos(2 * np.pi * 7 * tt), label="7 Hz tone")
ax[0].plot(tt, np.cos(2 * np.pi * 3 * tt), "--", label="3 Hz alias")
ax[0].plot(ns / fs, np.cos(2 * np.pi * 7 * ns / fs), "ko", label="samples, fs = 10 Hz")
ax[0].set_xlabel("time (s)"); ax[0].legend(loc="upper right"); ax[0].set_title("Two tones, same samples")
ax[1].plot(t, x_true, label="true")
ax[1].plot(t, x_rec, "--", label="sinc reconstruction")
ax[1].set_xlim(45, 47); ax[1].set_xlabel("time (s)"); ax[1].legend(); ax[1].set_title("Reconstruction of a 2.3 Hz tone")
fig.tight_layout(); fig.savefig(FIG / "aliasing.png", dpi=120)

for f0, m, p in zip(tones, measured, predicted):
    print(f"tone {f0:5.1f} Hz -> measured {m:5.2f} Hz, predicted alias {p:5.2f} Hz")
ok1 = alias_err < 0.011          # one bin is 0.01 Hz
ok2 = rec_err < 0.005            # error comes from truncating the infinite sinc sum
print(f"max alias-frequency error: {alias_err:.3g} Hz  {'PASS' if ok1 else 'FAIL'}")
print(f"max sinc reconstruction error (middle of record): {rec_err:.3g}  {'PASS' if ok2 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2) else 1)
