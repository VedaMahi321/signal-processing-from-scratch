"""Short-time Fourier transform of a linear chirp.

STFT with window w of length L and hop R:
    X[m, k] = sum_{n=0}^{L-1} x[n + mR] w[n] exp(-j 2 pi k n / L)
Linear chirp:  x(t) = cos(2 pi (f0 t + k t^2 / 2)),
instantaneous frequency  f_i(t) = f0 + k t.
For a linear chirp the window-averaged frequency equals f_i at the frame
centre, so the spectrogram ridge should follow f0 + k t_centre.
Trade-off: frequency resolution fs/L against time resolution L/fs.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

fs = 1000.0
T = 2.0
t = np.arange(int(T * fs)) / fs
f0, f1 = 50.0, 400.0
kr = (f1 - f0) / T                          # chirp rate, Hz/s
x = np.cos(2 * np.pi * (f0 * t + 0.5 * kr * t**2))


def my_stft(x, L, hop):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / L)   # periodic Hann
    starts = np.arange(0, len(x) - L + 1, hop)
    frames = np.stack([x[s:s + L] * w for s in starts])
    # scale by sum(w) so that a full-scale tone of amplitude A peaks near A/2
    return np.fft.rfft(frames, axis=1).T / w.sum(), starts


L, hop = 256, 64
X, starts = my_stft(x, L, hop)
_, _, Z = stft(x, fs=fs, window="hann", nperseg=L, noverlap=L - hop,
               boundary=None, padded=False, detrend=False)
err_scipy = np.max(np.abs(X - Z))

freqs = np.arange(L // 2 + 1) * fs / L
t_centre = (starts + L / 2) / fs
ridge = freqs[np.argmax(np.abs(X), axis=0)]
ridge_err = np.max(np.abs(ridge - (f0 + kr * t_centre)))
bin_hz = fs / L

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, Lw in zip(axs, (64, 256)):
    Xw, st = my_stft(x, Lw, Lw // 4)
    tc = (st + Lw / 2) / fs
    fr = np.arange(Lw // 2 + 1) * fs / Lw
    ax.pcolormesh(tc, fr, 20 * np.log10(np.abs(Xw) + 1e-9), vmin=-60, vmax=-6, shading="nearest")
    ax.plot(tc, f0 + kr * tc, "w--", lw=1, label="f0 + k t")
    ax.set_xlabel("time (s)"); ax.set_ylabel("Hz"); ax.legend(loc="upper left")
    ax.set_title(f"window {Lw} samples: {fs/Lw:.1f} Hz bins, {Lw/fs*1e3:.0f} ms frames")
fig.tight_layout(); fig.savefig(FIG / "spectrogram.png", dpi=120)

ok1 = err_scipy < 1e-12
ok2 = ridge_err <= bin_hz
print(f"own STFT vs scipy.signal.stft, max error: {err_scipy:.2e}  {'PASS' if ok1 else 'FAIL'}")
print(f"ridge vs f0 + k t_centre, max error: {ridge_err:.2f} Hz (bin = {bin_hz:.2f} Hz)  {'PASS' if ok2 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2) else 1)
