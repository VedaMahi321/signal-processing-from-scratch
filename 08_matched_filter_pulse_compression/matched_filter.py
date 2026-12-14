"""Matched filter and pulse compression of an LFM chirp.

LFM pulse (complex baseband), duration T, swept bandwidth B:
    s(t) = exp(j pi (B/T) t^2),   -T/2 <= t <= T/2
Matched filter h[n] = s*[-n]. In white noise of variance sigma^2 the peak
output SNR is E / sigma^2, with E = sum |s[n]|^2 = N for unit amplitude, so
    SNR gain = output peak SNR / input SNR per sample = N.
At the complex Nyquist rate fs = B the pulse has N = T B samples, so the
gain equals the time-bandwidth product TB. The compressed main lobe is
about 1/B wide (-3 dB width ~ 0.886/B, a sinc-like shape), a compression
ratio of about TB.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)


def lfm(T, B, fs):
    t = np.arange(int(round(T * fs))) / fs - T / 2
    return np.exp(1j * np.pi * (B / T) * t**2)


T, B = 20e-6, 5e6                 # 20 us, 5 MHz -> TB = 100
TB = T * B
rng = np.random.default_rng(3)

# --- SNR gain at fs = B ---
s = lfm(T, B, B)
N = len(s)
h = np.conj(s[::-1])
peak = np.abs(np.convolve(s, h)).max() ** 2           # |sum |s|^2|^2 = N^2
sigma2 = 1.0
trials = 20000
w = (rng.standard_normal((trials, N)) + 1j * rng.standard_normal((trials, N))) * np.sqrt(sigma2 / 2)
noise_out = np.mean(np.abs(w @ h[::-1]) ** 2)         # filter output at the peak lag
gain_db = 10 * np.log10((peak / noise_out) / (1.0 / sigma2))
theory_db = 10 * np.log10(TB)

# --- compressed pulse shape, oversampled ---
fs_os = 16 * B
s_os = lfm(T, B, fs_os)
y = np.convolve(s_os, np.conj(s_os[::-1]))
y = np.abs(y) / np.abs(y).max()
tau = (np.arange(len(y)) - (len(s_os) - 1)) / fs_os
above = tau[y >= 1 / np.sqrt(2)]
width3 = above.max() - above.min()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
tt = np.arange(len(s_os)) / fs_os * 1e6
ax[0].plot(tt, s_os.real); ax[0].set_xlabel("time (us)"); ax[0].set_title("LFM pulse (real part)")
ax[1].plot(tau * 1e6, 20 * np.log10(y + 1e-9))
ax[1].set_xlim(-2, 2); ax[1].set_ylim(-50, 2); ax[1].set_xlabel("delay (us)"); ax[1].set_ylabel("dB")
ax[1].set_title(f"Matched-filter output, -3 dB width {width3*1e9:.0f} ns"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "pulse_compression.png", dpi=120)

ok1 = abs(gain_db - theory_db) < 0.1
ok2 = abs(width3 - 0.886 / B) / (0.886 / B) < 0.05
print(f"T = {T*1e6:.0f} us, B = {B/1e6:.0f} MHz, TB = {TB:.0f}, samples at fs = B: {N}")
print(f"measured SNR gain {gain_db:.2f} dB vs 10 log10(TB) = {theory_db:.2f} dB  {'PASS' if ok1 else 'FAIL'}")
print(f"-3 dB width {width3*1e9:.1f} ns vs 0.886/B = {0.886/B*1e9:.1f} ns; "
      f"compression ratio T/width = {T/width3:.0f}  {'PASS' if ok2 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2) else 1)
