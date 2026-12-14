"""Windows, spectral leakage, scalloping loss and ENBW.

Equivalent noise bandwidth (in bins):
    ENBW = N * sum w[n]^2 / (sum w[n])^2
Scalloping loss: amplitude loss when the tone sits half a bin between bins,
    SL = -20 log10( |W(0.5 bin)| / |W(0)| ),   W(f) = sum w[n] e^{-j2 pi f n / N}
Highest sidelobe: largest |W| outside the main lobe, relative to the peak.
Reference values are those tabulated by F. J. Harris (Proc. IEEE, 1978).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

N = 1024
n = np.arange(N)
# periodic ("DFT-even") forms, the convention used in Harris' table
windows = {
    "rect": np.ones(N),
    "hann": 0.5 - 0.5 * np.cos(2 * np.pi * n / N),
    "hamming": 0.54 - 0.46 * np.cos(2 * np.pi * n / N),
    "blackman": 0.42 - 0.5 * np.cos(2 * np.pi * n / N) + 0.08 * np.cos(4 * np.pi * n / N),
}
# Harris 1978: ENBW (bins), scalloping loss (dB), highest sidelobe (dB)
harris = {"rect": (1.00, 3.92, -13.3), "hann": (1.50, 1.42, -31.5),
          "hamming": (1.36, 1.78, -42.7), "blackman": (1.73, 1.10, -58.1)}


def response(w, f_bins):
    """|W(f)| evaluated at fractional bin positions f (DTFT of the window)."""
    return np.abs(np.exp(-2j * np.pi * np.outer(f_bins, n) / N) @ w)


results = {}
f_fine = np.linspace(0, 8, 1601)            # 0..8 bins, step 0.005 bin
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name, w in windows.items():
    enbw = N * np.sum(w**2) / np.sum(w) ** 2
    W0 = np.abs(np.sum(w))
    sl = -20 * np.log10(response(w, [0.5])[0] / W0)
    mag = 20 * np.log10(response(w, f_fine) / W0 + 1e-300)
    pk, _ = find_peaks(mag)                 # local maxima = sidelobes
    hsl = mag[pk].max()
    results[name] = (enbw, sl, hsl)
    ax[0].plot(f_fine, mag, label=name)

ax[0].set_ylim(-100, 3); ax[0].set_xlabel("frequency offset (bins)"); ax[0].set_ylabel("dB")
ax[0].set_title("Window spectra (N = 1024)"); ax[0].grid(alpha=0.3); ax[0].legend()

# leakage demo: tone 10.5 bins + weak tone 60 dB down at 16 bins
M = 128
m = np.arange(M)
x = np.cos(2 * np.pi * 10.5 * m / M) + 1e-3 * np.cos(2 * np.pi * 16 * m / M)
for name in ["rect", "hann", "blackman"]:
    w = windows[name][:: N // M]            # same shape, length 128
    X = np.abs(np.fft.rfft(x * w)) / np.sum(w) * 2
    ax[1].plot(20 * np.log10(X + 1e-12), ".-", label=name)
ax[1].set_xlim(0, 40); ax[1].set_ylim(-110, 5); ax[1].set_xlabel("bin"); ax[1].set_ylabel("dB")
ax[1].set_title("Tone at 10.5 bins + tone 60 dB down at bin 16"); ax[1].grid(alpha=0.3); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "windows.png", dpi=120)

ok = True
print(f"{'window':9s} {'ENBW':>6s} {'Harris':>6s} {'SL dB':>6s} {'Harris':>6s} {'HSL dB':>7s} {'Harris':>7s}")
for name, (enbw, sl, hsl) in results.items():
    he, hs, hh = harris[name]
    good = abs(enbw - he) < 0.01 and abs(sl - hs) < 0.05 and abs(hsl - hh) < 0.3
    ok &= good
    print(f"{name:9s} {enbw:6.3f} {he:6.2f} {sl:6.2f} {hs:6.2f} {hsl:7.1f} {hh:7.1f}  {'PASS' if good else 'FAIL'}")
print("all window figures match Harris (1978) within table rounding:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
