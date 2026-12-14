"""FIR low-pass design: window method and Parks-McClellan (equiripple).

Window method: truncate the ideal low-pass impulse response and taper it,
    h[n] = 2 fc sinc(2 fc (n - M/2)) * w[n],   n = 0..M,   fc in cycles/sample,
then scale so that the DC gain sum(h) = 1.
Parks-McClellan minimises the weighted peak error
    max_f  W(f) |H(f) - D(f)|
over pass and stop bands. At the optimum the weighted error is equiripple,
so the pass-band ripple dp and stop-band ripple ds satisfy  Wp dp = Ws ds.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import firwin, freqz, remez

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

numtaps = 51
M = numtaps - 1
fc = 0.225                       # cut-off, cycles/sample (fs = 1)

# --- window method, written out ---
n = np.arange(numtaps)
h_ideal = 2 * fc * np.sinc(2 * fc * (n - M / 2))
w = 0.54 - 0.46 * np.cos(2 * np.pi * n / M)          # symmetric Hamming
h_win = h_ideal * w
h_win /= h_win.sum()
h_scipy = firwin(numtaps, fc, window="hamming", fs=1.0)
err_win = np.max(np.abs(h_win - h_scipy))

# --- Parks-McClellan ---
fp, fs_edge = 0.20, 0.25
Wp, Ws = 1.0, 10.0               # stop band weighted 10x more than pass band
h_pm = remez(numtaps, [0, fp, fs_edge, 0.5], [1, 0], weight=[Wp, Ws], fs=1.0)

f, H_pm = freqz(h_pm, worN=8192, fs=1.0)
_, H_win = freqz(h_win, worN=8192, fs=1.0)
pb, sb = f <= fp, f >= fs_edge
dp = np.max(np.abs(np.abs(H_pm[pb]) - 1))
ds = np.max(np.abs(H_pm[sb]))
dp_w = np.max(np.abs(np.abs(H_win[pb]) - 1))
ds_w = np.max(np.abs(H_win[sb]))
ratio = (Wp * dp) / (Ws * ds)                 # 1 for an exact equiripple optimum
sym = np.max(np.abs(h_pm - h_pm[::-1]))       # linear phase needs h[n] = h[M-n]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(f, 20 * np.log10(np.abs(H_win) + 1e-12), label="window (Hamming)")
ax[0].plot(f, 20 * np.log10(np.abs(H_pm) + 1e-12), label="Parks-McClellan")
for e in (fp, fs_edge):
    ax[0].axvline(e, color="k", lw=0.6, ls=":")
ax[0].set_ylim(-100, 5); ax[0].set_xlabel("frequency (cycles/sample)"); ax[0].set_ylabel("dB")
ax[0].set_title(f"{numtaps}-tap low-pass"); ax[0].grid(alpha=0.3); ax[0].legend()
ax[1].stem(n, h_pm, basefmt=" ")
ax[1].set_title("Parks-McClellan taps (symmetric -> linear phase)"); ax[1].set_xlabel("n")
fig.tight_layout(); fig.savefig(FIG / "fir_response.png", dpi=120)

print(f"window method : pass ripple {dp_w:.4f}, stop peak {20*np.log10(ds_w):6.1f} dB (band edges {fp}/{fs_edge})")
print(f"Parks-McClellan: pass ripple {dp:.4f}, stop peak {20*np.log10(ds):6.1f} dB")
ok1 = err_win < 1e-12
ok2 = abs(ratio - 1) < 0.05
ok3 = sym < 1e-12
print(f"own window design vs scipy.signal.firwin, max tap error: {err_win:.2e}  {'PASS' if ok1 else 'FAIL'}")
print(f"equiripple check Wp*dp / (Ws*ds) = {ratio:.4f} (expect 1)  {'PASS' if ok2 else 'FAIL'}")
print(f"tap symmetry |h[n]-h[M-n]| max = {sym:.1e}  {'PASS' if ok3 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2 and ok3) else 1)
