"""IIR design: Butterworth by hand via the bilinear transform, Chebyshev I.

Analog Butterworth of order N, cut-off Wc (rad/s): poles on a circle,
    s_k = Wc exp( j pi (2k + N - 1) / (2N) ),  k = 1..N   (left half plane).
Bilinear transform with sample rate fs:
    s = 2 fs (z - 1)/(z + 1)   <=>   z = (1 + s/(2fs)) / (1 - s/(2fs)).
It maps the j-axis onto the unit circle with frequency warping
    Omega = 2 fs tan(w / 2),
so the analog cut-off is pre-warped to make the digital -3 dB point land at fc.
Each analog pole at infinity-zero becomes a digital zero at z = -1.
Stability: every digital pole must satisfy |z| < 1.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, cheby1, freqz

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

fs = 1000.0       # Hz
fc = 100.0        # -3 dB cut-off, Hz
order = 5


def butter_bilinear(order, fc, fs):
    wc_digital = 2 * np.pi * fc / fs
    Wc = 2 * fs * np.tan(wc_digital / 2)             # pre-warped analog cut-off
    k = np.arange(1, order + 1)
    s_poles = Wc * np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order))
    z_poles = (1 + s_poles / (2 * fs)) / (1 - s_poles / (2 * fs))
    z_zeros = -np.ones(order)
    b = np.real(np.poly(z_zeros))
    a = np.real(np.poly(z_poles))
    b *= np.sum(a) / np.sum(b)                       # unit gain at DC (z = 1)
    return b, a, z_poles


b, a, poles = butter_bilinear(order, fc, fs)
b_ref, a_ref = butter(order, fc, fs=fs)
f, H = freqz(b, a, worN=4096, fs=fs)
_, H_ref = freqz(b_ref, a_ref, worN=4096, fs=fs)
resp_err = np.max(np.abs(H - H_ref))
gain_fc = 20 * np.log10(np.abs(freqz(b, a, worN=[fc], fs=fs)[1][0]))

# Chebyshev type I: equiripple pass band with ripple rp dB
rp = 1.0
b_c, a_c = cheby1(order, rp, fc, fs=fs)
_, H_c = freqz(b_c, a_c, worN=4096, fs=fs)
pb = f <= fc
cheb_ripple = -20 * np.log10(np.min(np.abs(H_c[pb])))   # deepest pass-band dip
cheb_poles = np.roots(a_c)
max_pole = max(np.max(np.abs(poles)), np.max(np.abs(cheb_poles)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(f, 20 * np.log10(np.abs(H)), label="Butterworth (own bilinear)")
ax[0].plot(f, 20 * np.log10(np.abs(H_ref)), "--", label="scipy.signal.butter")
ax[0].plot(f, 20 * np.log10(np.abs(H_c)), label=f"Chebyshev I, {rp} dB ripple")
ax[0].axvline(fc, color="k", lw=0.6, ls=":"); ax[0].set_ylim(-80, 3)
ax[0].set_xlabel("Hz"); ax[0].set_ylabel("dB"); ax[0].grid(alpha=0.3); ax[0].legend()
ax[0].set_title(f"Order {order} low-pass, fc = {fc:.0f} Hz, fs = {fs:.0f} Hz")
th = np.linspace(0, 2 * np.pi, 400)
ax[1].plot(np.cos(th), np.sin(th), "k", lw=0.6)
ax[1].plot(poles.real, poles.imag, "x", ms=9, label="Butterworth poles")
ax[1].plot(cheb_poles.real, cheb_poles.imag, "+", ms=9, label="Chebyshev poles")
ax[1].plot(-1, 0, "o", mfc="none", label="zeros (z = -1)")
ax[1].set_aspect("equal"); ax[1].legend(fontsize=8); ax[1].set_title("z-plane")
fig.tight_layout(); fig.savefig(FIG / "iir_response.png", dpi=120)

ok1 = resp_err < 1e-10
ok2 = abs(gain_fc + 3.0103) < 1e-6        # exactly -10 log10(2) at the cut-off
ok3 = abs(cheb_ripple - rp) < 1e-3
ok4 = max_pole < 1
print(f"own Butterworth vs scipy butter, max |H| difference: {resp_err:.2e}  {'PASS' if ok1 else 'FAIL'}")
print(f"gain at fc = {gain_fc:.6f} dB (expect -3.0103)  {'PASS' if ok2 else 'FAIL'}")
print(f"Chebyshev pass-band ripple = {cheb_ripple:.4f} dB (expect {rp})  {'PASS' if ok3 else 'FAIL'}")
print(f"largest pole radius = {max_pole:.4f} (< 1 means stable)  {'PASS' if ok4 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2 and ok3 and ok4) else 1)
