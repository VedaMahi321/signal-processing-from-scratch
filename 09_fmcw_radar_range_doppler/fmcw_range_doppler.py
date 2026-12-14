"""FMCW radar: synthetic beat signal, range FFT, Doppler FFT, range-Doppler map.

Chirp slope S = B / T_ramp. A target at range R and radial velocity v gives,
after mixing (complex IQ beat), sample n of chirp m:
    b[n, m] = exp( j 2 pi ( f_b n / fs + f_d m Tc ) + j 4 pi R / lambda ),
    f_b = 2 S R / c        (beat frequency, fast time)
    f_d = 2 v / lambda     (Doppler, slow time; v > 0 = moving away here)
Range FFT over n, Doppler FFT over m. Cell sizes:
    dR = c / (2 B)          (B = bandwidth swept during the sampled ramp)
    dv = lambda / (2 N Tc)  (N chirps, chirp repetition period Tc)
    R_max = fs c / (2 S),   v_max = lambda / (4 Tc)   (complex sampling)
Range migration and the Doppler shift inside one chirp are ignored.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

c = 3e8
fc = 77e9
lam = c / fc
B = 300e6                 # swept bandwidth during sampling
Ns = 256                  # ADC samples per chirp
fs = 10e6                 # complex ADC rate
T_ramp = Ns / fs          # 25.6 us of sampled ramp
S = B / T_ramp            # slope, Hz/s
Tc = 40e-6                # chirp repetition period (ramp + idle)
N = 128                   # chirps per frame

targets = [(12.3, 4.1, 1.0), (30.7, -7.35, 0.5), (19.0, 0.0, 0.7)]   # (R m, v m/s, amplitude)

n = np.arange(Ns)[:, None]
m = np.arange(N)[None, :]
rng = np.random.default_rng(4)
beat = np.zeros((Ns, N), dtype=complex)
for R, v, a in targets:
    fb = 2 * S * R / c
    fd = 2 * v / lam
    beat += a * np.exp(1j * (2 * np.pi * (fb * n / fs + fd * m * Tc) + 4 * np.pi * R / lam))
beat += 0.1 * (rng.standard_normal(beat.shape) + 1j * rng.standard_normal(beat.shape))

# windowed 2-D FFT: range along axis 0, Doppler along axis 1 (zero velocity centred)
win_r = np.hanning(Ns)[:, None]
win_d = np.hanning(N)[None, :]
rd = np.fft.fftshift(np.fft.fft(np.fft.fft(beat * win_r, axis=0) * win_d, axis=1), axes=1)
P = 20 * np.log10(np.abs(rd) + 1e-12)

range_axis = np.arange(Ns) * fs / Ns * c / (2 * S)          # bin k -> f_b -> R
vel_axis = (np.arange(N) - N // 2) / (N * Tc) * lam / 2      # bin -> f_d -> v
dR_axis = range_axis[1] - range_axis[0]
dv_axis = vel_axis[1] - vel_axis[0]
dR_formula = c / (2 * B)
dv_formula = lam / (2 * N * Tc)

# find the three strongest local peaks
found = []
Pw = P.copy()
for _ in targets:
    i, j = np.unravel_index(np.argmax(Pw), Pw.shape)
    found.append((range_axis[i], vel_axis[j]))
    Pw[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4] = -np.inf    # suppress neighbourhood
errs = []
for R, v, _ in targets:
    Rf, vf = min(found, key=lambda p: abs(p[0] - R) / dR_formula + abs(p[1] - v) / dv_formula)
    errs.append((abs(Rf - R) / dR_formula, abs(vf - v) / dv_formula))
    print(f"target R={R:5.2f} m v={v:6.2f} m/s -> found R={Rf:5.2f} m v={vf:6.2f} m/s")

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.pcolormesh(vel_axis, range_axis, P - P.max(), vmin=-60, vmax=0, shading="nearest")
ax.set_xlabel("radial velocity (m/s)"); ax.set_ylabel("range (m)"); ax.set_ylim(0, 45)
ax.set_title(f"Range-Doppler map: dR = {dR_formula:.2f} m, dv = {dv_formula:.3f} m/s")
fig.colorbar(im, label="dB"); fig.tight_layout(); fig.savefig(FIG / "range_doppler.png", dpi=120)

ok1 = abs(dR_axis - dR_formula) < 1e-9 and abs(dv_axis - dv_formula) < 1e-12
ok2 = max(e for pair in errs for e in pair) <= 0.5
print(f"range cell from FFT axis {dR_axis:.4f} m vs c/2B = {dR_formula:.4f} m; "
      f"velocity cell {dv_axis:.5f} vs lambda/(2 N Tc) = {dv_formula:.5f} m/s  {'PASS' if ok1 else 'FAIL'}")
print(f"R_max = {fs*c/(2*S):.1f} m, v_max = +/-{lam/(4*Tc):.2f} m/s")
print(f"worst estimation error: {max(e[0] for e in errs):.2f} range cells, "
      f"{max(e[1] for e in errs):.2f} velocity cells (limit 0.5)  {'PASS' if ok2 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2) else 1)
