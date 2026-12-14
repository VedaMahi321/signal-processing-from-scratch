"""Direction of arrival with a uniform linear array: Bartlett vs MUSIC.

M sensors, spacing d, plane wave from angle theta (from broadside):
    a(theta)_m = exp(j 2 pi (d / lambda) m sin theta),   m = 0..M-1
Snapshots x_k = A s_k + n_k, sample covariance R = (1/K) sum x_k x_k^H.
Bartlett (delay-and-sum) spectrum:  P_B(theta) = a^H R a / (a^H a)
MUSIC: eigen-decompose R; the M - D eigenvectors with the smallest
eigenvalues span the noise subspace E_n, orthogonal to every a(theta_i):
    P_MU(theta) = 1 / (a^H E_n E_n^H a)
Bartlett cannot separate sources closer than about one beamwidth,
~ 2 / M rad for d = lambda/2 (peak to first null); MUSIC can, given enough SNR
and snapshots, and a known number of sources D.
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

M = 8
d = 0.5                     # spacing in wavelengths
K = 200                     # snapshots
snr_db = 10
rng = np.random.default_rng(6)
grid = np.linspace(-90, 90, 3601)          # 0.05 deg grid


def steer(theta_deg):
    return np.exp(2j * np.pi * d * np.arange(M)[:, None] * np.sin(np.deg2rad(theta_deg))[None, :])


def covariance(angles):
    A = steer(np.array(angles))
    D = len(angles)
    s = (rng.standard_normal((D, K)) + 1j * rng.standard_normal((D, K))) / np.sqrt(2)
    sigma = 10 ** (-snr_db / 20)            # unit-power sources, per-element SNR
    n = sigma * (rng.standard_normal((M, K)) + 1j * rng.standard_normal((M, K))) / np.sqrt(2)
    X = A @ s + n
    return X @ X.conj().T / K


def spectra(R, D):
    Ag = steer(grid)
    pb = np.real(np.sum(Ag.conj() * (R @ Ag), axis=0)) / M
    w, V = np.linalg.eigh(R)                 # ascending eigenvalues
    En = V[:, : M - D]
    pm = 1.0 / np.sum(np.abs(En.conj().T @ Ag) ** 2, axis=0)
    return pb, pm


def top_peaks(p, D):
    pk, _ = find_peaks(p)
    pk = pk[np.argsort(p[pk])[::-1][:D]]
    return np.sort(grid[pk])


def resolved(p, angles):
    """Two separate peaks, each within half the separation of a true angle."""
    est = top_peaks(p, len(angles))
    if len(est) < len(angles):
        return False, est
    return bool(np.all(np.abs(est - np.sort(angles)) < abs(np.diff(angles))[0] / 2)), est


cases = {"wide pair": [-20.0, 25.0], "close pair": [0.0, 7.0]}
beamwidth = np.rad2deg(1 / (M * d))           # peak-to-first-null = 2/M rad for d = lambda/2
out = {}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (name, ang) in zip(axs, cases.items()):
    R = covariance(ang)
    pb, pm = spectra(R, len(ang))
    out[name] = (ang, resolved(pb, ang), resolved(pm, ang))
    ax.plot(grid, 10 * np.log10(pb / pb.max()), label="Bartlett")
    ax.plot(grid, 10 * np.log10(pm / pm.max()), label="MUSIC")
    for a in ang:
        ax.axvline(a, color="k", ls=":", lw=0.8)
    ax.set_xlim(-60, 60); ax.set_ylim(-40, 2); ax.set_xlabel("angle (deg)"); ax.set_ylabel("dB")
    ax.set_title(f"{name}: {ang} deg, M = {M}, SNR {snr_db} dB"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "doa.png", dpi=120)

print(f"Bartlett beamwidth scale 2/M rad = {beamwidth:.1f} deg")
for name, (ang, (rb, eb), (rm, em)) in out.items():
    print(f"{name} {ang}: Bartlett resolved={rb} est={np.round(eb, 2)}; MUSIC resolved={rm} est={np.round(em, 2)}")
wide_ok = out["wide pair"][1][0] and out["wide pair"][2][0]
music_err = np.max(np.abs(out["close pair"][2][1] - np.sort(cases["close pair"])))
close_ok = out["close pair"][2][0] and music_err < 1.0 and not out["close pair"][1][0]
print(f"both methods resolve the wide pair  {'PASS' if wide_ok else 'FAIL'}")
print(f"close pair (7 deg < {beamwidth:.1f} deg): MUSIC resolves (max error {music_err:.2f} deg), "
      f"Bartlett does not  {'PASS' if close_ok else 'FAIL'}")
sys.exit(0 if (wide_ok and close_ok) else 1)
