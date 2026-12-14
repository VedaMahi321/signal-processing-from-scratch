"""Kalman filter, constant-velocity model, consistency checked with NEES.

State x = [position, velocity], sample time T, white acceleration of
spectral density q (discrete white-noise-acceleration model):
    F = [[1, T], [0, 1]],   Q = q [[T^3/3, T^2/2], [T^2/2, T]]
    z = H x + v,  H = [1, 0],  R = sigma_z^2
Predict:  x- = F x,   P- = F P F^T + Q
Update:   K = P- H^T (H P- H^T + R)^-1,  x = x- + K (z - H x-),  P = (I - K H) P-
NEES e_k = (x_k - x^_k)^T P_k^-1 (x_k - x^_k) is chi-square with n = 2 degrees
of freedom when the filter is consistent. Averaged over Mc runs, Mc * mean(e)
is chi-square with Mc * n degrees of freedom, which gives a 95% band.
In steady state P- solves the discrete algebraic Riccati equation (DARE).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import chi2

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

T, q, sigma_z = 0.1, 0.5, 1.0
F = np.array([[1, T], [0, 1]])
Q = q * np.array([[T**3 / 3, T**2 / 2], [T**2 / 2, T]])
H = np.array([[1.0, 0.0]])
R = np.array([[sigma_z**2]])
steps, Mc = 200, 500
rng = np.random.default_rng(8)
Lq = np.linalg.cholesky(Q)

nees = np.zeros((Mc, steps))
err_pos = np.zeros((Mc, steps))
err_meas = np.zeros((Mc, steps))
for r in range(Mc):
    x = np.array([0.0, 5.0])
    P = np.diag([sigma_z**2, 100.0])          # initial uncertainty covers the true state
    xh = x + np.linalg.cholesky(P) @ rng.standard_normal(2)   # consistent initial estimate
    for k in range(steps):
        x = F @ x + Lq @ rng.standard_normal(2)               # truth
        z = H @ x + sigma_z * rng.standard_normal(1)          # measurement
        xh = F @ xh                                           # predict
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R                                   # innovation covariance
        K = P @ H.T @ np.linalg.inv(S)
        xh = xh + K @ (z - H @ xh)                            # update
        P = (np.eye(2) - K @ H) @ P
        P_pred_last = F @ P @ F.T + Q
        e = x - xh
        nees[r, k] = e @ np.linalg.solve(P, e)
        err_pos[r, k] = e[0]
        err_meas[r, k] = z[0] - x[0]
    if r == 0:
        P_ss_pred = P_pred_last

P_dare = solve_discrete_are(F.T, H.T, Q, R)        # steady-state prediction covariance
dare_err = np.max(np.abs(P_ss_pred - P_dare) / np.abs(P_dare))

anees = nees.mean(axis=0)
lo, hi = chi2.ppf([0.025, 0.975], Mc * 2) / Mc
inside = np.mean((anees >= lo) & (anees <= hi))
rmse_f = np.sqrt(np.mean(err_pos[:, 50:] ** 2))
rmse_z = np.sqrt(np.mean(err_meas[:, 50:] ** 2))
P_ss = P_dare - P_dare @ H.T @ np.linalg.inv(H @ P_dare @ H.T + R) @ H @ P_dare
rmse_pred = np.sqrt(P_ss[0, 0])                  # steady-state posterior position std

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(anees, lw=0.8, label=f"average NEES over {Mc} runs")
ax[0].axhline(lo, color="k", ls="--", lw=0.8, label="95% chi-square band")
ax[0].axhline(hi, color="k", ls="--", lw=0.8)
ax[0].set_xlabel("step"); ax[0].legend(); ax[0].set_title("Filter consistency")
ax[1].plot(np.sqrt(np.mean(err_meas**2, axis=0)), label="raw measurement")
ax[1].plot(np.sqrt(np.mean(err_pos**2, axis=0)), label="Kalman estimate")
ax[1].axhline(rmse_pred, color="k", ls=":", label="steady-state sqrt(P[0,0])")
ax[1].set_xlabel("step"); ax[1].set_ylabel("position RMSE (m)"); ax[1].legend(); ax[1].set_title("RMSE")
fig.tight_layout(); fig.savefig(FIG / "kalman_nees.png", dpi=120)

ok1 = inside >= 0.90
ok2 = abs(rmse_f - rmse_pred) / rmse_pred < 0.03
ok3 = dare_err < 1e-6
print(f"time-averaged NEES {anees.mean():.3f} (expect 2); steps inside 95% band [{lo:.3f}, {hi:.3f}]: "
      f"{inside*100:.1f}% (expect ~95%)  {'PASS' if ok1 else 'FAIL'}")
print(f"position RMSE: measurement {rmse_z:.3f} m, filter {rmse_f:.3f} m, predicted from P {rmse_pred:.3f} m  "
      f"{'PASS' if ok2 else 'FAIL'}")
print(f"steady-state P- vs scipy DARE solution, max relative error {dare_err:.1e}  {'PASS' if ok3 else 'FAIL'}")
sys.exit(0 if (ok1 and ok2 and ok3) else 1)
