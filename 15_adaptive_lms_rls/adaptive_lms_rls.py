"""Adaptive filters: LMS and RLS identifying an unknown FIR system.
Desired signal d[n] = w_o^T u[n] + v[n], u[n] = [x[n], ..., x[n-M+1]].
LMS:  e = d - w^T u,   w <- w + mu e u
      stable in the mean for 0 < mu < 2 / lambda_max(R).
      Excess MSE (misadjustment) for small mu:  J_ex / J_min ~ mu tr(R) / 2.
RLS:  k = P u / (lam + u^T P u),  e = d - w^T u,  w <- w + k e,
      P <- (P - k u^T P) / lam.
      Converges in roughly 2M samples, independent of the eigenvalue spread.
Reference: S. Haykin, Adaptive Filter Theory, 5th ed., Pearson, 2014.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(15)

M, N, runs = 8, 4000, 50
w_o = rng.standard_normal(M) / np.sqrt(M)
sigma_v = 0.05
mu = 0.01
lam = 0.999


def run(alg):
    mse = np.zeros(N)
    w_end = np.zeros(M)
    for _ in range(runs):
        x = rng.standard_normal(N + M)
        U = np.lib.stride_tricks.sliding_window_view(x, M)[:N, ::-1]
        d = U @ w_o + sigma_v * rng.standard_normal(N)
        w = np.zeros(M)
        P = np.eye(M) * 100.0
        for n in range(N):
            u = U[n]
            e = d[n] - w @ u
            if alg == "lms":
                w = w + mu * e * u
            else:
                Pu = P @ u
                k = Pu / (lam + u @ Pu)
                w = w + k * e
                P = (P - np.outer(k, Pu)) / lam
            mse[n] += e * e
        w_end += w
    return mse / runs, w_end / runs


mse_lms, w_lms = run("lms")
mse_rls, w_rls = run("rls")
J_min = sigma_v ** 2
tail = slice(N - 1000, N)
mis_meas = mse_lms[tail].mean() / J_min - 1
mis_theory = mu * M / 2          # tr(R) = M for unit-variance white input


def first_below(mse, level):
    s = np.convolve(mse, np.ones(20) / 20, mode="same")
    return int(np.argmax(s < level))


lvl = 2 * J_min
n_lms, n_rls = first_below(mse_lms, lvl), first_below(mse_rls, lvl)

plt.figure(figsize=(7, 4))
plt.semilogy(mse_lms, label=f"LMS, mu={mu}")
plt.semilogy(mse_rls, label=f"RLS, lambda={lam}")
plt.axhline(J_min, color="k", ls="--", label="noise floor J_min")
plt.xlabel("sample n"); plt.ylabel("MSE (50-run average)")
plt.title("System identification, M = 8 taps"); plt.legend(); plt.grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "learning_curves.png", dpi=120)

checks = [
    ("LMS weights converge (max error < 0.02)", np.max(np.abs(w_lms - w_o)) < 0.02),
    ("RLS weights converge (max error < 0.01)", np.max(np.abs(w_rls - w_o)) < 0.01),
    (f"LMS misadjustment {mis_meas:.3f} within 50% of mu tr(R)/2 = {mis_theory:.3f}",
     abs(mis_meas - mis_theory) < 0.5 * mis_theory),
    (f"RLS reaches 2 J_min first ({n_rls} vs {n_lms} samples)", n_rls < n_lms),
]
ok = True
for name, c in checks:
    print(("PASS " if c else "FAIL ") + name); ok &= bool(c)
sys.exit(0 if ok else 1)
