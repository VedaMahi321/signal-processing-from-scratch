"""Cell-averaging CFAR on square-law detected complex Gaussian noise.

After a square-law detector, noise power in each cell is exponential with
unknown mean mu. CA-CFAR estimates mu from Nt training cells (guard cells
around the cell under test are skipped) and declares a detection if
    x_CUT > alpha * (1/Nt) sum x_train,
    alpha = Nt (Pfa^(-1/Nt) - 1)
which gives exactly the design Pfa for i.i.d. exponential noise, whatever mu.
For a Swerling-1 target with mean SNR s in the CUT:
    Pd = (1 + alpha / (Nt (1 + s)))^(-Nt)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

Nt = 16          # training cells (8 each side)
G = 2            # guard cells each side
rng = np.random.default_rng(5)


def alpha_ca(pfa, Nt):
    return Nt * (pfa ** (-1.0 / Nt) - 1)


def trial_batch(n, snr_lin=0.0, mu=1.0):
    """n independent windows: column 0 = CUT, columns 1.. = training cells."""
    train = rng.exponential(mu, (n, Nt))
    cut = rng.exponential(mu * (1 + snr_lin), n)     # Swerling 1: exponential power
    return cut, train.mean(axis=1)


# 1) measured Pfa vs nominal, noise level changes between batches (CFAR property)
results = []
for pfa in (1e-2, 1e-3, 1e-4):
    a = alpha_ca(pfa, Nt)
    hits, total = 0, 0
    for mu in (0.1, 1.0, 37.0):               # three different noise floors
        for _ in range(10):
            cut, est = trial_batch(200_000, mu=mu)
            hits += np.count_nonzero(cut > a * est)
            total += len(cut)
    meas = hits / total
    sd = np.sqrt(pfa * (1 - pfa) / total)      # binomial standard deviation
    results.append((pfa, meas, sd, total))

# 2) Pd vs SNR (Swerling 1)
snr_db = np.arange(0, 26, 2)
pfa = 1e-4
a = alpha_ca(pfa, Nt)
pd_meas = []
for s in 10 ** (snr_db / 10):
    cut, est = trial_batch(50_000, snr_lin=s)
    pd_meas.append(np.mean(cut > a * est))
pd_theory = (1 + a / (Nt * (1 + 10 ** (snr_db / 10)))) ** (-Nt)

# 3) one range profile with targets, sliding-window threshold
L = 300
prof = rng.exponential(1.0, L)
for idx, snr in ((60, 30), (150, 20), (156, 18), (240, 25)):
    prof[idx] = 10 ** (snr / 10)
kernel = np.r_[np.ones(Nt // 2), np.zeros(2 * G + 1), np.ones(Nt // 2)] / Nt
noise_est = np.convolve(prof, kernel, mode="same")
thr = alpha_ca(1e-4, Nt) * noise_est
thr[: Nt // 2 + G] = np.nan; thr[-(Nt // 2 + G):] = np.nan    # incomplete windows

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(10 * np.log10(prof), lw=0.8, label="square-law output")
ax[0].plot(10 * np.log10(thr), label="CA-CFAR threshold, Pfa = 1e-4")
ax[0].set_xlabel("range cell"); ax[0].set_ylabel("dB"); ax[0].legend(); ax[0].set_title("Range profile")
ax[1].plot(snr_db, pd_theory, label="theory (Swerling 1)")
ax[1].plot(snr_db, pd_meas, "o", label="Monte Carlo")
ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("Pd"); ax[1].grid(alpha=0.3); ax[1].legend()
ax[1].set_title(f"CA-CFAR, Nt = {Nt}, Pfa = 1e-4")
fig.tight_layout(); fig.savefig(FIG / "cfar.png", dpi=120)

ok = True
for p, meas, sd, total in results:
    good = abs(meas - p) < 4 * sd
    ok &= good
    print(f"nominal Pfa {p:.0e}: measured {meas:.3e} over {total} cells "
          f"(4 sigma = {4*sd:.1e})  {'PASS' if good else 'FAIL'}")
pd_err = np.max(np.abs(np.array(pd_meas) - pd_theory))
good = pd_err < 0.01
ok &= good
print(f"Pd Monte Carlo vs theory, max abs error over 0-24 dB: {pd_err:.4f}  {'PASS' if good else 'FAIL'}")
sys.exit(0 if ok else 1)
