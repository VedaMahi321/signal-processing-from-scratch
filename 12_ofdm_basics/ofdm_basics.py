"""QPSK OFDM with a cyclic prefix: AWGN and a static multipath channel.

Transmitter: N QPSK symbols X[k] -> x = IDFT(X) (unitary scaling) -> prepend
the last Ncp samples (cyclic prefix).
If the channel h has length L <= Ncp + 1, then after removing the CP the
linear convolution looks circular, so the receiver sees
    Y[k] = H[k] X[k] + W[k],   H = DFT_N(h),
and one complex gain per subcarrier equalises the channel.
With unitary DFTs the time-domain noise variance N0 maps to N0 on every
subcarrier. Gray-coded QPSK with Es = 1, Eb = 1/2:
    BER_AWGN = Q( sqrt(2 Eb/N0) )
    BER_multipath (zero-forcing) = (1/N) sum_k Q( sqrt(2 |H[k]|^2 Eb/N0) )
Eb/N0 here counts only the useful symbol energy; the CP costs an extra
10 log10((N + Ncp)/N) dB of transmitted energy, not included.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

N, Ncp = 64, 16
n_sym = 30_000                       # OFDM symbols per Eb/N0 point -> 3.84 M bits
rng = np.random.default_rng(7)
h = np.array([0.8, 0.0, 0.5 - 0.2j, 0.0, 0.0, 0.25j])   # 6 taps, shorter than CP
h /= np.linalg.norm(h)                                    # unit average gain
H = np.fft.fft(h, N)


def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))


def run(ebn0_db, channel):
    bits = rng.integers(0, 2, (n_sym, N, 2))
    X = ((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)  # Gray QPSK
    x = np.fft.ifft(X, axis=1, norm="ortho")
    tx = np.concatenate([x[:, -Ncp:], x], axis=1)
    if channel:
        # convolve the serial stream so the tail of one symbol hits the next one's CP
        rx = np.convolve(tx.ravel(), h)[: tx.size].reshape(tx.shape)
    else:
        rx = tx
    if ebn0_db is not None:                                 # None = noise-free run
        N0 = 1.0 / (2 * 10 ** (ebn0_db / 10))              # Eb = 1/2
        rx = rx + np.sqrt(N0 / 2) * (rng.standard_normal(rx.shape) + 1j * rng.standard_normal(rx.shape))
    Y = np.fft.fft(rx[:, Ncp:], axis=1, norm="ortho")
    Xh = Y / H if channel else Y                            # one-tap zero forcing
    bh = np.stack([Xh.real < 0, Xh.imag < 0], axis=-1)
    return np.mean(bh != bits), X, Xh


ebn0 = np.arange(0, 9, 2)
ber_awgn = np.array([run(e, False)[0] for e in ebn0])
ber_mp = np.array([run(e, True)[0] for e in ebn0])
th_awgn = Q(np.sqrt(2 * 10 ** (ebn0 / 10)))
th_mp = np.array([np.mean(Q(np.sqrt(2 * np.abs(H) ** 2 * 10 ** (e / 10)))) for e in ebn0])

# noise-free check: CP makes the channel a per-subcarrier multiply
_, X0, Xh0 = run(None, True)
cp_err = np.max(np.abs(Xh0[1:] - X0[1:]))     # skip symbol 0 (no previous symbol)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogy(ebn0, th_awgn, "-", label="theory AWGN")
ax[0].semilogy(ebn0, ber_awgn, "o", label="sim AWGN")
ax[0].semilogy(ebn0, th_mp, "--", label="theory 6-tap channel, ZF")
ax[0].semilogy(ebn0, ber_mp, "s", label="sim 6-tap channel, ZF")
ax[0].set_xlabel("Eb/N0 (dB)"); ax[0].set_ylabel("BER"); ax[0].grid(True, which="both", alpha=0.3); ax[0].legend()
ax[0].set_title(f"QPSK OFDM, N = {N}, CP = {Ncp}")
ax[1].plot(np.arange(N), 20 * np.log10(np.abs(H)), ".-"); ax[1].set_xlabel("subcarrier")
ax[1].set_ylabel("|H[k]| (dB)"); ax[1].set_title("Channel frequency response"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "ofdm_ber.png", dpi=120)

nbits = n_sym * N * 2
ok = cp_err < 1e-9
print(f"noise-free multipath, CP removed + one-tap ZF: max symbol error {cp_err:.2e}  {'PASS' if ok else 'FAIL'}")
for e, a, ta, m, tm in zip(ebn0, ber_awgn, th_awgn, ber_mp, th_mp):
    # allow 4 binomial standard deviations around theory
    ga = abs(a - ta) < 4 * np.sqrt(ta / nbits)
    gm = abs(m - tm) < 4 * np.sqrt(tm / nbits)
    ok &= ga and gm
    print(f"Eb/N0 {e:2d} dB: AWGN {a:.3e} (theory {ta:.3e}) | multipath {m:.3e} (theory {tm:.3e})  "
          f"{'PASS' if ga and gm else 'FAIL'}")
sys.exit(0 if ok else 1)
