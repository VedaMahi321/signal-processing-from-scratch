# 12. QPSK OFDM with a cyclic prefix: AWGN and a static multipath channel

```text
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
```

![ofdm_ber](figures/ofdm_ber.png)

## Run

```
python ofdm_basics.py
```

MATLAB: run `ofdm_basics.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
