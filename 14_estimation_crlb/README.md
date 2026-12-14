# 14. Frequency estimation of a complex tone, compared with the Cramer-Rao bound

```text
Model: x[n] = A exp(j (2 pi f n + phi)) + w[n],  n = 0..N-1,
w complex white Gaussian, variance sigma^2, SNR = A^2 / sigma^2.
CRLB for f in cycles/sample with A and phi unknown (Rife and Boorstyn, IEEE
Trans. Inf. Theory, 1974; the real-tone case is in Kay, Estimation Theory, ch. 3):
    var(f^) >= 6 / ( (2 pi)^2 SNR N (N^2 - 1) )
The maximum-likelihood estimator is the location of the periodogram peak.
Practical version: FFT zero-padded to P*N points, take the largest bin,
then fit a parabola through the peak and its two neighbours:
    delta = 0.5 (y[-1] - y[+1]) / (y[-1] - 2 y[0] + y[+1]),  f^ = (k + delta) / (P N)
(y = |X|). Below a threshold SNR, noise peaks win ("outliers") and the
error jumps far above the bound.
```

![freq_crlb](figures/freq_crlb.png)

## Run

```
python freq_crlb.py
```

MATLAB: run `freq_crlb.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
