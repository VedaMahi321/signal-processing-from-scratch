# 17. Carrier frequency offset from a repeated training block (Moose-style estimator)

```text
Two identical blocks s of length L, received with offset f (cycles/sample):
    r[n] = s[n] exp(j 2 pi f n) + w[n],   n = 0..2L-1
    z    = sum_{n=0}^{L-1} r[n+L] r*[n]  ->  angle(z) = 2 pi f L   (noise-free)
    f^   = angle(z) / (2 pi L),   unambiguous for |f| < 1/(2L).
High-SNR variance (SNR = |s|^2 / sigma^2 per sample):
    var(angle z) ~ 1 / (L SNR)   =>   var(f^) ~ 1 / ((2 pi L)^2 L SNR)
Reference: P. H. Moose, IEEE Trans. Commun., 42(10), 1994.
```

![cfo_variance](figures/cfo_variance.png)

## Run

```
python cfo_estimation.py
```

MATLAB: run `cfo_estimation.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
