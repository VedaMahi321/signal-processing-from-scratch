# 11. Direction of arrival with a uniform linear array: Bartlett vs MUSIC

```text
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
```

![doa](figures/doa.png)

## Run

```
python doa_beamforming.py
```

MATLAB: run `doa_beamforming.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
