# 13. Kalman filter, constant-velocity model, consistency checked with NEES

```text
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
```

![kalman_nees](figures/kalman_nees.png)

## Run

```
python kalman_cv.py
```

MATLAB: run `kalman_cv.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
