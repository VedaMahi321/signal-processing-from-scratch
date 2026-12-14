# 05. IIR design: Butterworth by hand via the bilinear transform, Chebyshev I

```text
Analog Butterworth of order N, cut-off Wc (rad/s): poles on a circle,
    s_k = Wc exp( j pi (2k + N - 1) / (2N) ),  k = 1..N   (left half plane).
Bilinear transform with sample rate fs:
    s = 2 fs (z - 1)/(z + 1)   <=>   z = (1 + s/(2fs)) / (1 - s/(2fs)).
It maps the j-axis onto the unit circle with frequency warping
    Omega = 2 fs tan(w / 2),
so the analog cut-off is pre-warped to make the digital -3 dB point land at fc.
Each analog pole at infinity-zero becomes a digital zero at z = -1.
Stability: every digital pole must satisfy |z| < 1.
```

![iir_response](figures/iir_response.png)

## Run

```
python iir_design.py
```

MATLAB: run `iir_design.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
