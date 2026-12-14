# 16. Decimation by D: filter then downsample, and the polyphase form

```text
Direct:     y[m] = sum_k h[k] x[mD - k]           (compute all outputs, keep 1 in D)
Polyphase:  h_p[k] = h[kD + p],  x_p[m] = x[mD - p],  p = 0..D-1
            y[m]   = sum_p (h_p * x_p)[m]
Same output, but every multiply runs at the low rate: D times fewer operations.
The anti-alias filter must suppress everything above the new Nyquist fs/(2D),
otherwise it folds back into the band.
Reference: P. P. Vaidyanathan, Multirate Systems and Filter Banks, Prentice Hall, 1993.
```

![decimation](figures/decimation.png)

## Run

```
python multirate_polyphase.py
```

MATLAB: run `multirate_polyphase.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
