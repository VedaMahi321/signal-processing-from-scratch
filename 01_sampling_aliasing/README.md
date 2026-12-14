# 01. Sampling and aliasing

```text
A real tone at f0 sampled at fs appears at the folded frequency
    f_alias = | f0 - fs * round(f0 / fs) |,
which lies in [0, fs/2]. A tone below fs/2 is recovered exactly (in theory)
by Whittaker-Shannon (sinc) interpolation:
    x(t) = sum_n x[n] * sinc((t - n Ts) / Ts).
```

![aliasing](figures/aliasing.png)

## Run

```
python sampling_aliasing.py
```

MATLAB: run `sampling_aliasing.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
