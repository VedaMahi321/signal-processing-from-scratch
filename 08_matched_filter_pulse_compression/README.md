# 08. Matched filter and pulse compression of an LFM chirp

```text
LFM pulse (complex baseband), duration T, swept bandwidth B:
    s(t) = exp(j pi (B/T) t^2),   -T/2 <= t <= T/2
Matched filter h[n] = s*[-n]. In white noise of variance sigma^2 the peak
output SNR is E / sigma^2, with E = sum |s[n]|^2 = N for unit amplitude, so
    SNR gain = output peak SNR / input SNR per sample = N.
At the complex Nyquist rate fs = B the pulse has N = T B samples, so the
gain equals the time-bandwidth product TB. The compressed main lobe is
about 1/B wide (-3 dB width ~ 0.886/B, a sinc-like shape), a compression
ratio of about TB.
```

![pulse_compression](figures/pulse_compression.png)

## Run

```
python matched_filter.py
```

MATLAB: run `matched_filter.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
