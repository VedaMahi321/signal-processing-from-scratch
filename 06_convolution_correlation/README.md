# 06. Linear vs circular convolution, correlation, overlap-add

```text
Linear:    y[n] = sum_k x[k] h[n - k],          length Lx + Lh - 1
Circular:  y[n] = sum_k x[k] h[(n - k) mod N],  computed as IFFT(X . H)
Circular convolution equals linear convolution when both inputs are
zero-padded to N >= Lx + Lh - 1 (no wrap-around).
Cross-correlation r[l] = sum_n x[n + l] y*[n] is convolution with the
time-reversed conjugate: r = x * conj(y[-n]).
Overlap-add: cut x into blocks of length L, convolve each block with h by
FFT of size >= L + Lh - 1, and add the overlapping tails.
```

![convolution](figures/convolution.png)

## Run

```
python convolution_correlation.py
```

MATLAB: run `convolution_correlation.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
