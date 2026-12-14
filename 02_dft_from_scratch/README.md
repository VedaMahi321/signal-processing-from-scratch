# 02. DFT from scratch: naive O(N^2) sum, recursive radix-2 FFT, numpy.fft

```text
X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2 pi k n / N)

Radix-2 decimation in time splits x into even and odd samples:
    X[k]       = E[k] + W^k O[k]
    X[k + N/2] = E[k] - W^k O[k],   W = exp(-j 2 pi / N),
so an N-point DFT costs two N/2-point DFTs plus N/2 butterflies:
O(N log2 N) instead of O(N^2).
```

![dft_timing](figures/dft_timing.png)

## Run

```
python dft_from_scratch.py
```

MATLAB: run `dft_from_scratch.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
