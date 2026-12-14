# 03. Windows, spectral leakage, scalloping loss and ENBW

```text
Equivalent noise bandwidth (in bins):
    ENBW = N * sum w[n]^2 / (sum w[n])^2
Scalloping loss: amplitude loss when the tone sits half a bin between bins,
    SL = -20 log10( |W(0.5 bin)| / |W(0)| ),   W(f) = sum w[n] e^{-j2 pi f n / N}
Highest sidelobe: largest |W| outside the main lobe, relative to the peak.
Reference values are those tabulated by F. J. Harris (Proc. IEEE, 1978).
```

![windows](figures/windows.png)

## Run

```
python windowing_leakage.py
```

MATLAB: run `windowing_leakage.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
