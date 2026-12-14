# 07. Short-time Fourier transform of a linear chirp

```text
STFT with window w of length L and hop R:
    X[m, k] = sum_{n=0}^{L-1} x[n + mR] w[n] exp(-j 2 pi k n / L)
Linear chirp:  x(t) = cos(2 pi (f0 t + k t^2 / 2)),
instantaneous frequency  f_i(t) = f0 + k t.
For a linear chirp the window-averaged frequency equals f_i at the frame
centre, so the spectrogram ridge should follow f0 + k t_centre.
Trade-off: frequency resolution fs/L against time resolution L/fs.
```

![spectrogram](figures/spectrogram.png)

## Run

```
python stft_spectrogram.py
```

MATLAB: run `stft_spectrogram.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
