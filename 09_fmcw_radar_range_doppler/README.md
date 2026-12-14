# 09. FMCW radar: synthetic beat signal, range FFT, Doppler FFT, range-Doppler map

```text
Chirp slope S = B / T_ramp. A target at range R and radial velocity v gives,
after mixing (complex IQ beat), sample n of chirp m:
    b[n, m] = exp( j 2 pi ( f_b n / fs + f_d m Tc ) + j 4 pi R / lambda ),
    f_b = 2 S R / c        (beat frequency, fast time)
    f_d = 2 v / lambda     (Doppler, slow time; v > 0 = moving away here)
Range FFT over n, Doppler FFT over m. Cell sizes:
    dR = c / (2 B)          (B = bandwidth swept during the sampled ramp)
    dv = lambda / (2 N Tc)  (N chirps, chirp repetition period Tc)
    R_max = fs c / (2 S),   v_max = lambda / (4 Tc)   (complex sampling)
Range migration and the Doppler shift inside one chirp are ignored.
```

![range_doppler](figures/range_doppler.png)

## Run

```
python fmcw_range_doppler.py
```

MATLAB: run `fmcw_range_doppler.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
