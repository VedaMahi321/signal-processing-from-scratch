# 04. FIR low-pass design: window method and Parks-McClellan (equiripple)

```text
Window method: truncate the ideal low-pass impulse response and taper it,
    h[n] = 2 fc sinc(2 fc (n - M/2)) * w[n],   n = 0..M,   fc in cycles/sample,
then scale so that the DC gain sum(h) = 1.
Parks-McClellan minimises the weighted peak error
    max_f  W(f) |H(f) - D(f)|
over pass and stop bands. At the optimum the weighted error is equiripple,
so the pass-band ripple dp and stop-band ripple ds satisfy  Wp dp = Ws ds.
```

![fir_response](figures/fir_response.png)

## Run

```
python fir_design.py
```

MATLAB: run `fir_design.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
